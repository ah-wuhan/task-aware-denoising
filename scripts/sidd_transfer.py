"""Evaluate PolyU-selected configurations on paired SIDD validation blocks."""

import argparse
import ast
import sys
from pathlib import Path

import bm3d
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from skimage.metrics import peak_signal_noise_ratio
from skimage.restoration import denoise_nl_means, denoise_tv_chambolle, estimate_sigma


TASKS = {"ORB": ("ORB_Error", 100, False), "Canny": ("Canny_F1", 0, True)}
STRATEGIES = ["Noisy", "PSNR-oriented", "Model-only", "Sequential", "Joint"]


def freeze_configs(scores):
    data = pd.read_csv(scores)
    keys = ["model", "alpha"]
    if (data["image"].nunique() != 100 or len(data) != 4400
            or data.duplicated(["image", *keys]).any()):
        raise ValueError("Expected the complete 100-by-44 PolyU score grid.")
    configurations = []
    for task, (metric, penalty, maximize) in TASKS.items():
        means = data.fillna({metric: penalty}).groupby(keys)[["PSNR", metric]].mean()
        if means.shape != (44, 2) or not np.isfinite(means.to_numpy()).all():
            raise ValueError("Incomplete or nonfinite PolyU scores.")
        objective = means[metric] if maximize else -means[metric]
        full_model = objective.xs(1.0, level="alpha").idxmax()
        options = [
            ("DRUNet", 0.0), means["PSNR"].idxmax(), (full_model, 1.0),
            (full_model, objective.xs(full_model).idxmax()), objective.idxmax(),
        ]
        configurations.extend((task, name, *option) for name, option in zip(STRATEGIES, options))
    return pd.DataFrame(configurations, columns=["task", "strategy", "model", "alpha"])


def load_polyu_operators(source, model_root):
    # Reuse the original operators without triggering the script's full experiment.
    names = {
        "load_rgb_image", "to_gray", "translate_image", "estimate_noise_level",
        "restore_tv", "restore_nlm", "restore_bm3d", "get_drunet_model",
        "restore_drunet", "restoration_level", "compute_corner_error",
        "evaluate_orb", "evaluate_canny",
    }
    tree = ast.parse(source.read_text(encoding="utf-8-sig"), filename=str(source))
    operators = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    if {entry.name for entry in operators} != names:
        raise ValueError("The PolyU source is missing required evaluation functions.")
    scope = {
        **globals(), "DEVICE": torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        "DRUNET_ROOT": model_root / "third_party_drunet",
        "DRUNET_WEIGHT": model_root / "model_zoo" / "drunet_color.pth",
        "_DRUNET_MODEL": None,
    }
    exec(compile(ast.Module(body=operators, type_ignores=[]), str(source), "exec"), scope)
    return scope


def summarize(rows):
    results = []
    for task in TASKS:
        subset = rows[rows.task == task]
        for strategy in STRATEGIES:
            values = subset[subset.strategy == strategy]
            results.append((task, strategy, values.score.mean(), values.psnr.mean(), values.success.sum()))
    summary = pd.DataFrame(results, columns=["task", "strategy", "mean", "psnr", "successes"])

    differences = []
    for task in TASKS:
        subset = rows[rows.task == task]
        score = subset.pivot(index=["source_image", "block"], columns="strategy", values="score")
        success = subset.pivot(index=["source_image", "block"], columns="strategy", values="success")
        for baseline in STRATEGIES[:-1]:
            delta = score.Joint - score[baseline]
            clusters = delta.groupby(level="source_image").agg(["sum", "size"])
            rng = np.random.default_rng(42)
            draws = rng.integers(len(clusters), size=(10000, len(clusters)))
            replicates = clusters["sum"].to_numpy()[draws].sum(axis=1) / clusters["size"].to_numpy()[draws].sum(axis=1)
            lower, upper = np.percentile(replicates, [2.5, 97.5])
            common = success.Joint & success[baseline]
            differences.append((task, baseline, delta.mean(), lower, upper, common.sum(),
                                score.Joint[common].mean(), score[baseline][common].mean()))
    intervals = pd.DataFrame(differences, columns=[
        "task", "baseline", "joint_minus_baseline", "lower", "upper",
        "shared_success", "joint_shared_mean", "baseline_shared_mean",
    ])
    return summary, intervals


def summarize_reference_edges(rows, clean_files, operators):
    has_edges = {}
    for name, path in clean_files.items():
        image = operators["load_rgb_image"](path)
        gray = operators["to_gray"](image)
        has_edges[name] = bool(cv2.Canny(gray, 100, 200).any())
    canny = rows[rows.task == "Canny"].copy()
    canny["has_reference_edges"] = canny.block.map(has_edges)
    return canny.groupby(["has_reference_edges", "strategy"]).score.agg(["size", "mean"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    parser.add_argument("validation", type=Path, help="SIDD validation directory with input/ and groundtruth/.")
    parser.add_argument("polyu_script", type=Path, help="Original PolyU evaluation script.")
    parser.add_argument("model_root", type=Path, help="Directory with DRUNet code and weights.")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    configs = freeze_configs(args.scores)
    args.output.mkdir(parents=True, exist_ok=True)
    configs.to_csv(args.output / "sidd_frozen_configurations.csv", index=False)
    print(configs.to_string(index=False), flush=True)

    noisy_files = {p.name: p for p in (args.validation / "input").glob("*.png")}
    clean_files = {p.name: p for p in (args.validation / "groundtruth").glob("*.png")}
    expected = {f"{image:04d}-{block:04d}.png" for image in range(40) for block in range(32)}
    if set(noisy_files) != expected or set(clean_files) != expected:
        raise ValueError("Expected paired 0000-0000.png through 0039-0031.png.")
    operators = load_polyu_operators(args.polyu_script, args.model_root.resolve())
    cv2.setNumThreads(1)
    cv2.setRNGSeed(42)
    variants = list(configs.itertuples(index=False))
    rows = []
    for index, name in enumerate(sorted(expected), start=1):
        noisy = operators["load_rgb_image"](noisy_files[name])
        clean = operators["load_rgb_image"](clean_files[name])
        if noisy.shape != (256, 256, 3) or clean.shape != noisy.shape:
            raise ValueError(f"Invalid RGB pair: {name}")
        sigma = operators["estimate_noise_level"](noisy)
        restored = {}
        evaluated = {}
        for task, strategy, model, alpha in variants:
            key = (task, model if alpha else "", alpha)
            if key not in evaluated:
                image = noisy
                if alpha:
                    if model not in restored:
                        denoise = operators["restore_" + model.lower()]
                        restored[model] = denoise(noisy) if model == "TV" else denoise(noisy, sigma)
                    image = operators["restoration_level"](noisy, restored[model], alpha)
                if task == "ORB":
                    translated = operators["translate_image"](image, 5, 5)
                    score, _ = operators["evaluate_orb"](image, translated, 5, 5)
                else:
                    _, _, score = operators["evaluate_canny"](image, clean)
                success = bool(np.isfinite(score))
                psnr = peak_signal_noise_ratio(clean, image, data_range=1.0)
                evaluated[key] = (score if success else TASKS[task][1], psnr, success)
            rows.append((name.split("-")[0], name, task, strategy, *evaluated[key]))
        if index % 32 == 0:
            print(f"{index}/{len(expected)} SIDD blocks evaluated", flush=True)
    scores = pd.DataFrame(rows, columns=["source_image", "block", "task", "strategy", "score", "psnr", "success"])
    summary, intervals = summarize(scores)
    scores.to_csv(args.output / "sidd_block_scores.csv", index=False)
    summary.to_csv(args.output / "sidd_summary.csv", index=False)
    intervals.to_csv(args.output / "sidd_intervals.csv", index=False)
    summarize_reference_edges(scores, clean_files, operators).to_csv(
        args.output / "sidd_canny_reference_edges.csv",
    )


if __name__ == "__main__":
    main()
