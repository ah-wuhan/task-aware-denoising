"""Grouped PolyU model selection and fixed-configuration SIDD transfer with XFeat."""

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np
import pandas as pd
import torch
from skimage.metrics import peak_signal_noise_ratio

from sidd_transfer import load_polyu_operators


CONFIGS = [("Noisy", 0.0)] + [
    (model, alpha)
    for model in ("DRUNet", "NLM", "TV")
    for alpha in (0.25, 0.5, 0.75, 1.0)
]
STRATEGIES = ("Noisy", "PSNR", "DRUNet", "Model-only", "Sequential", "Joint")
FAILURE_ERROR = 25.0


def evaluate(sample_pairs, configs, ops, matcher, output):
    records = []
    for index, (name, group, noisy_path, clean_path) in enumerate(sample_pairs, 1):
        noisy = ops["load_rgb_image"](noisy_path)
        clean = ops["load_rgb_image"](clean_path)
        sigma = ops["estimate_noise_level"](noisy)
        denoised = {}
        height, width = noisy.shape[:2]
        for model, alpha in configs:
            image = noisy
            if model != "Noisy":
                if model not in denoised:
                    restore = ops[f"restore_{model.lower()}"]
                    denoised[model] = restore(noisy) if model == "TV" else restore(noisy, sigma)
                image = ops["restoration_level"](noisy, denoised[model], alpha)
            translated = ops["translate_image"](image, 5, 5)
            features = []
            for item in (image, translated):
                tensor = torch.from_numpy(np.ascontiguousarray(item.transpose(2, 0, 1)))
                features.append(matcher.detectAndCompute(tensor[None], top_k=1024)[0])
            first, second = features
            if len(first["descriptors"]) and len(second["descriptors"]):
                matches = matcher.match(first["descriptors"], second["descriptors"], min_cossim=0.82)
                points = first["keypoints"][matches[0]].cpu().numpy()
                targets = second["keypoints"][matches[1]].cpu().numpy()
            else:
                points = targets = np.empty((0, 2), dtype=np.float32)
            transform = None
            if len(points) >= 3:
                cv2.setRNGSeed(42)
                transform, inliers = cv2.estimateAffinePartial2D(
                    points, targets, method=cv2.RANSAC, ransacReprojThreshold=2.0
                )
                if inliers is None or inliers.sum() < 3:
                    transform = None
            error = np.nan if transform is None else ops["compute_corner_error"](
                transform, width, height, 5, 5
            )
            score = FAILURE_ERROR if not np.isfinite(error) else min(error, FAILURE_ERROR)
            psnr = peak_signal_noise_ratio(clean, image, data_range=1.0)
            records.append((name, group, model, alpha, score, psnr, len(points),
                            bool(np.isfinite(error) and error <= 2.0)))
        if index % 25 == 0 or index == len(sample_pairs):
            print(f"{output.name}: {index}/{len(sample_pairs)}", flush=True)
    frame = pd.DataFrame(records, columns=[
        "image", "group", "model", "alpha", "error", "psnr", "matches", "success_2px"
    ])
    frame.to_csv(output, index=False)
    return frame


def select(training):
    means = training.groupby(["model", "alpha"])[["error", "psnr"]].mean()
    full = means.xs(1.0, level="alpha")
    model = full.error.idxmin()
    return dict(zip(STRATEGIES, [
        ("Noisy", 0.0), means.psnr.idxmax(), ("DRUNet", 1.0), (model, 1.0),
        (model, means.xs(model).error.idxmin()), means.error.idxmin()
    ]))


def compare(data, selected):
    rows = []
    for strategy, (model, alpha) in selected.items():
        rows.append(data.loc[(data.model == model) & (data.alpha == alpha)]
                    .assign(strategy=strategy))
    return pd.concat(rows, ignore_index=True)


def report(scores, destination, fixed_configurations=False):
    summaries = scores.groupby("strategy").agg(
        error=("error", "mean"), success_rate=("success_2px", "mean"), blocks=("image", "size")
    ).reindex(STRATEGIES)
    summaries.to_csv(destination)
    print(summaries.to_string(), flush=True)
    if not fixed_configurations:
        return
    errors = scores.pivot(index=["group", "image"], columns="strategy", values="error")
    deltas = errors.Joint.to_numpy()[:, None] - errors[list(STRATEGIES[:-1])].to_numpy()
    deltas = pd.DataFrame(deltas, columns=STRATEGIES[:-1], index=errors.index)
    sums = deltas.groupby(level="group").sum()
    counts = deltas.groupby(level="group").size().to_numpy()
    draws = np.random.default_rng(42).integers(len(counts), size=(10000, len(counts)))
    samples = sums.to_numpy()[draws].sum(axis=1) / counts[draws].sum(axis=1)[:, None]
    intervals = pd.DataFrame({
        "joint_minus_baseline": deltas.mean(),
        "lower": np.percentile(samples, 2.5, axis=0),
        "upper": np.percentile(samples, 97.5, axis=0),
    })
    intervals.to_csv(destination.with_stem(destination.stem + "_intervals"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("polyu", "groups", "sidd", "polyu_script", "model_root", "xfeat", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--smoke", action="store_true", help="Check execution on a small subset")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    torch.manual_seed(42)
    sys.path.insert(0, str(args.xfeat.resolve()))
    from modules.xfeat import XFeat

    matcher = XFeat(top_k=1024)
    operators = load_polyu_operators(args.polyu_script, args.model_root.resolve())
    groups = pd.read_csv(args.groups)
    pairs = [(row.image, row.group, args.polyu / f"{row.image}.JPG",
              args.polyu / f"{row.image.removesuffix('_real')}_mean.JPG")
             for row in groups.itertuples(index=False)]
    if len(pairs) != 100 or groups.group.nunique() != 30:
        raise ValueError("Expected 100 PolyU crops in 30 groups")
    if args.smoke:
        pairs = pairs[:2]
    polyu_file = args.output / "xfeat_polyu_grid.csv"
    polyu = evaluate(pairs, CONFIGS, operators, matcher, polyu_file)
    if args.smoke:
        return
    folds = []
    for group in sorted(polyu.group.unique()):
        training = polyu[polyu.group != group]
        folds.append(compare(polyu[polyu.group == group], select(training)))
    polyu_heldout = pd.concat(folds, ignore_index=True)
    polyu_heldout.to_csv(args.output / "xfeat_polyu_heldout.csv", index=False)
    report(polyu_heldout, args.output / "xfeat_polyu_summary.csv")
    frozen = select(polyu)
    pd.DataFrame([(s, m, a) for s, (m, a) in frozen.items()],
                 columns=["strategy", "model", "alpha"]).to_csv(
                     args.output / "xfeat_frozen.csv", index=False
                 )
    pairs = [(p.stem, p.stem.split("-")[0], p, args.sidd / "groundtruth" / p.name)
             for p in sorted((args.sidd / "input").glob("*.png"))]
    if len(pairs) != 1280 or len({p[1] for p in pairs}) != 40:
        raise ValueError("Expected the complete SIDD validation split (40 x 32 blocks)")
    sidd = evaluate(pairs, sorted(set(frozen.values())), operators, matcher,
                    args.output / "xfeat_sidd_scores.csv")
    report(compare(sidd, frozen), args.output / "xfeat_sidd_summary.csv",
           fixed_configurations=True)


if __name__ == "__main__":
    main()
