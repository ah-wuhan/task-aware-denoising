import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

import numpy as np


TASKS = {
    "ORB": ("ORB_Error", 100, False),
    "SIFT": ("SIFT_Error", 100, False),
    "Canny": ("Canny_F1", 0, True),
    "KLT": ("KLT_EPE", 100, False),
}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(fields)
        writer.writerows(rows)


def filename_group(image):
    match = re.fullmatch(r"(.+)_\d+_real", image)
    if match is None:
        raise ValueError(f"No crop suffix found: {image}")
    return match[1]


def metric_value(value, penalty):
    value = float(value) if value.strip() else np.nan
    if np.isnan(value) and penalty is not None:
        return penalty
    if not np.isfinite(value):
        raise ValueError("Unexpected missing or nonfinite score")
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scores", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--groups", type=Path, help="Verified CSV with image,group columns")
    parser.add_argument("--orb-penalty", type=float, default=100,
                        help="Error in pixels assigned to failed ORB registrations")
    args = parser.parse_args()
    if not np.isfinite(args.orb_penalty) or args.orb_penalty <= 0:
        parser.error("--orb-penalty must be finite and positive")

    rows = read_csv(args.scores)
    images = sorted({row["image"] for row in rows})
    configs = sorted({(row["model"], float(row["alpha"])) for row in rows})
    by_key = {(r["image"], r["model"], float(r["alpha"])): r for r in rows}
    if len(rows) != len(by_key) or len(by_key) != len(images) * len(configs):
        raise ValueError("Expected a complete image/configuration matrix")

    if args.groups:
        group_rows = read_csv(args.groups)
        assignments = {r["image"]: r["group"].strip() for r in group_rows}
        if len(assignments) != len(group_rows) or set(assignments) != set(images) or not all(assignments.values()):
            raise ValueError("Mapping must assign every image to one nonempty group")
    else:
        assignments = {image: filename_group(image) for image in images}
    groups = defaultdict(list)
    for index, image in enumerate(images):
        groups[assignments[image]].append(index)
    if len(groups) < 3:
        raise ValueError("At least three groups are required")
    names = sorted(groups)
    members = [groups[name] for name in names]
    sizes = np.array([len(group) for group in members])

    strategies = {
        "Noisy": [configs.index(("DRUNet", 0))],
        "PSNR-oriented": list(range(len(configs))),
        "Model-only": [i for i, (_, a) in enumerate(configs) if a == 1],
        "Strength-only": [i for i, (m, _) in enumerate(configs) if m == "DRUNet"],
        "Sequential": list(range(len(configs))),
        "Joint": list(range(len(configs))),
    }
    full_outputs = strategies["Model-only"]
    mixtures_by_model = {
        configs[i][0]: [j for j, (model, _) in enumerate(configs) if model == configs[i][0]]
        for i in full_outputs
    }
    rng = np.random.default_rng(42)
    n_groups = len(groups)
    draws = rng.integers(n_groups, size=(10000, n_groups))
    weights = np.array([np.bincount(draw, minlength=n_groups) for draw in draws])
    weights = weights[(weights == 0).any(axis=1)]
    loo_train = 1 - np.eye(n_groups)
    loo_test = np.eye(n_groups)
    boot_test = weights == 0

    def matrix(column, penalty=None):
        return np.array([
            [metric_value(by_key[image, *config][column], penalty) for config in configs]
            for image in images
        ])

    def group_sums(values):
        return np.array([values[group].sum(axis=0) for group in members])

    psnr = group_sums(matrix("PSNR"))
    means, intervals, orbs = [], [], []
    for task, (column, penalty, maximize) in TASKS.items():
        if task == "ORB":
            penalty = args.orb_penalty
        matrix_values = matrix(column, penalty)
        values = group_sums(matrix_values)
        loo_scores, boot_scores, choices = {}, {}, {}
        for name, allowed in strategies.items():
            criterion = psnr if name == "PSNR-oriented" else values
            reducer = np.argmax if maximize or name == "PSNR-oriented" else np.argmin

            def select(train_weights):
                train = train_weights @ criterion
                if name != "Sequential":
                    return np.array(allowed)[reducer(train[:, allowed], axis=1)]
                best_full = np.array(full_outputs)[reducer(train[:, full_outputs], axis=1)]
                selected = np.empty(len(train), dtype=int)
                for index in full_outputs:
                    folds = best_full == index
                    candidates = np.array(mixtures_by_model[configs[index][0]])
                    selected[folds] = candidates[reducer(train[folds][:, candidates], axis=1)]
                return selected

            selected = select(loo_train)
            choices[name] = selected
            lo = (loo_test @ values)[np.arange(n_groups), selected]
            loo_scores[name] = lo.sum() / sizes.sum()
            selected = select(weights)
            bs = (boot_test @ values)[np.arange(len(weights)), selected]
            boot_scores[name] = bs / (boot_test @ sizes)
        means.append([task, *loo_scores.values()])
        for baseline in strategies:
            if baseline == "Joint":
                continue
            delta = boot_scores["Joint"] - boot_scores[baseline]
            intervals.append([task, baseline, len(delta),
                              loo_scores["Joint"] - loo_scores[baseline], delta.mean(),
                              *np.percentile(delta, [2.5, 97.5])])
        if task == "ORB":
            for name in strategies:
                selected = choices[name]
                scores = np.array([metric_value(by_key[images[i], *configs[c]][column], -1)
                                   for group, c in zip(members, selected) for i in group])
                orbs.append((name, scores))

    comparison = []
    orb_by_name = dict(orbs)
    joint = orb_by_name["Joint"]
    for baseline, scores in orbs:
        if baseline != "Joint":
            common = (joint >= 0) & (scores >= 0)
            comparison.append([baseline, (joint >= 0).sum(), (scores >= 0).sum(),
                               common.sum(), joint[common].mean(), scores[common].mean()])

    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "group_mapping.csv", ["image", "group"], sorted(assignments.items()))
    write_csv(args.output / "grouped_loo.csv", ["task", *strategies], means)
    write_csv(args.output / "grouped_bootstrap.csv",
              ["task", "baseline", "replicates", "loo_delta", "oob_mean", "p2_5", "p97_5"], intervals)
    write_csv(args.output / "orb_failures.csv",
              ["baseline", "joint_success", "baseline_success", "shared_success",
               "joint_shared_error", "baseline_shared_error"], comparison)
    print(f"{len(images)} crops, {n_groups} groups, {len(configs)} configurations, "
          f"{len(weights)} valid bootstrap replicates")


if __name__ == "__main__":
    main()
