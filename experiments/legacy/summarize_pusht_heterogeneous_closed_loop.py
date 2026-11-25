#!/usr/bin/env python3
"""Summarize heterogeneous PushT closed-loop controls."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


METHODS = ("frozen", "paired", "unpaired", "shuffled")


def load(root: Path, method: str, seed: int):
    path = root / "eval" / f"{method}_seed{seed}" / "pusht" / f"{method}_seed{seed}.npz"
    with np.load(path, allow_pickle=False) as data:
        return {key: np.asarray(data[key]) for key in data.files}


def bootstrap_difference(a, b, samples=10000, seed=9401):
    rng = np.random.default_rng(seed)
    delta = np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32)
    draws = rng.choice(delta, size=(samples, len(delta)), replace=True).mean(axis=1)
    return {
        "mean_pp": float(delta.mean() * 100),
        "ci95_pp": [float(x * 100) for x in np.quantile(draws, [0.025, 0.975])],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--manifest-seed", type=int, default=20261030)
    parser.add_argument("--policy-seed", type=int, default=20261030)
    parser.add_argument("--train-episodes", type=int, default=64)
    parser.add_argument("--test-episodes", type=int, default=50)
    args = parser.parse_args()
    runs = {
        method: [load(args.run_root, method, seed) for seed in range(args.seeds)]
        for method in METHODS
    }
    for seed in range(args.seeds):
        reference = runs["frozen"][seed]
        for method in METHODS[1:]:
            current = runs[method][seed]
            if not np.array_equal(current["selection_indices"], reference["selection_indices"]):
                raise RuntimeError(f"held-out starts differ for {method} seed {seed}")
            if not np.array_equal(
                current["episode_hidden_rotation_degrees"],
                reference["episode_hidden_rotation_degrees"],
            ):
                raise RuntimeError(f"hidden mechanisms differ for {method} seed {seed}")
    outcomes = {
        method: np.concatenate([run["episode_successes"].astype(bool) for run in rows])
        for method, rows in runs.items()
    }
    scores = {
        method: np.concatenate([run["episode_scores"].astype(np.float32) for run in rows])
        for method, rows in runs.items()
    }
    regimes = np.concatenate([
        run["episode_hidden_rotation_degrees"] for run in runs["frozen"]
    ])
    aggregate = {}
    for method in METHODS:
        baseline = outcomes["frozen"]
        current = outcomes[method]
        aggregate[method] = {
            "episodes": int(len(current)),
            "success_percent": float(current.mean() * 100),
            "mean_peak_score": float(scores[method].mean()),
            "rescued_vs_frozen": int(np.sum(~baseline & current)),
            "harmed_vs_frozen": int(np.sum(baseline & ~current)),
            "by_hidden_rotation_success_percent": {
                str(int(value)): float(current[regimes == value].mean() * 100)
                for value in np.unique(regimes)
            },
        }
    comparisons = {
        "paired_minus_frozen": bootstrap_difference(outcomes["paired"], outcomes["frozen"], seed=1),
        "unpaired_minus_frozen": bootstrap_difference(outcomes["unpaired"], outcomes["frozen"], seed=2),
        "shuffled_minus_frozen": bootstrap_difference(outcomes["shuffled"], outcomes["frozen"], seed=3),
        "paired_minus_unpaired": bootstrap_difference(outcomes["paired"], outcomes["unpaired"], seed=4),
        "paired_minus_shuffled": bootstrap_difference(outcomes["paired"], outcomes["shuffled"], seed=5),
    }
    paired_ci = comparisons["paired_minus_frozen"]["ci95_pp"]
    necessity_ci = comparisons["paired_minus_unpaired"]["ci95_pp"]
    report = {
        "schema": "doppler.pusht.heterogeneous_closed_loop.v1",
        "scope": "decisive development experiment; not yet a multi-benchmark main table",
        "protocol": {
            "manifest_seed": args.manifest_seed,
            "policy_seed": args.policy_seed,
            "training_unique_initial_states": args.train_episodes,
            "test_splits": args.seeds,
            "test_episodes_per_split": args.test_episodes,
            "train_manifest_sha256": hashlib.sha256(
                (args.run_root / "manifests" / "train.npz").read_bytes()
            ).hexdigest(),
        },
        "aggregate": aggregate,
        "paired_episode_bootstrap": comparisons,
        "decisions": {
            "closed_loop_positive": paired_ci[0] > 0,
            "same_state_pairing_supported": necessity_ci[0] > 0,
            "label_causality_supported": comparisons["paired_minus_shuffled"]["ci95_pp"][0] > 0,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
