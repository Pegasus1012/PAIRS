#!/usr/bin/env python3
"""Summarize candidate-count ablations with deployment as the sampling unit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def load(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {key: np.asarray(data[key]) for key in data.files}


def clustered_bootstrap(deltas: list[np.ndarray], seed: int, samples: int = 20000):
    """Resample deployments, then matched episodes within each deployment."""
    rng = np.random.default_rng(seed)
    draws = np.empty(samples, dtype=np.float64)
    for i in range(samples):
        dep_ids = rng.integers(0, len(deltas), size=len(deltas))
        means = []
        for dep_id in dep_ids:
            values = deltas[int(dep_id)]
            means.append(rng.choice(values, size=len(values), replace=True).mean())
        draws[i] = np.mean(means)
    return [float(v * 100) for v in np.quantile(draws, [0.025, 0.975])]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--sources", type=Path, nargs=3, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ks", type=int, nargs="+", default=[2, 4, 7])
    parser.add_argument("--splits", type=int, default=3)
    args = parser.parse_args()

    frozen_by_dep = []
    for source in args.sources:
        rows = [load(source / "eval" / f"frozen_seed{s}" / "pusht" /
                     f"frozen_seed{s}.npz") for s in range(args.splits)]
        frozen_by_dep.append(rows)

    report = {
        "schema": "doppler.pusht.candidate_count_ablation.v1",
        "protocol": {
            "independent_collections": len(args.sources),
            "heldout_splits_per_collection": args.splits,
            "episodes_per_k": len(args.sources) * args.splits * 50,
            "candidate_supports_degrees": {
                "2": [-30, 30],
                "4": [-30, 30, -15, 15],
                "7": [-30, 30, -15, 15, -45, 45, 0],
            },
            "interpretation": (
                "Nested supervision-support ablation on existing measured branches; "
                "not a claim that already collected branches consumed zero interaction."
            ),
        },
        "results": {},
    }
    for k in args.ks:
        dep_success = []
        dep_gain = []
        dep_deltas = []
        rescues = harms = 0
        for deployment, frozen_rows in enumerate(frozen_by_dep):
            adapted_rows = []
            for split in range(args.splits):
                path = (args.run_root / "eval" /
                        f"dep{deployment}_k{k}_split{split}" / "pusht" /
                        f"dep{deployment}_k{k}_split{split}.npz")
                adapted = load(path)
                frozen = frozen_rows[split]
                for key in ("selection_indices", "episode_hidden_rotation_degrees", "seeds"):
                    if not np.array_equal(adapted[key], frozen[key]):
                        raise RuntimeError(
                            f"held-out mismatch dep={deployment}, K={k}, split={split}, key={key}"
                        )
                adapted_rows.append(adapted)
            a = np.concatenate([r["episode_successes"].astype(bool) for r in adapted_rows])
            f = np.concatenate([r["episode_successes"].astype(bool) for r in frozen_rows])
            delta = a.astype(np.float32) - f.astype(np.float32)
            dep_success.append(float(a.mean() * 100))
            dep_gain.append(float(delta.mean() * 100))
            dep_deltas.append(delta)
            rescues += int(np.sum(~f & a))
            harms += int(np.sum(f & ~a))
        report["results"][str(k)] = {
            "candidate_count": k,
            "retained_branch_episodes_per_collection": 64 * k,
            "heldout_episodes": len(args.sources) * args.splits * 50,
            "per_deployment_success_percent": dep_success,
            "mean_success_percent": float(np.mean(dep_success)),
            "std_success_percent": float(np.std(dep_success, ddof=1)),
            "per_deployment_gain_pp": dep_gain,
            "mean_gain_pp": float(np.mean(dep_gain)),
            "std_gain_pp": float(np.std(dep_gain, ddof=1)),
            "hierarchical_bootstrap_gain_ci95_pp": clustered_bootstrap(
                dep_deltas, 7200 + k
            ),
            "rescues_vs_frozen": rescues,
            "harms_vs_frozen": harms,
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
