#!/usr/bin/env python3
"""Summarize the higher-compute CEM baseline on matched PushT starts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def load(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {key: np.asarray(data[key]) for key in data.files}


def stats(values: list[float]) -> dict[str, object]:
    x = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(x.mean()),
        "sd": float(x.std(ddof=1)) if len(x) > 1 else 0.0,
        "values": x.tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--sources", type=Path, nargs="+", required=True)
    parser.add_argument("--num-samples", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    frozen_deployments, larger_deployments = [], []
    pooled_frozen, pooled_larger = [], []
    rescues = harms = 0
    rows = []
    for deployment, source in enumerate(args.sources):
        frozen_parts, larger_parts = [], []
        for seed in range(3):
            frozen = load(
                source / "eval" / f"frozen_seed{seed}" / "pusht"
                / f"frozen_seed{seed}.npz"
            )
            arm = f"larger_dep{deployment}_seed{seed}"
            larger = load(
                args.run_root / "eval" / arm / "pusht" / f"{arm}.npz"
            )
            if not np.array_equal(
                frozen["selection_indices"], larger["selection_indices"]
            ):
                raise RuntimeError(f"held-out starts differ for {arm}")
            f = frozen["episode_successes"].astype(bool)
            a = larger["episode_successes"].astype(bool)
            frozen_parts.append(f); larger_parts.append(a)
        f = np.concatenate(frozen_parts); a = np.concatenate(larger_parts)
        frozen_deployments.append(100.0 * float(f.mean()))
        larger_deployments.append(100.0 * float(a.mean()))
        pooled_frozen.append(f); pooled_larger.append(a)
        rescues += int(np.sum(a & ~f)); harms += int(np.sum(~a & f))
        rows.append({
            "deployment": deployment,
            "episodes": int(len(f)),
            "frozen_success_percent": frozen_deployments[-1],
            "larger_planner_success_percent": larger_deployments[-1],
            "difference_pp": larger_deployments[-1] - frozen_deployments[-1],
        })
    frozen = np.concatenate(pooled_frozen)
    larger = np.concatenate(pooled_larger)
    difference = larger.astype(np.float32) - frozen.astype(np.float32)
    rng = np.random.default_rng(20261101)
    bootstrap = np.asarray([
        100.0 * difference[rng.integers(0, len(difference), len(difference))].mean()
        for _ in range(10000)
    ])
    result = {
        "schema": "doppler.pusht.larger_planner.v1",
        "cem_num_samples": args.num_samples,
        "independent_deployments": len(args.sources),
        "episodes": int(len(frozen)),
        "frozen_success_percent": stats(frozen_deployments),
        "larger_planner_success_percent": stats(larger_deployments),
        "gain_pp": stats([
            adapted - base
            for base, adapted in zip(frozen_deployments, larger_deployments)
        ]),
        "pooled_paired_gain_ci95_pp": np.quantile(
            bootstrap, [0.025, 0.975]
        ).tolist(),
        "pooled_rescues": rescues,
        "pooled_harms": harms,
        "rows": rows,
        "contract": (
            "same held-out starts and frozen checkpoint; only CEM candidate "
            "count changes; added test-time compute is reported explicitly"
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
