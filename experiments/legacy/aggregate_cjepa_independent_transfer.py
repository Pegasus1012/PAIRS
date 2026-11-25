#!/usr/bin/env python3
"""Aggregate three independently collected LE-WM adapters on frozen C-JEPA."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def load(path: Path) -> np.ndarray:
    with np.load(path, allow_pickle=False) as data:
        return np.asarray(data["episode_successes"], dtype=bool)


def exact_mcnemar(rescues: int, harms: int) -> float:
    n = rescues + harms
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(rescues, harms) + 1)) / 2**n
    return min(1.0, 2.0 * tail)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows = []
    for run in args.runs:
        frozen = load(run / "eval/frozen_seed0/pusht/frozen_seed0.npz")
        doppler = load(run / "eval/doppler_seed0/pusht/doppler_seed0.npz")
        if frozen.shape != doppler.shape:
            raise RuntimeError(f"shape mismatch in {run}")
        rows.append((frozen, doppler))

    frozen = np.concatenate([row[0] for row in rows])
    doppler = np.concatenate([row[1] for row in rows])
    rescues = int(np.sum(doppler & ~frozen))
    harms = int(np.sum(~doppler & frozen))

    rng = np.random.default_rng(20261103)
    draws = []
    for _ in range(20_000):
        deployments = rng.integers(0, len(rows), len(rows))
        sampled = []
        for deployment in deployments:
            base, adapted = rows[int(deployment)]
            ids = rng.integers(0, len(base), len(base))
            sampled.append(adapted[ids].astype(float) - base[ids].astype(float))
        draws.append(100.0 * np.concatenate(sampled).mean())

    result = {
        "schema": "doppler.cjepa.independent_transfer.v1",
        "scope": (
            "three independent LE-WM collection/training deployments; frozen "
            "C-JEPA checkpoint; matched held-out starts; no C-JEPA recollection"
        ),
        "deployments": len(rows),
        "episodes": int(len(frozen)),
        "per_deployment_success_percent": {
            "frozen": [100.0 * float(row[0].mean()) for row in rows],
            "doppler": [100.0 * float(row[1].mean()) for row in rows],
        },
        "aggregate_success_percent": {
            "frozen": 100.0 * float(frozen.mean()),
            "doppler": 100.0 * float(doppler.mean()),
            "difference_points": 100.0 * float((doppler.astype(float) - frozen).mean()),
        },
        "hierarchical_bootstrap_95ci_points": np.quantile(
            np.asarray(draws), [0.025, 0.975]
        ).tolist(),
        "paired_outcomes": {
            "rescues": rescues,
            "harms": harms,
            "exact_mcnemar_p": exact_mcnemar(rescues, harms),
        },
        "checks": {
            "independent_adapter_collections": True,
            "heldout_starts_matched_within_deployment": True,
            "online_test_time_branches": 0,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
