#!/usr/bin/env python3
"""Create disjoint, mechanism-balanced PushT train/test start manifests."""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np


def reset_seed(episode: int, step: int) -> int:
    return (episode * 1_000_003 + step * 9_176 + 0xD0) % (2**31 - 1)


def regime(episode: int, step: int) -> int:
    rng = np.random.default_rng(reset_seed(episode, step) ^ 0x5EEDC0DE)
    return int(rng.choice([-30, 30]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-size", type=int, default=64)
    parser.add_argument("--test-size", type=int, default=50)
    parser.add_argument("--test-splits", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261030)
    parser.add_argument("--goal-offset", type=int, default=25)
    parser.add_argument("--eval-budget", type=int, default=50)
    parser.add_argument(
        "--exclude-manifests",
        type=Path,
        nargs="*",
        default=(),
        help="existing manifests whose selection_indices must not be reused",
    )
    args = parser.parse_args()
    sizes = [args.train_size] + [args.test_size] * args.test_splits
    if any(size % 2 for size in sizes):
        raise ValueError("all split sizes must be even for exact regime balance")

    with h5py.File(args.dataset, "r") as data:
        episodes = np.asarray(data["episode_idx"])
        steps = np.asarray(data["step_idx"])
        lengths = np.asarray(data["ep_len"])
    valid = steps <= (lengths[episodes] - args.goal_offset - 1)
    excluded = set()
    for path in args.exclude_manifests:
        with np.load(path, allow_pickle=False) as manifest:
            excluded.update(
                int(value) for value in np.asarray(manifest["selection_indices"])
            )
    valid_rows = np.asarray(
        [row for row in np.flatnonzero(valid) if int(row) not in excluded],
        dtype=np.int64,
    )
    rng = np.random.default_rng(args.seed)
    required_per_regime = sum(sizes) // 2
    pools = {-30: [], 30: []}
    for row in valid_rows[rng.permutation(len(valid_rows))]:
        value = regime(int(episodes[row]), int(steps[row]))
        if len(pools[value]) < required_per_regime:
            pools[value].append(int(row))
        if all(len(pool) == required_per_regime for pool in pools.values()):
            break
    if not all(len(pool) == required_per_regime for pool in pools.values()):
        raise RuntimeError("could not construct balanced hidden-regime splits")
    pools = {key: np.asarray(value, dtype=np.int64) for key, value in pools.items()}
    offsets = {-30: 0, 30: 0}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    names = ["train"] + [f"test_seed{i}" for i in range(args.test_splits)]
    for name, size in zip(names, sizes):
        chosen = []
        for value in (-30, 30):
            lo, hi = offsets[value], offsets[value] + size // 2
            chosen.extend(pools[value][lo:hi].tolist())
            offsets[value] = hi
        chosen = np.sort(np.asarray(chosen, dtype=np.int64))
        np.savez(
            args.output_dir / f"{name}.npz",
            selection_indices=chosen,
            dataset_name=np.asarray("pusht_expert_train"),
            goal_offset_steps=np.asarray(args.goal_offset, dtype=np.int64),
            eval_budget=np.asarray(args.eval_budget, dtype=np.int64),
            hidden_rotation_degrees=np.asarray(
                [regime(int(episodes[i]), int(steps[i])) for i in chosen],
                dtype=np.int16,
            ),
        )
        print(name, len(chosen), {-30: size // 2, 30: size // 2})


if __name__ == "__main__":
    main()
