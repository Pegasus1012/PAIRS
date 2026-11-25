#!/usr/bin/env python3
"""CPU regression test for exact PushT reset-and-replay branching."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "repos" / "stable-worldmodel"))

from stable_worldmodel.envs.pusht.env import PushT  # noqa: E402


def trace(env, sequence):
    values = [float(env._get_info()["task_score"])]
    for action in sequence:
        _, _, _, _, info = env.step(action)
        values.append(float(info["task_score"]))
    return np.asarray(values, dtype=np.float64)


def reset_replay(env, seed, initial_state, goal_state, prefix):
    env.reset(
        seed=seed,
        options={"state": initial_state.copy(), "goal_state": goal_state.copy()},
    )
    for action in prefix:
        env.step(action)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--contact-rotation", type=float, default=45.0)
    parser.add_argument("--prefix-steps", type=int, default=8)
    parser.add_argument("--branch-steps", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    reset_errors, snapshot_errors, state_errors = [], [], []
    for seed in range(args.seeds):
        env = PushT(
            render_mode="rgb_array",
            contact_motion_rotation_degrees=args.contact_rotation,
        )
        observation, _ = env.reset(seed=10000 + seed)
        sampled_state = np.asarray(observation["state"], dtype=np.float64)
        goal_state = np.asarray(env.goal_state, dtype=np.float64).copy()
        # The production collector receives an explicit dataset state on the
        # factual rollout and every replay.  Reproduce that contract here;
        # comparing a sampled reset with an explicit-state reset is a
        # different initialization protocol.
        env.reset(
            seed=10000 + seed,
            options={"state": sampled_state.copy(), "goal_state": goal_state.copy()},
        )
        # Preserve the exact reset option, not the post-reset observation;
        # the latter is not a lossless simulator serialization.
        initial_state = sampled_state.copy()
        prefix = []
        for _ in range(args.prefix_steps):
            state = np.asarray(env._get_obs(), dtype=np.float64)
            toward_block = np.clip((state[2:4] - state[:2]) / 100.0, -1, 1)
            action = toward_block.astype(np.float32)
            prefix.append(action)
            env.step(action)
        expected = np.asarray(env._get_info()["doppler_state"], dtype=np.float64)
        snapshot = env.get_physics_snapshot()
        rng = np.random.default_rng(seed ^ 0xD0)
        sequence = rng.uniform(-0.8, 0.8, size=(args.branch_steps, 2)).astype(
            np.float32
        )

        first_snapshot = trace(env, sequence)
        env.set_physics_snapshot(snapshot)
        second_snapshot = trace(env, sequence)
        snapshot_errors.append(float(np.max(np.abs(first_snapshot-second_snapshot))))

        reset_replay(env, 10000 + seed, initial_state, goal_state, prefix)
        actual = np.asarray(env._get_info()["doppler_state"], dtype=np.float64)
        state_errors.append(float(np.max(np.abs(actual - expected))))
        first_reset = trace(env, sequence)
        reset_replay(env, 10000 + seed, initial_state, goal_state, prefix)
        second_reset = trace(env, sequence)
        reset_errors.append(float(np.max(np.abs(first_reset-second_reset))))
        env.close()

    report = {
        "schema": "doppler.pusht.reset_replay_cpu_regression.v1",
        "seeds": args.seeds,
        "contact_rotation_degrees": args.contact_rotation,
        "reset_replay_state_max_abs": max(state_errors, default=0.0),
        "reset_replay_placebo_max_abs": max(reset_errors, default=0.0),
        "body_snapshot_placebo_max_abs": max(snapshot_errors, default=0.0),
        "reset_replay_pass": bool(
            max(state_errors, default=0.0) <= 1e-7
            and max(reset_errors, default=0.0) <= 1e-7
        ),
        "per_seed": {
            "state_errors": state_errors,
            "reset_replay_placebo_errors": reset_errors,
            "body_snapshot_placebo_errors": snapshot_errors,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    os.replace(temporary, args.output)
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["reset_replay_pass"] else 3)


if __name__ == "__main__":
    main()
