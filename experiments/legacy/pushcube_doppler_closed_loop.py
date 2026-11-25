#!/usr/bin/env python3
"""Same-start counterfactual policy adaptation on PushCubeTaskCausal-v1.

The base controller is frozen.  A small learned action adapter chooses between
two members of the same controller family (nominal delay zero or delay two)
from an observable command/response prefix.  Training labels come from
executing both policies from matched starts.  The hidden delay is retained for
auditing only and is never an adapter input.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch


import os
BENCH_ROOT = Path(os.environ.get("PAIRS_BENCH_ROOT", Path(__file__).resolve().parent / "vendor"))

if str(BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(BENCH_ROOT))

def make_env():
    # Keep training / summarization CPU-only; SAPIEN is needed only when an
    # actual simulator arm is constructed.
    import task_causal_bench.maniskill  # noqa: F401
    return gym.make(
        "PushCubeTaskCausal-v1",
        num_envs=1,
        obs_mode="state",
        reward_mode="sparse",
        control_mode="pd_ee_delta_pose",
        render_mode=None,
        sim_backend="physx_cuda",
        render_backend="sapien_cuda",
        suite_mode="hidden_nuisance",
        delay_values=(0, 2),
        mechanism_mode="nominal",
        expose_audit_info=True,
    ).unwrapped


def force_delay(env, delay: int) -> None:
    env._hidden_action_delay.fill_(int(delay))
    env._mechanism_regime.fill_(0 if int(delay) == 0 else 1)
    env._delayed_action_queue.zero_()
    env._oracle_bypass_once = False


def task_target(env, phase_step: int, succeeded: bool) -> torch.Tensor:
    tcp = env.agent.tcp.pose.p[0]
    cube = env.obj.pose.p[0]
    goal = env.goal_region.pose.p[0]
    if succeeded:
        return tcp.clone()
    if phase_step < 7:
        return torch.stack((cube[0] - 0.065, cube[1], cube[2] + 0.09))
    if phase_step < 14:
        return torch.stack((cube[0] - 0.055, cube[1], cube[2] + 0.006))
    return torch.stack((goal[0] + 0.025, goal[1], cube[2] + 0.006))


class SmithDelayController:
    def __init__(self, action_dim: int, assumed_delay: int, device):
        self.action_dim = int(action_dim)
        self.assumed_delay = int(assumed_delay)
        self.device = device
        self.pending = torch.zeros(
            self.assumed_delay, self.action_dim, dtype=torch.float32, device=device
        )

    def seed_history(self, actions: list[torch.Tensor]) -> None:
        if not self.assumed_delay:
            return
        history = actions[-self.assumed_delay :]
        if history:
            source = torch.cat(history, dim=0)
            self.pending[-len(history) :] = source

    def act(self, env, step: int, succeeded: bool) -> torch.Tensor:
        action = torch.zeros((1, self.action_dim), device=self.device)
        action[:, -1] = -1.0
        predicted_tcp = env.agent.tcp.pose.p[0]
        if self.assumed_delay:
            predicted_tcp = predicted_tcp + 0.1 * self.pending[:, :3].sum(dim=0)
        target = task_target(env, step + self.assumed_delay, succeeded)
        action[0, :3] = torch.clamp((target - predicted_tcp) / 0.1, -1.0, 1.0)
        if self.assumed_delay:
            self.pending = torch.cat((self.pending[1:], action.detach().clone()), dim=0)
        return action


def scalar(value) -> float:
    return float(torch.as_tensor(value).reshape(-1)[0].item())


def build_prefix(env, warmup_steps: int):
    action_dim = int(env.agent.single_action_space.shape[-1])
    controller = SmithDelayController(action_dim, 0, env.device)
    actions: list[torch.Tensor] = []
    response = []
    succeeded = False
    for step in range(warmup_steps):
        before = env.agent.tcp.pose.p[0].detach().clone()
        action = controller.act(env, step, succeeded)
        actions.append(action.detach().clone())
        _, _, terminated, truncated, info = env.step(action)
        after = env.agent.tcp.pose.p[0].detach().clone()
        response.extend(torch.cat((action[0, :3], after - before)).cpu().tolist())
        succeeded |= bool(scalar(info["success"]))
        if bool(scalar(torch.as_tensor(terminated) | torch.as_tensor(truncated))):
            break
    if len(response) != warmup_steps * 6:
        raise RuntimeError("episode ended before the observable response prefix completed")
    tcp = env.agent.tcp.pose.p[0].detach()
    cube = env.obj.pose.p[0].detach()
    goal = env.goal_region.pose.p[0].detach()
    feature = np.asarray(
        response + (cube - tcp).cpu().tolist() + (goal - cube).cpu().tolist(),
        dtype=np.float32,
    )
    return feature, actions, succeeded


def load_adapter(path: Path):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model = torch.nn.Sequential(
        torch.nn.Linear(int(payload["input_dim"]), int(payload["hidden_dim"])),
        torch.nn.Tanh(),
        torch.nn.Linear(int(payload["hidden_dim"]), 1),
    )
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return payload, model


def adapter_choice(feature: np.ndarray, adapter) -> tuple[int, float]:
    payload, model = adapter
    x = (feature - np.asarray(payload["feature_mean"], dtype=np.float32)) / np.asarray(
        payload["feature_std"], dtype=np.float32
    )
    with torch.no_grad():
        probability = torch.sigmoid(model(torch.from_numpy(x)[None])).item()
    return (2 if probability >= float(payload["threshold"]) else 0), probability


def rollout(env, *, seed: int, physical_delay: int, assumed_delay: int | None,
            adapter, warmup_steps: int, horizon: int):
    env.reset(seed=int(seed))
    force_delay(env, int(physical_delay))
    feature, history, succeeded = build_prefix(env, warmup_steps)
    snapshot = env.capture_counterfactual_state()
    if assumed_delay is None:
        assumed_delay, probability = adapter_choice(feature, adapter)
    else:
        probability = math.nan
    succeeded, progress = finish_from_prefix(
        env,
        snapshot=snapshot,
        history=history,
        succeeded=succeeded,
        assumed_delay=int(assumed_delay),
        warmup_steps=warmup_steps,
        horizon=horizon,
    )
    return feature, succeeded, progress, int(assumed_delay), float(probability)


def finish_from_prefix(env, *, snapshot, history: list[torch.Tensor], succeeded: bool,
                       assumed_delay: int, warmup_steps: int, horizon: int):
    """Finish one controller arm from an exact shared post-prefix snapshot."""
    env.restore_counterfactual_state(snapshot)
    controller = SmithDelayController(
        int(env.agent.single_action_space.shape[-1]), int(assumed_delay), env.device
    )
    controller.seed_history(history)
    for step in range(warmup_steps, horizon):
        action = controller.act(env, step, succeeded)
        _, _, terminated, truncated, info = env.step(action)
        succeeded |= bool(scalar(info["success"]))
        if bool(scalar(torch.as_tensor(terminated) | torch.as_tensor(truncated))):
            break
    progress = scalar(env.task_progress())
    return bool(succeeded), progress


def make_manifest(args) -> None:
    if args.output.exists():
        old = np.load(args.output, allow_pickle=False)
        expected_seeds = np.arange(args.seed_start, args.seed_start + args.episodes)
        expected_delays = np.arange(args.episodes) % 2 * 2
        if not (np.array_equal(old["seeds"], expected_seeds) and
                np.array_equal(old["physical_delays"], expected_delays)):
            raise RuntimeError(f"existing manifest differs: {args.output}")
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        seeds=np.arange(args.seed_start, args.seed_start + args.episodes, dtype=np.int64),
        physical_delays=(np.arange(args.episodes, dtype=np.int64) % 2) * 2,
        split=np.asarray([args.split]),
    )


def run_arm(args) -> None:
    manifest = np.load(args.manifest, allow_pickle=False)
    seeds = manifest["seeds"].astype(np.int64)
    delays = manifest["physical_delays"].astype(np.int64)
    if args.output.exists():
        existing = np.load(args.output, allow_pickle=False)
        if len(existing["successes"]) == len(seeds):
            print(f"SKIP complete {args.output}")
            return
    adapter = load_adapter(args.adapter) if args.adapter else None
    features, successes, progress, choices, probabilities = [], [], [], [], []
    env = make_env()
    try:
        for index, (seed, delay) in enumerate(zip(seeds, delays)):
            forced = args.assumed_delay
            if args.oracle:
                forced = int(delay)
            feat, ok, score, choice, probability = rollout(
                env,
                seed=int(seed),
                physical_delay=int(delay),
                assumed_delay=forced,
                adapter=adapter,
                warmup_steps=args.warmup_steps,
                horizon=args.horizon,
            )
            features.append(feat)
            successes.append(ok)
            progress.append(score)
            choices.append(choice)
            probabilities.append(probability)
            print(
                f"episode={index + 1}/{len(seeds)} seed={seed} delay={delay} "
                f"choice={choice} success={int(ok)} progress={score:.4f}",
                flush=True,
            )
    finally:
        env.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        seeds=seeds,
        physical_delays=delays,
        features=np.stack(features),
        successes=np.asarray(successes, dtype=np.bool_),
        progress=np.asarray(progress, dtype=np.float32),
        assumed_delays=np.asarray(choices, dtype=np.int64),
        probabilities=np.asarray(probabilities, dtype=np.float32),
        warmup_steps=np.asarray([args.warmup_steps], dtype=np.int64),
        horizon=np.asarray([args.horizon], dtype=np.int64),
    )


def collect_paired(args) -> None:
    """Collect all counterfactual arms inside one simulator process.

    Equal reset seeds across separate PhysX processes are not an exact-start
    guarantee.  This collector builds the observable prefix once, snapshots
    once, and restores that same state for delay-0, delay-2, and placebo arms.
    """
    manifest = np.load(args.manifest, allow_pickle=False)
    all_seeds = manifest["seeds"].astype(np.int64)
    all_delays = manifest["physical_delays"].astype(np.int64)
    selected = np.arange(len(all_seeds)) % args.num_shards == args.shard_index
    seeds = all_seeds[selected]
    delays = all_delays[selected]
    if not len(seeds):
        raise ValueError("empty collection shard")
    outputs = {name: args.output_dir / f"{name}.npz"
               for name in ("delay0", "delay2", "placebo0")}
    if all(path.exists() for path in outputs.values()):
        complete = True
        for path in outputs.values():
            with np.load(path, allow_pickle=False) as existing:
                successes = existing["successes"]
                complete &= (
                    len(successes) == len(seeds)
                    and successes.ndim == 2
                    and successes.shape[1] == args.repeats
                )
        if complete:
            print(f"SKIP complete exact-paired collection {args.output_dir}")
            return

    records = {
        name: {"features": [], "successes": [], "progress": [],
               "assumed_delays": [], "probabilities": []}
        for name in outputs
    }
    env = make_env()
    try:
        for index, (seed, physical_delay) in enumerate(zip(seeds, delays)):
            env.reset(seed=int(seed))
            force_delay(env, int(physical_delay))
            feature, history, prefix_success = build_prefix(env, args.warmup_steps)
            snapshot = env.capture_counterfactual_state()
            group = {
                name: {"successes": [], "progress": []}
                for name in records
            }
            arms = (("delay0", 0), ("delay2", 2), ("placebo0", 0))
            # Rotate branch order across repeats and states to remove a
            # systematic first/last-restore bias.
            for repeat in range(args.repeats):
                offset = (int(seed) + repeat) % len(arms)
                ordered = arms[offset:] + arms[:offset]
                for name, assumed_delay in ordered:
                    success, score = finish_from_prefix(
                        env,
                        snapshot=snapshot,
                        history=history,
                        succeeded=prefix_success,
                        assumed_delay=assumed_delay,
                        warmup_steps=args.warmup_steps,
                        horizon=args.horizon,
                    )
                    group[name]["successes"].append(success)
                    group[name]["progress"].append(score)
            for name, assumed_delay in arms:
                row = records[name]
                row["features"].append(feature.copy())
                row["successes"].append(group[name]["successes"])
                row["progress"].append(group[name]["progress"])
                row["assumed_delays"].append([assumed_delay] * args.repeats)
                row["probabilities"].append([math.nan] * args.repeats)
            print(
                f"group={index + 1}/{len(seeds)} seed={seed} "
                f"physical_delay={physical_delay} exact_shared_snapshot=1 "
                f"repeats={args.repeats}",
                flush=True,
            )
    finally:
        env.close()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, path in outputs.items():
        row = records[name]
        np.savez_compressed(
            path,
            seeds=seeds,
            physical_delays=delays,
            features=np.stack(row["features"]),
            successes=np.asarray(row["successes"], dtype=np.bool_),
            progress=np.asarray(row["progress"], dtype=np.float32),
            assumed_delays=np.asarray(row["assumed_delays"], dtype=np.int64),
            probabilities=np.asarray(row["probabilities"], dtype=np.float32),
            warmup_steps=np.asarray([args.warmup_steps], dtype=np.int64),
            horizon=np.asarray([args.horizon], dtype=np.int64),
            repeats=np.asarray([args.repeats], dtype=np.int64),
            collection_contract=np.asarray([
                "one_reset_one_prefix_one_snapshot_randomized_repeated_restores"
            ]),
        )


def evaluate_paired(args) -> None:
    """Evaluate every method from one shared prefix snapshot per episode.

    Separate simulator processes are not bitwise reproducible under GPU PhysX,
    even when reset seeds match.  Paired rescue/harm statistics therefore
    require all methods to branch from the same in-process snapshot.
    """
    manifest = np.load(args.manifest, allow_pickle=False)
    all_seeds = manifest["seeds"].astype(np.int64)
    all_delays = manifest["physical_delays"].astype(np.int64)
    selected = np.arange(len(all_seeds)) % args.num_shards == args.shard_index
    seeds = all_seeds[selected]
    delays = all_delays[selected]
    if not len(seeds):
        raise ValueError("empty evaluation shard")

    adapters = {
        "paired": load_adapter(args.adapter_dir / "paired.pt"),
        "unpaired": load_adapter(args.adapter_dir / "unpaired.pt"),
        "shuffled": load_adapter(args.adapter_dir / "shuffled.pt"),
    }
    names = ("frozen", "paired", "unpaired", "shuffled", "oracle")
    outputs = {name: args.output_dir / f"{name}.npz" for name in names}
    if all(path.exists() for path in outputs.values()):
        complete = True
        for path in outputs.values():
            with np.load(path, allow_pickle=False) as existing:
                complete &= len(existing["successes"]) == len(seeds)
        if complete:
            print(f"SKIP complete exact-paired evaluation {args.output_dir}")
            return

    records = {
        name: {"features": [], "successes": [], "progress": [],
               "assumed_delays": [], "probabilities": []}
        for name in names
    }
    env = make_env()
    try:
        for index, (seed, physical_delay) in enumerate(zip(seeds, delays)):
            env.reset(seed=int(seed))
            force_delay(env, int(physical_delay))
            feature, history, prefix_success = build_prefix(env, args.warmup_steps)
            snapshot = env.capture_counterfactual_state()
            choices = {"frozen": (0, math.nan), "oracle": (int(physical_delay), math.nan)}
            for name, adapter in adapters.items():
                choices[name] = adapter_choice(feature, adapter)
            for name in names:
                assumed_delay, probability = choices[name]
                success, score = finish_from_prefix(
                    env,
                    snapshot=snapshot,
                    history=history,
                    succeeded=prefix_success,
                    assumed_delay=int(assumed_delay),
                    warmup_steps=args.warmup_steps,
                    horizon=args.horizon,
                )
                row = records[name]
                row["features"].append(feature.copy())
                row["successes"].append(success)
                row["progress"].append(score)
                row["assumed_delays"].append(assumed_delay)
                row["probabilities"].append(probability)
            print(
                f"eval_group={index + 1}/{len(seeds)} seed={seed} "
                f"physical_delay={physical_delay} exact_shared_snapshot=1",
                flush=True,
            )
    finally:
        env.close()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, path in outputs.items():
        row = records[name]
        np.savez_compressed(
            path,
            seeds=seeds,
            physical_delays=delays,
            features=np.stack(row["features"]),
            successes=np.asarray(row["successes"], dtype=np.bool_),
            progress=np.asarray(row["progress"], dtype=np.float32),
            assumed_delays=np.asarray(row["assumed_delays"], dtype=np.int64),
            probabilities=np.asarray(row["probabilities"], dtype=np.float32),
            warmup_steps=np.asarray([args.warmup_steps], dtype=np.int64),
            horizon=np.asarray([args.horizon], dtype=np.int64),
            evaluation_contract=np.asarray(
                ["one_reset_one_prefix_one_snapshot_five_method_restores"]
            ),
        )


def merge_paired_evaluation(args) -> None:
    """Merge state-sharded paired evaluations while preserving method arms."""
    args.output_dir.mkdir(parents=True, exist_ok=True)
    merged = {}
    for name in ("frozen", "paired", "unpaired", "shuffled", "oracle"):
        shards = []
        for shard_index in range(args.num_shards):
            path = args.input_dir / f"shard{shard_index:03d}" / f"{name}.npz"
            if not path.is_file():
                raise FileNotFoundError(path)
            shards.append(dict(np.load(path, allow_pickle=False)))
        order = np.argsort(np.concatenate([row["seeds"] for row in shards]))
        row = {}
        for key in ("seeds", "physical_delays", "features", "successes", "progress",
                    "assumed_delays", "probabilities"):
            row[key] = np.concatenate([part[key] for part in shards], axis=0)[order]
        row["warmup_steps"] = shards[0]["warmup_steps"]
        row["horizon"] = shards[0]["horizon"]
        row["evaluation_contract"] = np.asarray(
            ["state_sharded_one_reset_one_prefix_one_snapshot_five_method_restores"]
        )
        merged[name] = row
        np.savez_compressed(args.output_dir / f"{name}.npz", **row)

    reference = merged["frozen"]
    for name, row in merged.items():
        if not np.array_equal(reference["seeds"], row["seeds"]):
            raise RuntimeError(f"merged evaluation seed mismatch for {name}")
        if not np.array_equal(reference["physical_delays"], row["physical_delays"]):
            raise RuntimeError(f"merged evaluation delay mismatch for {name}")
        error = float(np.max(np.abs(reference["features"] - row["features"])))
        if error != 0.0:
            raise RuntimeError(f"merged exact-prefix mismatch for {name}: {error}")
    print(
        f"MERGED exact-paired evaluation episodes={len(reference['seeds'])} "
        f"shards={args.num_shards}"
    )


def merge_paired(args) -> None:
    """Merge state-sharded exact-paired collections without mixing arms."""
    args.output_dir.mkdir(parents=True, exist_ok=True)
    merged = {}
    for name in ("delay0", "delay2", "placebo0"):
        shards = []
        for shard_index in range(args.num_shards):
            path = args.input_dir / f"shard{shard_index:03d}" / f"{name}.npz"
            if not path.is_file():
                raise FileNotFoundError(path)
            shards.append(dict(np.load(path, allow_pickle=False)))
        order = np.argsort(np.concatenate([row["seeds"] for row in shards]))
        row = {}
        for key in ("seeds", "physical_delays", "features", "successes", "progress",
                    "assumed_delays", "probabilities"):
            row[key] = np.concatenate([part[key] for part in shards], axis=0)[order]
        row["warmup_steps"] = shards[0]["warmup_steps"]
        row["horizon"] = shards[0]["horizon"]
        row["repeats"] = shards[0].get(
            "repeats", np.asarray([1], dtype=np.int64)
        )
        row["collection_contract"] = np.asarray(
            ["state_sharded_repeated_same_snapshot_interventions"]
        )
        merged[name] = row
        np.savez_compressed(args.output_dir / f"{name}.npz", **row)

    reference = merged["delay0"]
    for name, row in merged.items():
        if not np.array_equal(reference["seeds"], row["seeds"]):
            raise RuntimeError(f"merged seed mismatch for {name}")
        if not np.array_equal(reference["physical_delays"], row["physical_delays"]):
            raise RuntimeError(f"merged physical-delay mismatch for {name}")
        error = float(np.max(np.abs(reference["features"] - row["features"])))
        if error != 0.0:
            raise RuntimeError(f"merged exact-prefix mismatch for {name}: {error}")
    print(f"MERGED exact-paired groups={len(reference['seeds'])} shards={args.num_shards}")


def preference_probability(
    successes0: np.ndarray,
    successes2: np.ndarray,
    *,
    seed: int,
    samples: int = 8192,
) -> np.ndarray:
    """Posterior probability that arm 2 has higher success than arm 0."""
    successes0 = np.asarray(successes0, dtype=np.float32)
    successes2 = np.asarray(successes2, dtype=np.float32)
    if successes0.ndim == 1:
        successes0 = successes0[:, None]
    if successes2.ndim == 1:
        successes2 = successes2[:, None]
    if successes0.shape != successes2.shape:
        raise RuntimeError("paired repeat tensors have different shapes")
    repeats = successes0.shape[1]
    count0 = successes0.sum(axis=1)
    count2 = successes2.sum(axis=1)
    rng = np.random.default_rng(seed)
    draw0 = rng.beta(
        1.0 + count0[None], 1.0 + repeats - count0[None],
        size=(samples, len(count0)),
    )
    draw2 = rng.beta(
        1.0 + count2[None], 1.0 + repeats - count2[None],
        size=(samples, len(count2)),
    )
    return (draw2 > draw0).mean(axis=0).astype(np.float32)


def load_collection(root: Path, confidence: float, max_placebo_fpr: float):
    rows = {}
    for name in ("delay0", "delay2", "placebo0"):
        rows[name] = dict(np.load(root / f"{name}.npz", allow_pickle=False))
    reference = rows["delay0"]
    for name, row in rows.items():
        for key in ("seeds", "physical_delays"):
            if not np.array_equal(reference[key], row[key]):
                raise RuntimeError(f"same-start alignment failed for {name}:{key}")
        max_error = float(np.max(np.abs(reference["features"] - row["features"])))
        if max_error > 1e-6:
            raise RuntimeError(
                f"same-start observable prefix mismatch for {name}: max_abs={max_error}"
            )
    placebo = rows["placebo0"]
    success0 = np.asarray(reference["successes"], dtype=np.float32)
    placebo_success = np.asarray(placebo["successes"], dtype=np.float32)
    if success0.ndim == 1:
        success0 = success0[:, None]
    if placebo_success.ndim == 1:
        placebo_success = placebo_success[:, None]
    placebo_probability = preference_probability(
        success0, placebo_success, seed=20261101
    )
    placebo_false_positive = float(np.mean(
        (placebo_probability >= confidence)
        | (placebo_probability <= 1.0 - confidence)
    ))
    if placebo_false_positive > max_placebo_fpr:
        raise RuntimeError(
            "identical-action placebo false-positive gate failed: "
            f"rate={placebo_false_positive:.4f} limit={max_placebo_fpr:.4f}"
        )
    placebo_global_gap = float(abs(success0.mean() - placebo_success.mean()))
    progress0 = np.asarray(reference["progress"], dtype=np.float32)
    placebo_progress = np.asarray(placebo["progress"], dtype=np.float32)
    progress_error = float(np.max(np.abs(progress0 - placebo_progress)))
    # Long-horizon GPU PhysX contact produces small continuous-potential
    # variation even when terminal success is exactly reproducible.  Progress
    # is therefore diagnostic only; it must not create preference labels.
    rows["placebo_progress_max_abs"] = progress_error
    rows["placebo_false_positive_rate"] = placebo_false_positive
    rows["placebo_global_success_gap"] = placebo_global_gap
    return rows


def deranged_permutation(length: int, rng: np.random.Generator) -> np.ndarray:
    """Return a reproducible permutation with no state retaining its own label."""
    permutation = rng.permutation(length)
    fixed = np.flatnonzero(permutation == np.arange(length))
    if len(fixed) == 1:
        source = int(fixed[0])
        target = (source + 1) % length
        permutation[source], permutation[target] = (
            permutation[target], permutation[source]
        )
    elif len(fixed) > 1:
        permutation[fixed] = np.roll(permutation[fixed], 1)
    if np.any(permutation == np.arange(length)):
        raise RuntimeError("failed to construct a deranged label permutation")
    return permutation


def train_one(features, successes0, successes2, physical_delays, variant: str,
              seed: int, output: Path, epochs: int, hidden_dim: int,
              confidence: float):
    rng = np.random.default_rng(seed)
    outcomes0 = np.asarray(successes0, dtype=np.float32).copy()
    outcomes2 = np.asarray(successes2, dtype=np.float32).copy()
    if outcomes0.ndim == 1:
        outcomes0 = outcomes0[:, None]
    if outcomes2.ndim == 1:
        outcomes2 = outcomes2[:, None]
    source_indices = np.arange(len(outcomes0))
    control_contract = "same-state outcome pair"
    if variant == "unpaired":
        # Move the complete two-action outcome tuple to another context.  This
        # preserves outcome marginals, effect magnitudes, class balance, and
        # interaction count while removing state-specific attribution.  The
        # previous one-sided permutation kept factual u0 tied to the context
        # and leaked the hidden delay into the control label.
        source_indices = deranged_permutation(len(outcomes0), rng)
        outcomes0 = outcomes0[source_indices]
        outcomes2 = outcomes2[source_indices]
        control_contract = "whole outcome-pair permutation across states"
    elif variant == "shuffled":
        swap = rng.random(len(outcomes0)) < 0.5
        outcomes0[swap], outcomes2[swap] = (
            outcomes2[swap].copy(), outcomes0[swap].copy()
        )
        control_contract = "within-state action-label swap"
    u0 = outcomes0.mean(axis=1)
    u2 = outcomes2.mean(axis=1)
    difference = u2 - u0
    posterior = preference_probability(
        outcomes0, outcomes2, seed=seed + 50_000
    )
    informative = np.flatnonzero(
        (posterior >= confidence) | (posterior <= 1.0 - confidence)
    )
    if len(informative) < 8:
        raise RuntimeError(f"{variant} has only {len(informative)} informative groups")
    rng.shuffle(informative)
    cut = max(1, int(round(0.8 * len(informative))))
    train_index, val_index = informative[:cut], informative[cut:]
    if not len(val_index):
        val_index = train_index[-1:]
    mean = features[train_index].mean(axis=0)
    std = features[train_index].std(axis=0)
    std[std < 1e-5] = 1.0
    x = torch.from_numpy(((features - mean) / std).astype(np.float32))
    y = torch.from_numpy((posterior > 0.5).astype(np.float32))
    weight = torch.from_numpy(
        np.clip(2.0 * np.abs(posterior - 0.5), 0.05, 1.0).astype(np.float32)
    )
    torch.manual_seed(seed)
    model = torch.nn.Sequential(
        torch.nn.Linear(features.shape[1], hidden_dim),
        torch.nn.Tanh(),
        torch.nn.Linear(hidden_dim, 1),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=2e-3)
    best, best_state, patience = -1.0, None, 0
    train_tensor = torch.as_tensor(train_index, dtype=torch.long)
    val_tensor = torch.as_tensor(val_index, dtype=torch.long)
    for epoch in range(epochs):
        model.train()
        logits = model(x[train_tensor]).squeeze(-1)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits, y[train_tensor], weight=weight[train_tensor]
        )
        optimizer.zero_grad(); loss.backward(); optimizer.step()
        model.eval()
        with torch.no_grad():
            pred = (model(x[val_tensor]).squeeze(-1) >= 0).float()
            accuracy = float((pred == y[val_tensor]).float().mean())
        if accuracy > best + 1e-8:
            best = accuracy
            best_state = {k: value.detach().clone() for k, value in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
        if patience >= 40:
            break
    model.load_state_dict(best_state)
    paired0 = np.asarray(successes0, dtype=np.float32)
    paired2 = np.asarray(successes2, dtype=np.float32)
    if paired0.ndim == 1:
        paired0 = paired0[:, None]
    if paired2.ndim == 1:
        paired2 = paired2[:, None]
    paired_difference = paired2.mean(axis=1) - paired0.mean(axis=1)
    paired_pairs = sorted(zip(
        paired0.mean(axis=1).tolist(), paired2.mean(axis=1).tolist()
    ))
    control_pairs = sorted(zip(u0.tolist(), u2.tolist()))
    positive_rate_by_delay = {}
    informative_mask = np.zeros(len(difference), dtype=bool)
    informative_mask[informative] = True
    for delay in sorted(np.unique(physical_delays).tolist()):
        mask = (physical_delays == delay) & informative_mask
        positive_rate_by_delay[str(int(delay))] = (
            float((difference[mask] > 0).mean()) if np.any(mask) else None
        )
    finite_rates = [value for value in positive_rate_by_delay.values()
                    if value is not None]
    delay_label_gap = (
        float(max(finite_rates) - min(finite_rates))
        if len(finite_rates) >= 2 else 0.0
    )
    audit = {
        "control_contract": control_contract,
        "label_source_fixed_points": int(np.sum(source_indices == np.arange(len(u0)))),
        "outcome_pair_multiset_preserved": paired_pairs == control_pairs,
        "effect_multiset_preserved": bool(np.array_equal(
            np.sort(paired_difference), np.sort(difference)
        )),
        "positive_label_rate_by_physical_delay": positive_rate_by_delay,
        "positive_label_rate_gap_across_delays": delay_label_gap,
        "posterior_confidence_threshold": float(confidence),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "schema": "doppler.pushcube.observable_response_adapter.v1",
        "variant": variant,
        "input_dim": int(features.shape[1]),
        "hidden_dim": int(hidden_dim),
        "feature_mean": mean.tolist(),
        "feature_std": std.tolist(),
        "threshold": 0.5,
        "state_dict": model.state_dict(),
        "informative_groups": int(len(informative)),
        "train_groups": int(len(train_index)),
        "validation_groups": int(len(val_index)),
        "validation_accuracy": best,
        "training_seed": int(seed),
        "label_source_indices": source_indices.tolist(),
        "control_audit": audit,
        "input_contract": "observable issued-command and TCP-response prefix plus task geometry",
        "label_contract": "same-start terminal success difference only",
    }, output)
    return {"variant": variant, "informative_groups": int(len(informative)),
            "validation_accuracy": best, "control_audit": audit}


def train_adapters(args) -> None:
    rows = load_collection(
        args.collection, args.preference_confidence, args.max_placebo_fpr
    )
    features = rows["delay0"]["features"].astype(np.float32)
    successes0 = rows["delay0"]["successes"].astype(np.float32)
    successes2 = rows["delay2"]["successes"].astype(np.float32)
    physical_delays = rows["delay0"]["physical_delays"].astype(np.int64)
    reports = []
    for offset, variant in enumerate(("paired", "unpaired", "shuffled")):
        reports.append(train_one(
            features, successes0, successes2, physical_delays, variant,
            args.seed + offset, args.output_dir / f"{variant}.pt",
            args.epochs, args.hidden_dim, args.preference_confidence,
        ))
    (args.output_dir / "training_summary.json").write_text(
        json.dumps({
            "placebo_terminal_outcome_pass": True,
            "placebo_false_positive_rate": rows["placebo_false_positive_rate"],
            "placebo_global_success_gap": rows["placebo_global_success_gap"],
            "max_placebo_false_positive_rate": args.max_placebo_fpr,
            "placebo_progress_max_abs_diagnostic": rows["placebo_progress_max_abs"],
            "label_contract": (
                "Beta-Bernoulli posterior preference from repeated terminal "
                "successes; progress never labels"
            ),
            "unpaired_contract": (
                "complete (utility_action0, utility_action2) tuples are deranged "
                "across contexts; both one-arm marginals and the effect multiset are preserved"
            ),
            "reports": reports,
        }, indent=2) + "\n"
    )
    print(json.dumps(reports, indent=2))


def summarize(args) -> None:
    names = ("frozen", "paired", "unpaired", "shuffled", "oracle")
    rows = {name: dict(np.load(args.eval_dir / f"{name}.npz", allow_pickle=False))
            for name in names}
    reference = rows["frozen"]
    for name, row in rows.items():
        feature_error = float(np.max(np.abs(reference["features"] - row["features"])))
        if not (np.array_equal(reference["seeds"], row["seeds"]) and
                np.array_equal(reference["physical_delays"], row["physical_delays"]) and
                feature_error <= 1e-6):
            raise RuntimeError(f"held-out paired evaluation alignment failed for {name}")
    baseline = reference["successes"].astype(bool)
    aggregate = {}
    for name, row in rows.items():
        success = row["successes"].astype(bool)
        aggregate[name] = {
            "episodes": int(len(success)),
            "success_percent": 100.0 * float(success.mean()),
            "regime_0_success_percent": 100.0 * float(success[row["physical_delays"] == 0].mean()),
            "regime_2_success_percent": 100.0 * float(success[row["physical_delays"] == 2].mean()),
            "rescued_vs_frozen": int(np.sum(success & ~baseline)),
            "harmed_vs_frozen": int(np.sum(~success & baseline)),
            "delay2_choice_percent": 100.0 * float((row["assumed_delays"] == 2).mean()),
        }
    rng = np.random.default_rng(20261031)
    delta = rows["paired"]["successes"].astype(np.float32) - baseline.astype(np.float32)
    boot = np.asarray([delta[rng.integers(0, len(delta), len(delta))].mean()
                       for _ in range(10000)]) * 100.0
    result = {
        "schema": "doppler.pushcube.closed_loop_validation.v1",
        "scope": args.scope,
        "aggregate": aggregate,
        "paired_minus_frozen_bootstrap_95ci_pp": np.quantile(boot, [0.025, 0.975]).tolist(),
        "decisions": {
            "closed_loop_positive": aggregate["paired"]["success_percent"] > aggregate["frozen"]["success_percent"],
            "paired_beats_controls": aggregate["paired"]["success_percent"] > max(
                aggregate["unpaired"]["success_percent"], aggregate["shuffled"]["success_percent"]
            ),
            "oracle_headroom_remains": aggregate["oracle"]["success_percent"] > aggregate["paired"]["success_percent"],
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser()
    sub = root.add_subparsers(dest="command", required=True)
    p = sub.add_parser("manifest")
    p.add_argument("--output", type=Path, required=True); p.add_argument("--seed-start", type=int, required=True)
    p.add_argument("--episodes", type=int, required=True); p.add_argument("--split", required=True)
    p.set_defaults(func=make_manifest)
    p = sub.add_parser("arm")
    p.add_argument("--manifest", type=Path, required=True); p.add_argument("--output", type=Path, required=True)
    p.add_argument("--assumed-delay", type=int, choices=[0, 2]); p.add_argument("--adapter", type=Path)
    p.add_argument("--oracle", action="store_true"); p.add_argument("--warmup-steps", type=int, default=4)
    p.add_argument("--horizon", type=int, default=50); p.set_defaults(func=run_arm)
    p = sub.add_parser("collect-paired")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--warmup-steps", type=int, default=4)
    p.add_argument("--horizon", type=int, default=50)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.set_defaults(func=collect_paired)
    p = sub.add_parser("merge-paired")
    p.add_argument("--input-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--num-shards", type=int, required=True)
    p.set_defaults(func=merge_paired)
    p = sub.add_parser("eval-paired")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--adapter-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--warmup-steps", type=int, default=4)
    p.add_argument("--horizon", type=int, default=50)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.set_defaults(func=evaluate_paired)
    p = sub.add_parser("merge-eval-paired")
    p.add_argument("--input-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--num-shards", type=int, required=True)
    p.set_defaults(func=merge_paired_evaluation)
    p = sub.add_parser("train")
    p.add_argument("--collection", type=Path, required=True); p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=31031); p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--hidden-dim", type=int, default=24)
    p.add_argument("--preference-confidence", type=float, default=0.90)
    p.add_argument("--max-placebo-fpr", type=float, default=0.10)
    p.set_defaults(func=train_adapters)
    p = sub.add_parser("summarize")
    p.add_argument("--eval-dir", type=Path, required=True); p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--scope",
        default="development validation; formal test split remains untouched",
    )
    p.set_defaults(func=summarize)
    return root


if __name__ == "__main__":
    arguments = parser().parse_args()
    arguments.func(arguments)
