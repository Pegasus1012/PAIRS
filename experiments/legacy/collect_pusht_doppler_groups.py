#!/usr/bin/env python3
"""Collect exact same-state PushT action-sequence outcome groups.

Each output file is one interruption-safe causal measurement group:
the physical state is restored exactly, only the candidate action sequence is
changed, and the measured label is peak target overlap over the branch.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import hydra
import h5py
import numpy as np
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from sklearn import preprocessing
from torchvision.transforms import v2 as transforms


ROOT = Path(__file__).resolve().parent
LEWM_REPO = ROOT / "repos" / "le-wm"
SWM_REPO = ROOT / "repos" / "stable-worldmodel"
sys.path[:0] = [str(LEWM_REPO), str(SWM_REPO)]

import stable_pretraining as spt  # noqa: E402
import stable_worldmodel as swm  # noqa: E402
from stable_worldmodel.world.world import _extract_init_goal  # noqa: E402


def image_transform(size):
    return transforms.Compose(
        [
            transforms.ToImage(),
            transforms.ToDtype(torch.float32, scale=True),
            transforms.Normalize(**spt.data.dataset_stats.ImageNet),
            transforms.Resize(size=size),
        ]
    )


def build_runtime(args):
    with initialize_config_dir(
        version_base=None, config_dir=str(LEWM_REPO / "config" / "eval")
    ):
        overrides = [
            "policy=pusht/lewm",
            "eval.num_eval=1",
            f"seed={args.planner_seed}",
        ]
        if args.policy_family == "tdmpc2":
            overrides.append("solver=tdmpc2_mppi")
        cfg = compose(
            config_name="pusht",
            overrides=overrides,
        )
    cfg.world.max_episode_steps = 2 * int(cfg.eval.eval_budget)
    cfg.world.num_envs = 1
    if args.policy_family == "tdmpc2":
        cfg.eval.dataset_name = args.dataset_name
        cfg.dataset.keys_to_cache = ["action", "state", "goal_state"]
        # TD-MPC2 was trained on one physical 2-D action per model step.
        cfg.plan_config.horizon = int(args.plan_horizon)
        cfg.plan_config.receding_horizon = int(args.receding_horizon)
        cfg.plan_config.action_block = 1
        cfg.solver.num_samples = int(args.mppi_samples)
        cfg.solver.num_elites = int(args.mppi_elites)
        cfg.solver.num_pi_trajs = int(args.mppi_pi_trajs)
        cfg.solver.iterations = int(args.mppi_iterations)
        cfg.solver.min_std = float(args.mppi_min_std)
        cfg.solver.max_std = float(args.mppi_max_std)
    OmegaConf.update(
        cfg,
        "world.contact_motion_rotation_degrees",
        float(args.contact_rotation),
        force_add=True,
    )
    if args.action_rotation_state_split_x is not None:
        OmegaConf.update(
            cfg, "world.action_rotation_state_split_x",
            float(args.action_rotation_state_split_x), force_add=True,
        )
        OmegaConf.update(
            cfg, "world.action_rotation_left_degrees",
            float(args.action_rotation_left_degrees), force_add=True,
        )
        OmegaConf.update(
            cfg, "world.action_rotation_right_degrees",
            float(args.action_rotation_right_degrees), force_add=True,
        )
    OmegaConf.update(
        cfg,
        "world.contact_response_context_steps",
        int(args.contact_response_steps),
        force_add=True,
    )
    world = swm.World(**cfg.world, image_shape=(224, 224))

    dataset_kwargs = {
        "keys_to_cache": cfg.dataset.keys_to_cache,
        "cache_dir": ROOT / "data",
    }
    if args.dataset is not None:
        dataset_kwargs["path"] = args.dataset
        dataset = swm.data.HDF5Dataset(**dataset_kwargs)
    else:
        dataset = swm.data.HDF5Dataset(
            cfg.eval.dataset_name, **dataset_kwargs
        )
    process = {}
    for col in cfg.dataset.keys_to_cache:
        if col == "pixels":
            continue
        scaler = preprocessing.StandardScaler()
        values = dataset.get_col_data(col)
        values = values[~np.isnan(values).any(axis=1)]
        scaler.fit(values)
        process[col] = scaler
        if col != "action":
            process[f"goal_{col}"] = scaler

    model = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = model.to(args.device).eval()
    model.requires_grad_(False)
    model.interpolate_pos_encoding = True
    if args.policy_family == "tdmpc2":
        # TD-MPC2's actor and planner operate in raw [-1, 1] action space.
        process.pop("action", None)
    solver_cfg = OmegaConf.to_container(cfg.solver, resolve=True)
    solver_cfg.pop("model", None)
    solver_cfg["device"] = args.device
    solver_cfg["seed"] = args.planner_seed
    solver = hydra.utils.instantiate(solver_cfg, model=model)
    policy = swm.policy.WorldModelPolicy(
        solver=solver,
        config=swm.PlanConfig(**cfg.plan_config),
        process=process,
        transform={
            "pixels": image_transform(cfg.eval.img_size),
            "goal": image_transform(cfg.eval.img_size),
        },
    )
    world.set_policy(policy)
    return cfg, dataset, world, policy, process


def inverse_actions(process, sequences):
    shape = sequences.shape
    flat = sequences.reshape(-1, 2)
    if "action" in process:
        flat = process["action"].inverse_transform(flat)
    # Match WorldModelPolicy: it inverse-transforms standardized actions but
    # does not clip them before env.step.  Clipping here made the measured
    # base branch differ from the factual plan whenever a command exceeded
    # the declared Box bounds, even though PushT's step implementation
    # executes the supplied command as-is.
    return flat.reshape(shape).astype(np.float32)


def diverse_candidates(mean, elites, count):
    candidates = torch.cat([mean[:, None], elites], dim=1)[0]
    flat = candidates.flatten(1)
    chosen = [0]
    while len(chosen) < min(count, len(candidates)):
        distances = torch.cdist(flat, flat[chosen]).min(dim=1).values
        distances[chosen] = -1
        chosen.append(int(distances.argmax().item()))
    return candidates[chosen], chosen


def mixed_candidates(
    mean, elites, variance, count, generator, exploration_scale,
    exploration_std_floor,
):
    """Mix policy-supported elites with mechanism-agnostic residual probes.

    Restricting measurements to model-selected elites can leave no useful
    action support precisely when the model is wrong.  The residual probes are
    antithetic Gaussian perturbations around the frozen mean; they introduce
    no rotation/delay/mechanism-specific parameterization.
    """
    if count < 2:
        return mean[0:1], ["base_mean"]
    elite_budget = min(len(elites[0]), max(1, (count - 1) // 2))
    supported, chosen = diverse_candidates(mean, elites, elite_budget + 1)
    candidates = [x for x in supported]
    sources = ["base_mean"] + [f"cem_elite_{i - 1}" for i in chosen[1:]]

    if isinstance(variance, list):
        variance = variance[-1]
    std = torch.as_tensor(variance)[0].clamp_min(0).sqrt()
    std = std.clamp_min(float(exploration_std_floor))
    while len(candidates) < count:
        noise = torch.randn(
            mean[0].shape, generator=generator, dtype=mean.dtype
        )
        for sign in (1.0, -1.0):
            if len(candidates) >= count:
                break
            candidates.append(
                mean[0] + sign * float(exploration_scale) * std * noise
            )
            sources.append("residual_probe_pos" if sign > 0 else "residual_probe_neg")
    return torch.stack(candidates), sources


def structured_candidates(
    mean, elites, variance, count, exploration_scale, exploration_std_floor,
):
    """Exploratory 2-D antithetic probes with the same eight-branch budget.

    These are constant x/y action offsets.  They encode no shift mechanism,
    but unlike independent 50-D noise they can be compared across states.
    The original mixed mode remains the formal/default collection protocol.
    """
    if count != 8:
        raise ValueError("structured candidate mode requires exactly 8 branches")
    supported, chosen = diverse_candidates(mean, elites, 4)
    candidates = [x for x in supported]
    sources = ["base_mean"] + [f"cem_elite_{i - 1}" for i in chosen[1:]]
    if isinstance(variance, list):
        variance = variance[-1]
    std = torch.as_tensor(variance)[0].clamp_min(0).sqrt()
    axis_scales = std.clamp_min(float(exploration_std_floor)).mean(dim=0)
    for axis in range(2):
        for sign in (1.0, -1.0):
            delta = torch.zeros_like(mean[0])
            delta[:, axis] = sign * float(exploration_scale) * axis_scales[axis]
            candidates.append(mean[0] + delta)
            sources.append(f"structured_axis{axis}_{'pos' if sign > 0 else 'neg'}")
    return torch.stack(candidates), sources


def basis_candidates(mean, basis_path, count):
    """Generate shared antithetic probes in a fixed planner-supported basis."""
    with np.load(basis_path, allow_pickle=False) as data:
        deltas = np.asarray(data["normalized_deltas"], dtype=np.float32)
    expected = 1 + 2 * len(deltas)
    if count != expected:
        raise ValueError(
            f"basis with rank {len(deltas)} requires {expected} candidates, "
            f"got {count}"
        )
    base = mean[0]
    delta_tensor = torch.as_tensor(deltas, dtype=base.dtype)
    if tuple(delta_tensor.shape[1:]) != tuple(base.reshape(-1, 2).shape):
        raise ValueError(
            f"basis shape {tuple(delta_tensor.shape[1:])} does not match "
            f"plan shape {tuple(base.reshape(-1, 2).shape)}"
        )
    delta_tensor = delta_tensor.reshape(len(deltas), *base.shape)
    candidates = [base]
    coefficients = [np.zeros(len(deltas), dtype=np.float32)]
    sources = ["base_mean"]
    for basis_i, delta in enumerate(delta_tensor):
        for sign, name in ((1.0, "pos"), (-1.0, "neg")):
            candidates.append(base + sign * delta)
            coefficient = np.zeros(len(deltas), dtype=np.float32)
            coefficient[basis_i] = sign
            coefficients.append(coefficient)
            sources.append(f"shared_basis_{basis_i}_{name}")
    return (
        torch.stack(candidates),
        sources,
        np.stack(coefficients),
    )


def canonical_normalized_actions(process, raw_sequences):
    """Return model-space actions that exactly match the executed actions."""
    if "action" not in process:
        return raw_sequences.astype(np.float32)
    shape = raw_sequences.shape
    normalized = process["action"].transform(raw_sequences.reshape(-1, 2))
    return normalized.reshape(shape).astype(np.float32)


def single_raw_action(action):
    """Remove only singleton vector-env axes from one physical action."""
    if torch.is_tensor(action):
        action = action.detach().cpu().numpy()
    action = np.asarray(action, dtype=np.float32)
    while action.ndim > 1 and action.shape[0] == 1:
        action = action[0]
    if action.shape != (2,):
        raise ValueError(f"expected one 2-D PushT action, got {action.shape}")
    return action.copy()


def score_candidates_with_frozen_world_model(policy, raw_info, normalized):
    """Score the *executed* candidate plans with the planner's native cost.

    This mirrors CEMSolver's candidate-axis expansion, but performs no search:
    every measured branch is passed through the frozen cost model exactly once.
    Lower values are preferred by the released planner.
    """
    prepared = policy._prepare_info(dict(raw_info))
    normalized = np.asarray(normalized, dtype=np.float32)
    expected_values = policy.solver.horizon * policy.solver.action_dim
    if int(np.prod(normalized.shape[1:])) != expected_values:
        raise ValueError(
            "candidate plan cannot be restored to the planner layout: "
            f"got {normalized.shape[1:]}, expected "
            f"({policy.solver.horizon}, {policy.solver.action_dim})"
        )
    # Measurement stores physical environment steps as [plan_len, 2].  LE-WM
    # plans in blocked form [horizon, 2 * action_block]; restore that native
    # layout before asking the frozen model for its cost.
    normalized = normalized.reshape(
        len(normalized), policy.solver.horizon, policy.solver.action_dim
    )
    candidates = torch.as_tensor(
        normalized, dtype=policy.solver._dtype, device=policy.solver.device
    ).unsqueeze(0)
    sample_count = candidates.shape[1]
    expanded = {}
    for key, value in prepared.items():
        if torch.is_tensor(value):
            target_dtype = (
                policy.solver._dtype if value.is_floating_point() else None
            )
            value = value.to(
                device=policy.solver.device, dtype=target_dtype
            )
            expanded[key] = value.unsqueeze(1).expand(
                value.shape[0], sample_count, *value.shape[1:]
            ).clone()
        elif isinstance(value, np.ndarray):
            expanded[key] = np.repeat(value[:, None, ...], sample_count, axis=1)
        else:
            expanded[key] = value
    with torch.inference_mode():
        costs = policy.solver.model.get_cost(expanded, candidates)
    costs = costs.detach().cpu().numpy()
    if costs.shape != (1, sample_count):
        raise ValueError(
            f"native cost returned {costs.shape}, expected {(1, sample_count)}"
        )
    return costs[0].astype(np.float32)


def reset_replay_to_query(
    env, episode_seed, initial_state, goal_state, factual_prefix,
    expected_doppler_state, tolerance,
):
    """Rebuild Chipmunk state, then replay the factual prefix exactly.

    Restoring Pymunk body poses alone does not restore its cached contact
    arbiters.  Reconstructing the space from the episode start is slower, but
    makes same-action controls meaningful at contact-rich query states.
    """
    env.reset(
        seed=int(episode_seed),
        options={
            "state": np.asarray(initial_state, dtype=np.float64).copy(),
            "goal_state": np.asarray(goal_state, dtype=np.float64).copy(),
        },
    )
    for action in factual_prefix:
        env.step(np.asarray(action, dtype=np.float32))
    actual = np.asarray(env._get_info()["doppler_state"], dtype=np.float64)
    expected = np.asarray(expected_doppler_state, dtype=np.float64)
    error = float(np.max(np.abs(actual - expected)))
    if error > float(tolerance):
        raise RuntimeError(
            "reset-replayed query state does not match factual state: "
            f"max_abs={error:.9g} tolerance={tolerance:.9g}"
        )
    return error


def branch_rollout(env, sequence):
    scores = [float(env._get_info()["task_score"])]
    rewards = []
    terminated = False
    for action in sequence:
        _, reward, done, _, info = env.step(action)
        scores.append(float(info["task_score"]))
        rewards.append(float(reward))
        terminated = terminated or bool(done)
    return {
        "peak_score": float(max(scores)),
        "final_score": float(scores[-1]),
        "score_gain": float(max(scores) - scores[0]),
        "mean_reward": float(np.mean(rewards)),
        "ever_success": terminated,
        "score_trace": np.asarray(scores, dtype=np.float32),
        "final_observation": env._get_obs().copy(),
    }


def reset_replay_world_to_query(
    world, episode_seed, initial_state, goal_state, factual_prefix,
    expected_doppler_state, tolerance,
):
    """Restore a query through the wrapped world and refresh policy inputs."""
    world.reset(
        seed=int(episode_seed),
        options={
            "state": np.asarray(initial_state, dtype=np.float64).copy(),
            "goal_state": np.asarray(goal_state, dtype=np.float64).copy(),
        },
    )
    for action in factual_prefix:
        _, _, terminated, truncated, world.infos = world.envs.step(
            np.asarray(action, dtype=np.float32).reshape(1, 2)
        )
        if bool(terminated[0] or truncated[0]):
            raise RuntimeError("factual prefix terminated before the query state")
    raw_env = world.envs.envs[0].unwrapped
    actual = np.asarray(raw_env._get_info()["doppler_state"], dtype=np.float64)
    expected = np.asarray(expected_doppler_state, dtype=np.float64)
    error = float(np.max(np.abs(actual - expected)))
    if error > float(tolerance):
        raise RuntimeError(
            "wrapped reset-replay query state mismatch: "
            f"max_abs={error:.9g} tolerance={tolerance:.9g}"
        )
    return error


def branch_and_resume_rollout(
    world, policy, sequence, continuation_steps, solver_rng_state,
):
    """Execute one deployed action chunk, then resume the frozen planner.

    Every same-state branch receives the same saved planner RNG state. This
    prevents stochastic CEM samples from masquerading as action effects.
    """
    raw_env = world.envs.envs[0].unwrapped
    initial_score = float(raw_env._get_info()["task_score"])
    branch_scores = [initial_score]
    full_scores = [initial_score]
    rewards = []
    terminated = truncated = False

    for action in sequence:
        _, reward, term, trunc, world.infos = world.envs.step(
            np.asarray(action, dtype=np.float32).reshape(1, 2)
        )
        score = float(raw_env._get_info()["task_score"])
        branch_scores.append(score)
        full_scores.append(score)
        rewards.append(float(reward[0]))
        terminated = bool(term[0])
        truncated = bool(trunc[0])
        if terminated or truncated:
            break

    continuation_actions = []
    if not (terminated or truncated):
        if solver_rng_state is not None:
            policy.solver.torch_gen.set_state(solver_rng_state.clone())
        world.infos["_needs_flush"] = np.ones(1, dtype=bool)
        for _ in range(int(continuation_steps)):
            action = policy.get_action(world.infos)
            continuation_actions.append(single_raw_action(action))
            _, reward, term, trunc, world.infos = world.envs.step(action)
            full_scores.append(float(raw_env._get_info()["task_score"]))
            rewards.append(float(reward[0]))
            terminated = bool(term[0])
            truncated = bool(trunc[0])
            if terminated or truncated:
                break

    return {
        "branch_peak_score": float(max(branch_scores)),
        "branch_final_score": float(branch_scores[-1]),
        "task_return": float(max(full_scores)),
        "final_score": float(full_scores[-1]),
        "mean_reward": float(np.mean(rewards)) if rewards else 0.0,
        "ever_success": terminated,
        "branch_score_trace": np.asarray(branch_scores, dtype=np.float32),
        "score_trace": np.asarray(full_scores, dtype=np.float32),
        "continuation_actions": np.asarray(
            continuation_actions, dtype=np.float32
        ).reshape(-1, 2),
    }


def atomic_save(path, **arrays):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(tmp, path)


def first_env_value(info, key):
    """Copy one environment's observable model input without hidden fields."""
    if key not in info:
        raise KeyError(f"runtime info is missing required observable field: {key}")
    value = info[key]
    if torch.is_tensor(value):
        value = value.detach().cpu().numpy()
    value = np.asarray(value)
    # EnvPool uses a leading environment axis.  Some wrappers additionally
    # retain a singleton history axis; the model accepts either, so only strip
    # the unambiguous environment axis here.
    if value.ndim > 1 and value.shape[0] == 1:
        value = value[0]
    return np.asarray(value, dtype=np.float32).copy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--checkpoint", type=Path, default=ROOT / "checkpoints/pusht/lewm_object.ckpt"
    )
    parser.add_argument(
        "--policy-family", choices=("lewm", "tdmpc2"), default="lewm"
    )
    parser.add_argument(
        "--dataset-name",
        default="pusht_tdmpc2_state_v2",
        help="dataset basename under STABLEWM_HOME/datasets for TD-MPC2",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="optional explicit HDF5 path (recommended for TD-MPC2)",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--contact-rotation", type=float, default=90.0)
    parser.add_argument("--action-rotation-state-split-x", type=float, default=None)
    parser.add_argument("--action-rotation-left-degrees", type=float, default=30.0)
    parser.add_argument("--action-rotation-right-degrees", type=float, default=-30.0)
    parser.add_argument("--planner-seed", type=int, default=47027)
    parser.add_argument("--plan-horizon", type=int, default=10)
    parser.add_argument("--receding-horizon", type=int, default=1)
    parser.add_argument("--mppi-samples", type=int, default=512)
    parser.add_argument("--mppi-elites", type=int, default=64)
    parser.add_argument("--mppi-pi-trajs", type=int, default=24)
    parser.add_argument("--mppi-iterations", type=int, default=6)
    parser.add_argument("--mppi-min-std", type=float, default=0.05)
    parser.add_argument("--mppi-max-std", type=float, default=2.0)
    parser.add_argument("--max-starts", type=int, default=0)
    parser.add_argument("--queries-per-start", type=int, default=2)
    parser.add_argument("--candidates", type=int, default=8)
    parser.add_argument(
        "--candidate-mode", choices=(
            "elites", "mixed", "structured", "angle_grid", "basis"
        ),
        default="mixed"
    )
    parser.add_argument("--candidate-basis", type=Path, default=None)
    parser.add_argument(
        "--candidate-angles", type=float, nargs="+",
        default=[0.0, -45.0, -30.0, -15.0, 15.0, 30.0, 45.0],
    )
    parser.add_argument("--contact-response-steps", type=int, default=0)
    parser.add_argument("--wait-for-contact-response", action="store_true")
    parser.add_argument("--max-prefix-steps", type=int, default=50)
    parser.add_argument("--exploration-scale", type=float, default=1.5)
    parser.add_argument("--exploration-std-floor", type=float, default=0.35)
    parser.add_argument(
        "--restore-mode", choices=("reset_replay", "body_snapshot"),
        default="reset_replay",
        help=(
            "reset_replay reconstructs the physics space and replays the "
            "factual prefix; body_snapshot is legacy/debug-only"
        ),
    )
    parser.add_argument("--restore-tolerance", type=float, default=1e-7)
    parser.add_argument(
        "--continuation-steps", type=int, default=0,
        help=(
            "If positive, execute only one deployed receding-horizon chunk "
            "per candidate and then resume the frozen planner for this many "
            "steps. The resulting full-trajectory peak score is task_return."
        ),
    )
    parser.add_argument(
        "--branch-steps", type=int, default=0,
        help="Executed candidate steps; 0 uses policy.flatten_receding_horizon.",
    )
    parser.add_argument("--start-offset", type=int, default=0)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cfg, dataset, world, policy, process = build_runtime(args)
    with np.load(args.manifest, allow_pickle=False) as manifest:
        if "eval_episodes" in manifest.files and "eval_start_steps" in manifest.files:
            episodes = np.asarray(manifest["eval_episodes"], dtype=np.int64)
            starts = np.asarray(manifest["eval_start_steps"], dtype=np.int64)
        elif "selection_indices" in manifest.files:
            if args.dataset is None:
                raise ValueError(
                    "selection-index manifests require an explicit --dataset path"
                )
            rows = np.asarray(manifest["selection_indices"], dtype=np.int64)
            with h5py.File(args.dataset, "r") as source:
                episodes = np.asarray(source["episode_idx"])[rows].astype(np.int64)
                starts = np.asarray(source["step_idx"])[rows].astype(np.int64)
        else:
            raise KeyError(
                "manifest requires eval_episodes/eval_start_steps or selection_indices"
            )
        goal_offset = int(manifest["goal_offset_steps"])
    stop = len(episodes) if args.max_starts <= 0 else min(
        len(episodes), args.start_offset + args.max_starts
    )

    raw_env = world.envs.envs[0].unwrapped
    completed = 0
    for manifest_i in range(args.start_offset, stop):
        init_state, goal_state, _ = _extract_init_goal(
            dataset,
            [int(episodes[manifest_i])],
            [int(starts[manifest_i])],
            goal_offset,
        )
        episode_seed = int(
            init_state.get("seed", [args.planner_seed + manifest_i])[0]
        )
        initial_state = np.asarray(init_state["state"][0]).copy()
        initial_goal_state = np.asarray(goal_state["goal_state"][0]).copy()
        world.reset(
            seed=episode_seed,
            options={
                "state": initial_state,
                "goal_state": initial_goal_state,
            },
        )
        world.infos["_needs_flush"] = np.ones(1, dtype=bool)
        factual_prefix = []
        done = False
        if args.wait_for_contact_response:
            for _ in range(args.max_prefix_steps):
                if bool(raw_env._get_info()["doppler_contact_response_ready"]):
                    break
                action = policy.get_action(world.infos)
                factual_prefix.append(single_raw_action(action))
                _, _, term, trunc, world.infos = world.envs.step(action)
                done = bool(term[0] or trunc[0])
                if done:
                    break
            if done or not bool(
                raw_env._get_info()["doppler_contact_response_ready"]
            ):
                continue
            # Query from one common state after the observable contact belief
            # is complete.  Flush cached plans so candidate zero is exactly a
            # newly generated factual plan from this state.
            world.infos["_needs_flush"] = np.ones(1, dtype=bool)
        for query_i in range(args.queries_per_start):
            group_path = args.output_dir / f"group_{manifest_i:04d}_{query_i:02d}.npz"
            if group_path.exists():
                completed += 1
                # Advance baseline by one full receding horizon so resume
                # reaches the next query state deterministically.
                for _ in range(policy.flatten_receding_horizon):
                    action = policy.get_action(world.infos)
                    factual_prefix.append(single_raw_action(action))
                    _, _, term, trunc, world.infos = world.envs.step(action)
                    done = bool(term[0] or trunc[0])
                    if done:
                        break
                if done:
                    break
                continue

            snapshot = (
                raw_env.get_physics_snapshot()
                if args.restore_mode == "body_snapshot" else None
            )
            # Keep the full-precision physics state for the 1e-7 replay
            # audit.  Float32 rounding alone can exceed that tolerance at
            # PushT's coordinate scale; the learner still stores float32.
            expected_doppler_state = np.asarray(
                raw_env._get_info()["doppler_state"], dtype=np.float64
            )
            state_feature = expected_doppler_state.astype(np.float32)
            contact_info = raw_env._get_info()
            contact_response_context = np.asarray(
                contact_info["doppler_contact_response_context"],
                dtype=np.float32,
            ).copy()
            contact_response_ready = np.asarray(
                contact_info["doppler_contact_response_ready"],
                dtype=bool,
            )
            # Store the exact *observable* input consumed by the actor.  This
            # makes policy updating independent of the legacy handcrafted
            # doppler feature and prevents train/deploy input mismatch.
            model_state = first_env_value(world.infos, "state")
            model_goal_state = first_env_value(world.infos, "goal_state")
            first_action = policy.get_action(world.infos)
            outputs = policy.last_solver_outputs
            mean = outputs["actions"]
            elites = outputs["final_topk_candidates"]
            if args.candidate_mode == "angle_grid":
                if args.candidates != len(args.candidate_angles):
                    raise ValueError(
                        "angle_grid requires --candidates to equal the number "
                        "of --candidate-angles"
                    )
                base_normalized = mean.detach().cpu().numpy().reshape(1, -1, 2)
                base_raw = inverse_actions(process, base_normalized)[0]
                raw_sequences = []
                for angle in args.candidate_angles:
                    radians = np.deg2rad(float(angle))
                    matrix = np.asarray(
                        [[np.cos(radians), -np.sin(radians)],
                         [np.sin(radians), np.cos(radians)]],
                        dtype=np.float32,
                    )
                    raw_sequences.append(base_raw @ matrix.T)
                raw_sequences = np.asarray(raw_sequences, dtype=np.float32)
                normalized = canonical_normalized_actions(process, raw_sequences)
                candidate_sources = [f"angle_{angle:g}" for angle in args.candidate_angles]
                elite_indices = np.full(len(normalized), -1, dtype=np.int64)
                candidate_coefficients = np.empty((len(normalized), 0), dtype=np.float32)
            elif args.candidate_mode == "basis":
                if args.candidate_basis is None:
                    raise ValueError("basis mode requires --candidate-basis")
                normalized, candidate_sources, candidate_coefficients = basis_candidates(
                    mean, args.candidate_basis, args.candidates
                )
                elite_indices = np.full(len(normalized), -1, dtype=np.int64)
            elif args.candidate_mode == "mixed":
                probe_generator = torch.Generator().manual_seed(
                    args.planner_seed * 1_000_003
                    + manifest_i * 101 + query_i
                )
                normalized, candidate_sources = mixed_candidates(
                    mean, elites, outputs["var"], args.candidates,
                    probe_generator, args.exploration_scale,
                    args.exploration_std_floor,
                )
                elite_indices = np.full(len(normalized), -1, dtype=np.int64)
                candidate_coefficients = np.empty((len(normalized), 0), dtype=np.float32)
            elif args.candidate_mode == "structured":
                normalized, candidate_sources = structured_candidates(
                    mean, elites, outputs["var"], args.candidates,
                    args.exploration_scale, args.exploration_std_floor,
                )
                elite_indices = np.full(len(normalized), -1, dtype=np.int64)
                candidate_coefficients = np.empty((len(normalized), 0), dtype=np.float32)
            else:
                normalized, elite_indices = diverse_candidates(
                    mean, elites, args.candidates
                )
                candidate_sources = [
                    "base_mean" if i == 0 else f"cem_elite_{idx - 1}"
                    for i, idx in enumerate(elite_indices)
                ]
                candidate_coefficients = np.empty((len(normalized), 0), dtype=np.float32)
            if args.candidate_mode != "angle_grid":
                normalized = normalized.numpy().reshape(len(normalized), -1, 2)
                raw_sequences = inverse_actions(process, normalized)
                normalized = canonical_normalized_actions(process, raw_sequences)

            # Evaluate precisely the plans that will be executed below.  This
            # directly tests the frozen planner's imagined ordering against
            # matched physical outcomes; no learned diagnostic proxy is used.
            world_model_costs = score_candidates_with_frozen_world_model(
                policy, world.infos, normalized
            )

            measured_branch_steps = (
                int(args.branch_steps)
                if args.branch_steps > 0
                else int(policy.flatten_receding_horizon)
            )
            if measured_branch_steps > raw_sequences.shape[1]:
                raise ValueError(
                    f"branch steps {measured_branch_steps} exceed candidate "
                    f"length {raw_sequences.shape[1]}"
                )
            continuation_rng_state = (
                policy.solver.torch_gen.get_state().clone()
                if args.continuation_steps > 0
                and hasattr(policy.solver, "torch_gen")
                else None
            )

            restore_errors = []

            def restore_query():
                if args.continuation_steps > 0:
                    if args.restore_mode != "reset_replay":
                        raise ValueError(
                            "branch-and-resume requires restore-mode reset_replay"
                        )
                    restore_errors.append(
                        reset_replay_world_to_query(
                            world, episode_seed, initial_state,
                            initial_goal_state, factual_prefix,
                            expected_doppler_state, args.restore_tolerance,
                        )
                    )
                elif args.restore_mode == "body_snapshot":
                    raw_env.set_physics_snapshot(snapshot)
                    restore_errors.append(0.0)
                else:
                    restore_errors.append(
                        reset_replay_to_query(
                            raw_env, episode_seed, initial_state,
                            initial_goal_state, factual_prefix,
                            expected_doppler_state,
                            args.restore_tolerance,
                        )
                    )

            runs = []
            for seq in raw_sequences:
                restore_query()
                if args.continuation_steps > 0:
                    runs.append(
                        branch_and_resume_rollout(
                            world, policy, seq[:measured_branch_steps],
                            args.continuation_steps, continuation_rng_state,
                        )
                    )
                else:
                    runs.append(branch_rollout(raw_env, seq))
            # Identical-action placebo: candidate zero is replayed once more.
            restore_query()
            if args.continuation_steps > 0:
                placebo = branch_and_resume_rollout(
                    world, policy, raw_sequences[0, :measured_branch_steps],
                    args.continuation_steps, continuation_rng_state,
                )
            else:
                placebo = branch_rollout(raw_env, raw_sequences[0])
            placebo_error = float(
                np.max(
                    np.abs(placebo["score_trace"] - runs[0]["score_trace"])
                )
            )
            restore_query()
            atomic_save(
                group_path,
                schema=np.asarray(
                    "doppler.pusht.branch_resume_group.v1"
                    if args.continuation_steps > 0
                    else "doppler.pusht.counterfactual_group.v1"
                ),
                manifest_index=np.asarray(manifest_i),
                query_index=np.asarray(query_i),
                episode=np.asarray(episodes[manifest_i]),
                start_step=np.asarray(starts[manifest_i]),
                state_feature=state_feature,
                contact_response_context=contact_response_context,
                contact_response_ready=contact_response_ready,
                model_state=model_state,
                model_goal_state=model_goal_state,
                normalized_sequences=normalized.astype(np.float32),
                world_model_costs=world_model_costs,
                world_model_score_contract=np.asarray(
                    "released_frozen_planner_native_endpoint_latent_mse;lower_is_better"
                ),
                hidden_contact_rotation_degrees=np.asarray(
                    float(args.contact_rotation), dtype=np.float32
                ),
                raw_sequences=raw_sequences,
                peak_scores=np.asarray(
                    [
                        x["task_return"]
                        if args.continuation_steps > 0 else x["peak_score"]
                        for x in runs
                    ],
                    dtype=np.float32,
                ),
                branch_peak_scores=np.asarray(
                    [
                        x["branch_peak_score"]
                        if args.continuation_steps > 0 else x["peak_score"]
                        for x in runs
                    ],
                    dtype=np.float32,
                ),
                final_scores=np.asarray([x["final_score"] for x in runs], dtype=np.float32),
                score_gains=np.asarray(
                    [
                        x["task_return"] - x["branch_score_trace"][0]
                        if args.continuation_steps > 0 else x["score_gain"]
                        for x in runs
                    ],
                    dtype=np.float32,
                ),
                task_returns=np.asarray(
                    [
                        x["task_return"]
                        if args.continuation_steps > 0 else x["peak_score"]
                        for x in runs
                    ],
                    dtype=np.float32,
                ),
                ever_success=np.asarray([x["ever_success"] for x in runs]),
                elite_indices=np.asarray(elite_indices, dtype=np.int64),
                candidate_sources=np.asarray(candidate_sources),
                candidate_coefficients=candidate_coefficients,
                candidate_basis=np.asarray(
                    str(args.candidate_basis.resolve())
                    if args.candidate_basis is not None else ""
                ),
                candidate_mode=np.asarray(args.candidate_mode),
                candidate_angles=np.asarray(
                    args.candidate_angles if args.candidate_mode == "angle_grid" else [],
                    dtype=np.float32,
                ),
                placebo_score_trace_error=np.asarray(placebo_error),
                restore_mode=np.asarray(args.restore_mode),
                restore_max_abs_error=np.asarray(max(restore_errors)),
                factual_prefix_actions=np.asarray(
                    factual_prefix, dtype=np.float32
                ).reshape(-1, 2),
                factual_query_action=single_raw_action(first_action),
                branch_steps=np.asarray(
                    measured_branch_steps
                    if args.continuation_steps > 0 else raw_sequences.shape[1]
                ),
                continuation_steps=np.asarray(args.continuation_steps),
                label_contract=np.asarray(
                    "branch_then_frozen_planner_peak_task_score"
                    if args.continuation_steps > 0
                    else "branch_peak_task_score"
                ),
            )
            print(
                json.dumps(
                    {
                        "group": str(group_path),
                        "score_range": float(
                            max(
                                x["task_return"]
                                if args.continuation_steps > 0 else x["peak_score"]
                                for x in runs
                            )
                            - min(
                                x["task_return"]
                                if args.continuation_steps > 0 else x["peak_score"]
                                for x in runs
                            )
                        ),
                        "placebo_error": placebo_error,
                    }
                ),
                flush=True,
            )
            completed += 1

            # Continue the factual deployment using the exact frozen chunk
            # measured as candidate zero. Branch-and-resume calls mutate the
            # policy's internal action buffer, so replay the saved chunk
            # explicitly instead of accidentally consuming a branch-specific
            # continuation plan.
            if args.continuation_steps > 0:
                factual_chunk = raw_sequences[0, :measured_branch_steps]
                for raw_action in factual_chunk:
                    factual_prefix.append(single_raw_action(raw_action))
                    _, _, term, trunc, world.infos = world.envs.step(
                        np.asarray(raw_action, dtype=np.float32).reshape(1, 2)
                    )
                    done = bool(term[0] or trunc[0])
                    if done:
                        break
                if not done:
                    world.infos["_needs_flush"] = np.ones(1, dtype=bool)
            else:
                # Its first action was already returned above.
                factual_prefix.append(single_raw_action(first_action))
                _, _, term, trunc, world.infos = world.envs.step(first_action)
                done = bool(term[0] or trunc[0])
                for _ in range(policy.flatten_receding_horizon - 1):
                    if done:
                        break
                    action = policy.get_action(world.infos)
                    factual_prefix.append(single_raw_action(action))
                    _, _, term, trunc, world.infos = world.envs.step(action)
                    done = bool(term[0] or trunc[0])
            if done:
                break

    report = {
        "schema": "doppler.pusht.group_collection_progress.v1",
        "manifest": str(args.manifest.resolve()),
        "output_dir": str(args.output_dir.resolve()),
        "groups_completed_by_this_invocation": completed,
        "placebo_required_zero_error": True,
        "restore_mode": args.restore_mode,
        "restore_tolerance": args.restore_tolerance,
        "branch_label": (
            "peak PushT target overlap over "
            f"{args.plan_horizon}-step elite sequence"
        ),
        "deployment_policy_during_collection": (
            f"frozen {args.policy_family}+"
            f"{'bounded MPPI' if args.policy_family == 'tdmpc2' else 'CEM'} mean"
        ),
        "training_input_contract": "observable state and goal_state saved per group",
    }
    (args.output_dir / "progress.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    world.close()


if __name__ == "__main__":
    main()
