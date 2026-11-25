"""Opt-in evaluator hooks. Upstream evaluation and historical artifacts unchanged."""
from __future__ import annotations

import os
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(ROOT / "repos/le-wm"), str(ROOT / "repos/stable-worldmodel")]


def install_hooks(trace_path=None, model_adapter=None):
    import stable_worldmodel as swm
    from stable_worldmodel.policy import WorldModelPolicy
    from model_adapter import install

    original_init = WorldModelPolicy.__init__
    original_get_action = WorldModelPolicy.get_action

    def initialize(policy, *args, **kwargs):
        original_init(policy, *args, **kwargs)
        if model_adapter:
            install(policy.solver.model, model_adapter)

    WorldModelPolicy.__init__ = initialize

    def get_action(policy, info, **kwargs):
        # All three arms replan once at the first complete observable prefix.
        # Otherwise the WM update cannot affect the buffered first 25 steps,
        # while an execution-side head can act immediately after step three.
        ready = np.asarray(info["doppler_response_ready"]).reshape(-1).astype(bool)
        previous = getattr(policy, "_effect_previous_ready", np.zeros_like(ready))
        for i in np.flatnonzero(ready & ~previous):
            policy._action_buffer[int(i)].clear()
            if getattr(policy, "_next_init", None) is not None:
                policy._next_init[int(i)] = 0
        policy._effect_previous_ready = ready.copy()
        return original_get_action(policy, info, **kwargs)

    WorldModelPolicy.get_action = get_action
    if trace_path is None:
        return
    if model_adapter:
        raise ValueError("collection must use the frozen original world model")
    original_actions = swm.World._get_actions
    original_iter = swm.World._run_iter

    def encode(world, key="pixels"):
        policy, model = world.policy, world.policy.solver.model
        pixels = np.asarray(world.infos[key])[:, -1:]
        prepared = policy._prepare_info({"pixels": pixels})["pixels"]
        device = next(model.parameters()).device
        # Diagnostic encoder calls must not advance planner RNG streams.
        with torch.random.fork_rng(), torch.inference_mode():
            return model.encode({"pixels": prepared.to(device)})["emb"][:, -1].float().cpu().numpy().copy()

    def actions(world):
        if not hasattr(world, "_effect_trace"):
            world._effect_trace = {"z": [encode(world)], "goal_z": encode(world, "goal"),
                                   "actions": [], "alive": [], "contexts": [], "scores": []}
        trace = world._effect_trace
        t = len(trace["actions"])
        if t == 3:
            trace["context"] = np.asarray(world.infos["doppler_response_context"])[:, -1].copy()
            trace["ready"] = np.asarray(world.infos["doppler_response_ready"]).reshape(world.num_envs, -1)[:, -1].copy()
        alive = ~np.asarray(world.infos.get("terminated", np.zeros((world.num_envs, 1), bool))).reshape(world.num_envs, -1)[:, -1]
        command = np.asarray(original_actions(world)).copy()
        if t == 3:
            # The five commands are already buffered at the shared prefix:
            # this is a genuine decision-time prediction, not hindsight.
            future = []
            for i, buffer in enumerate(world.policy._action_buffer):
                if alive[i] and len(buffer) >= 4:
                    block = torch.stack(list(buffer)[:4]).float().cpu().numpy()
                    if "action" in world.policy.process:
                        block = world.policy.process["action"].inverse_transform(block)
                    future.append(np.concatenate([command[i:i+1], block], 0))
                else:
                    future.append(np.full((5, 2), np.nan))
            trace["decision_commands"] = np.stack(future)
        # Environment applies the specified correction before hidden physics.
        # Record that observable executed command, never the hidden rotation.
        corrected = command.copy()
        for i, env in enumerate(world.envs.envs):
            env = env.unwrapped
            angle = env.command_compensation_degrees if t >= env.command_compensation_warmup_steps else 0.
            radians = np.deg2rad(angle)
            rotation = np.array([[np.cos(radians), -np.sin(radians)], [np.sin(radians), np.cos(radians)]])
            corrected[i] = rotation @ command[i]
        trace["actions"].append(corrected)
        trace["alive"].append(alive.copy())
        return command

    def run_iter(world, *args, on_step=None, **kwargs):
        def step(current):
            # Existing callback restores goal fields and computes outcomes.
            if on_step:
                on_step(current)
            trace = current._effect_trace
            trace["z"].append(encode(current))
            score = np.asarray(current.infos["task_score"]).reshape(current.num_envs, -1)[:, -1]
            trace["scores"].append(score.copy())
        yield from original_iter(world, *args, on_step=step, **kwargs)
        trace = world._effect_trace
        if "context" not in trace:
            raise RuntimeError("rollout ended before shared response prefix")
        policy, model = world.policy, world.policy.solver.model
        action = np.stack(trace["actions"], 1).astype(np.float32)
        alive = np.stack(trace["alive"], 1).astype(bool)
        # Batch rollout may stop when every episode terminates. Align cached
        # tensors to the fixed budget; padded actions are explicitly invalid,
        # never counted as observed transitions in predictor losses.
        budget = int(kwargs.get("max_steps", 50))
        missing = budget - action.shape[1]
        if missing > 0:
            action = np.pad(action, ((0,0),(0,missing),(0,0)))
            alive = np.pad(alive, ((0,0),(0,missing)), constant_values=False)
            trace["z"].extend([trace["z"][-1].copy() for _ in range(missing)])
            trace["scores"].extend([trace["scores"][-1].copy() for _ in range(missing)])
        finite_action = np.where(np.isfinite(action), action, 0)
        scaler = policy.process["action"]
        scaled = scaler.transform(finite_action.reshape(-1, 2)).reshape(action.shape)
        # Whole five-action blocks starting immediately after the prefix.
        times = np.arange(3, action.shape[1] - 4, 5)
        blocks = np.stack([scaled[:, t:t+5].reshape(world.num_envs, 10) for t in times], 1)
        device = next(model.parameters()).device
        with torch.inference_mode():
            act_emb = model.action_encoder(torch.tensor(blocks, device=device)).float().cpu().numpy()
            noop_block = np.tile(scaler.transform(np.zeros((1, 2), np.float32)), (1, 5))
            noop = model.action_encoder(torch.tensor(noop_block[:, None], device=device, dtype=torch.float32)).float().cpu().numpy()[0, 0]
            z = np.stack(trace["z"], 1)
            starts = torch.tensor(z[:, times], device=device)
            ae = torch.tensor(act_emb, device=device)
            # Training/deployment both use the current latent (history_len=1).
            flat_z, flat_a = starts.reshape(-1, 1, starts.shape[-1]), ae.reshape(-1, 1, ae.shape[-1])
            base = model.predict(flat_z, flat_a)[:, 0].float().cpu().numpy().reshape(starts.shape)
        correction = np.asarray([env.unwrapped.command_compensation_degrees for env in world.envs.envs])
        decision = trace["decision_commands"]
        r = np.deg2rad(correction)
        rotation = np.stack([np.stack([np.cos(r), -np.sin(r)], -1), np.stack([np.sin(r), np.cos(r)], -1)], -2)
        decision = np.einsum("bij,bkj->bki", rotation, decision)
        decision_matches = np.isclose(decision, action[:, 3:8], atol=1e-6, rtol=0).all((1, 2))
        data = dict(z=z, goal_z=trace["goal_z"], commands=action, alive=alive,
                    block_times=times, action_emb=act_emb, noop_emb=noop,
                    base_prediction=base, context=trace["context"], ready=trace["ready"],
                    block_valid=np.stack([alive[:, t:t+5].all(1) for t in times], 1),
                    decision_commands_match=decision_matches,
                    task_scores=np.stack(trace["scores"], 1),
                    correction_degrees=correction)
        output = Path(trace_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, **data)
        temporary.replace(output)

    swm.World._get_actions = actions
    swm.World._run_iter = run_iter


if __name__ == "__main__":
    os.environ.setdefault("MUJOCO_GL", "egl")
    install_hooks(os.environ.get("DOPPLER_TRACE"), os.environ.get("DOPPLER_EFFECT_ADAPTER"))
    sys.path.insert(0,str(ROOT/'experiment_repairs_v2'))
    from rng_isolation import install_rng_isolation
    install_rng_isolation()
    import eval_object
    import hydra
    # Imported entrypoints otherwise resolve this relative config as a package.
    hydra.main(version_base=None, config_path=str(ROOT / "repos/le-wm/config/eval"),
               config_name="pusht")(eval_object.run.__wrapped__)()
