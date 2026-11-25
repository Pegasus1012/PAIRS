"""Official StackCube with episode-hidden control dynamics and a nuisance object.

This is deliberately a thin subclass of ManiSkill's ``StackCubeEnv``.  The
robot, two task cubes, task reset, reward and success predicate are inherited
unchanged.  The benchmark adds only:

* an episode-constant Cartesian translation gain, absent from observations;
* an observable, movable blue cube excluded from reward and success; and
* exact snapshot/restore hooks for matched counterfactual branches.

The gain is an actuator/calibration mechanism, not a scripted task phase.  A
policy can infer it only from action-response history.  Audit labels are put in
``info`` and must never be supplied to an agent.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import sapien
import torch

from mani_skill.envs.tasks.tabletop.stack_cube import StackCubeEnv
from mani_skill.utils import common
from mani_skill.utils.building import actors
from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.pose import Pose

from task_causal_bench.interfaces import CounterfactualSnapshot, clone_tree
from task_causal_bench.protocol import BenchmarkSpec


STACK_CUBE_TASK_CAUSAL_SPEC = BenchmarkSpec(
    benchmark_id="StackCubeTaskCausal-v1",
    upstream_task_id="StackCube-v1",
    platform="ManiSkill3",
    mechanism_name="cartesian_translation_gain",
    # Calibration defaults only.  Formal values must be frozen in a release.
    mechanism_values=(0.65, 1.35),
    nuisance_name="movable_blue_cube",
    max_episode_steps=100,
)


@register_env(STACK_CUBE_TASK_CAUSAL_SPEC.benchmark_id, max_episode_steps=100)
class StackCubeTaskCausalEnv(StackCubeEnv):
    """Non-scripted hidden-dynamics variant of the official StackCube task."""

    def __init__(
        self,
        *args,
        suite_mode: str = "hidden_nuisance",
        mechanism_values: tuple[float, float] = (0.65, 1.35),
        expose_audit_info: bool = False,
        control_mode: str = "pd_ee_delta_pose",
        **kwargs,
    ):
        if suite_mode not in {"clean", "hidden_nuisance"}:
            raise ValueError("suite_mode must be 'clean' or 'hidden_nuisance'")
        if len(mechanism_values) != 2 or any(float(v) <= 0 for v in mechanism_values):
            raise ValueError("mechanism_values must contain two positive gains")
        if float(mechanism_values[0]) == float(mechanism_values[1]):
            raise ValueError("hidden mechanism gains must be distinct")
        if control_mode != "pd_ee_delta_pose":
            raise ValueError(
                "StackCubeTaskCausal-v1 freezes control_mode=pd_ee_delta_pose"
            )
        self.suite_mode = suite_mode
        self.mechanism_values = tuple(float(v) for v in mechanism_values)
        self.expose_audit_info = bool(expose_audit_info)
        super().__init__(*args, control_mode=control_mode, **kwargs)

    def _load_scene(self, options: dict):
        super()._load_scene(options)
        if self.suite_mode == "hidden_nuisance":
            self.nuisance_cube = actors.build_cube(
                self.scene,
                half_size=0.02,
                color=[0.1, 0.3, 1.0, 1.0],
                name="benchmark_nuisance_cube",
                initial_pose=sapien.Pose(p=[0.0, 0.25, 0.1]),
            )

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        super()._initialize_episode(env_idx, options)
        env_indices = common.to_numpy(env_idx).astype(np.int64).tolist()
        b = len(env_indices)

        if not hasattr(self, "_hidden_control_gain"):
            self._hidden_control_gain = torch.ones(
                (self.num_envs, 1), dtype=torch.float32, device=self.device
            )
            self._mechanism_regime = torch.zeros(
                self.num_envs, dtype=torch.long, device=self.device
            )
            self._nuisance_initial_xy = torch.full(
                (self.num_envs, 2), torch.nan, dtype=torch.float32, device=self.device
            )

        if self.suite_mode == "clean":
            regimes = np.zeros(b, dtype=np.int64)
            gains = np.ones(b, dtype=np.float32)
        else:
            # Use only the episode RNG so reset(seed=x) fixes both task state and
            # hidden mechanism.  No mechanism identifier enters observations.
            regimes = np.asarray(
                [self._batched_episode_rng.rngs[i].randint(0, 2) for i in env_indices],
                dtype=np.int64,
            )
            gains = np.asarray(
                [self.mechanism_values[int(regime)] for regime in regimes],
                dtype=np.float32,
            )
        env_idx_device = torch.as_tensor(env_indices, device=self.device, dtype=torch.long)
        self._mechanism_regime[env_idx_device] = torch.as_tensor(
            regimes, device=self.device, dtype=torch.long
        )
        self._hidden_control_gain[env_idx_device, 0] = torch.as_tensor(
            gains, device=self.device
        )

        with torch.device(self.device):
            if self.suite_mode == "hidden_nuisance":
                corners = torch.tensor(
                    [[-0.22, -0.22], [-0.22, 0.22], [0.22, -0.22], [0.22, 0.22]],
                    dtype=torch.float32,
                    device=self.device,
                )
                task_xy = torch.stack(
                    [self.cubeA.pose.p[env_idx_device, :2], self.cubeB.pose.p[env_idx_device, :2]],
                    dim=1,
                )
                distances = torch.linalg.norm(
                    corners[None, :, None, :] - task_xy[:, None, :, :], dim=-1
                )
                corner_idx = distances.amin(dim=-1).argmax(dim=-1)
                xyz = torch.zeros((b, 3), device=self.device)
                xyz[:, :2] = corners[corner_idx]
                xyz[:, 2] = 0.02
                self.nuisance_cube.set_pose(Pose.create_from_pq(p=xyz))
                self._nuisance_initial_xy[env_idx_device] = xyz[:, :2]

    def _scale_agent_action(self, action: Any):
        """Apply the hidden gain only to normalized XYZ delta commands."""
        if action is None:
            return None
        if isinstance(action, dict):
            if "action" not in action:
                raise TypeError("StackCubeTaskCausalEnv supports single-agent actions only")
            scaled = dict(action)
            scaled["action"] = self._scale_agent_action(action["action"])
            return scaled
        tensor = common.to_tensor(action, device=self.device).clone()
        unbatched = tensor.ndim == 1
        batched = tensor.unsqueeze(0) if unbatched else tensor
        if batched.shape[-1] < 3:
            raise ValueError("Cartesian controller action must have at least three dimensions")
        if batched.shape[0] not in {1, self.num_envs}:
            raise ValueError(
                f"action batch {batched.shape[0]} does not match num_envs={self.num_envs}"
            )
        gains = self._hidden_control_gain
        if batched.shape[0] == 1:
            gains = gains[:1]
        batched[..., :3] = torch.clamp(batched[..., :3] * gains, -1.0, 1.0)
        return batched.squeeze(0) if unbatched else batched

    def oracle_compensate_action(self, action: Any):
        """Privileged calibration upper bound; never exposed to learned agents.

        Dividing normalized XYZ commands by the episode gain before the normal
        action path makes the effective Cartesian command approximately equal
        to the clean gain-one command (subject to action clipping).
        """
        tensor = common.to_tensor(action, device=self.device).clone()
        unbatched = tensor.ndim == 1
        batched = tensor.unsqueeze(0) if unbatched else tensor
        gains = self._hidden_control_gain[: batched.shape[0]]
        batched[..., :3] = torch.clamp(batched[..., :3] / gains, -1.0, 1.0)
        return batched.squeeze(0) if unbatched else batched

    def _step_action(self, action):
        return super()._step_action(self._scale_agent_action(action))

    def evaluate(self):
        # This call is the complete official success definition.  Neither the
        # mechanism nor the nuisance object can alter the success predicate.
        info = super().evaluate()
        if self.expose_audit_info and hasattr(self, "_hidden_control_gain"):
            info["benchmark/audit_hidden_control_gain"] = self._hidden_control_gain[:, 0].clone()
            info["benchmark/audit_mechanism_regime"] = self._mechanism_regime.clone()
            if self.suite_mode == "hidden_nuisance":
                info["benchmark/audit_nuisance_xy"] = self.nuisance_cube.pose.p[:, :2].clone()
                info["benchmark/audit_nuisance_displacement"] = torch.linalg.norm(
                    self.nuisance_cube.pose.p[:, :2] - self._nuisance_initial_xy, dim=-1
                )
        return info

    def _get_obs_extra(self, info):
        # Intentionally ignore all benchmark/audit_* info fields.
        obs = super()._get_obs_extra(info)
        if self.suite_mode == "hidden_nuisance" and "state" in self.obs_mode:
            obs.update(
                nuisance_pose=self.nuisance_cube.pose.raw_pose,
                tcp_to_nuisance_pos=self.nuisance_cube.pose.p - self.agent.tcp.pose.p,
            )
        return obs

    def capture_counterfactual_state(self) -> CounterfactualSnapshot:
        return CounterfactualSnapshot(
            simulator=clone_tree(self.get_state_dict()),
            benchmark={
                "elapsed_steps": self._elapsed_steps.detach().clone(),
                "hidden_control_gain": self._hidden_control_gain.detach().clone(),
                "mechanism_regime": self._mechanism_regime.detach().clone(),
                "nuisance_initial_xy": self._nuisance_initial_xy.detach().clone(),
            },
            exogenous_rng=[rng.get_state() for rng in self._batched_episode_rng.rngs],
        )

    def restore_counterfactual_state(self, snapshot: CounterfactualSnapshot):
        self.set_state_dict(clone_tree(snapshot.simulator))
        self._elapsed_steps.copy_(snapshot.benchmark["elapsed_steps"])
        self._hidden_control_gain.copy_(snapshot.benchmark["hidden_control_gain"])
        self._mechanism_regime.copy_(snapshot.benchmark["mechanism_regime"])
        self._nuisance_initial_xy.copy_(snapshot.benchmark["nuisance_initial_xy"])
        for rng, rng_state in zip(self._batched_episode_rng.rngs, snapshot.exogenous_rng):
            rng.set_state(rng_state)

    def get_agent_observation(self):
        return self.get_obs(self.get_info())

    def get_task_only_observation(self):
        """Audit helper: official task observation without nuisance or labels."""
        info = super().evaluate()
        return common.flatten_state_dict(
            {
                "agent": self._get_obs_agent(),
                "extra": StackCubeEnv._get_obs_extra(self, info),
            },
            use_torch=True,
            device=self.device,
        )
