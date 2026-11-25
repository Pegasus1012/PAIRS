"""Official PushCube with an episode-hidden actuator delay and nuisance cube."""

from __future__ import annotations

from typing import Any

import numpy as np
import sapien
import torch

from mani_skill.envs.tasks.tabletop.push_cube import PushCubeEnv
from mani_skill.utils import common
from mani_skill.utils.building import actors
from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.pose import Pose

from task_causal_bench.interfaces import CounterfactualSnapshot, clone_tree
from task_causal_bench.protocol import BenchmarkSpec


PUSH_CUBE_TASK_CAUSAL_SPEC = BenchmarkSpec(
    benchmark_id="PushCubeTaskCausal-v1",
    upstream_task_id="PushCube-v1",
    platform="ManiSkill3",
    # Command ages 1 and 3 correspond to high-level delays 0 and 2.
    mechanism_name="action_command_age",
    mechanism_values=(1.0, 3.0),
    nuisance_name="movable_yellow_cube",
    max_episode_steps=50,
)


@register_env(PUSH_CUBE_TASK_CAUSAL_SPEC.benchmark_id, max_episode_steps=50)
class PushCubeTaskCausalEnv(PushCubeEnv):
    """Non-scripted hidden-delay variant of official PushCube-v1."""

    def __init__(
        self,
        *args,
        suite_mode: str = "hidden_nuisance",
        delay_values: tuple[int, int] = (0, 2),
        mechanism_mode: str = "sample",
        expose_audit_info: bool = False,
        control_mode: str = "pd_ee_delta_pose",
        **kwargs,
    ):
        if suite_mode not in {"clean", "hidden_nuisance"}:
            raise ValueError("suite_mode must be clean or hidden_nuisance")
        if mechanism_mode not in {"sample", "nominal"}:
            raise ValueError("mechanism_mode must be sample or nominal")
        delays = tuple(int(value) for value in delay_values)
        if len(delays) != 2 or min(delays) < 0 or delays[0] == delays[1]:
            raise ValueError("delay_values must contain two distinct nonnegative integers")
        if max(delays) > 4:
            raise ValueError("maximum supported delay is four high-level actions")
        if control_mode != "pd_ee_delta_pose":
            raise ValueError("PushCubeTaskCausal-v1 requires pd_ee_delta_pose")
        self.suite_mode = suite_mode
        self.mechanism_mode = mechanism_mode
        self.delay_values = delays
        self.max_action_delay = max(delays)
        self.expose_audit_info = bool(expose_audit_info)
        self._oracle_bypass_once = False
        super().__init__(*args, control_mode=control_mode, **kwargs)

    def _single_action_dim(self) -> int:
        # Environment-level action spaces are published only after BaseEnv's
        # constructor performs its first reset.
        space = getattr(self, "single_action_space", None)
        if space is None:
            space = self.agent.single_action_space
        return int(space.shape[-1])

    def _load_scene(self, options: dict):
        super()._load_scene(options)
        if self.suite_mode == "hidden_nuisance":
            self.nuisance_cube = actors.build_cube(
                self.scene,
                half_size=0.02,
                color=[1.0, 0.75, 0.1, 1.0],
                name="benchmark_nuisance_cube",
                initial_pose=sapien.Pose(p=[0.0, 0.25, 0.1]),
            )

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        super()._initialize_episode(env_idx, options)
        indices = common.to_numpy(env_idx).astype(np.int64).tolist()
        batch = len(indices)
        # BaseEnv creates env.single_action_space only after its initial reset,
        # while this hook runs during that reset. The agent and its controller
        # are already constructed at this point, so its single action space is
        # the authoritative source during both initial and later resets.
        action_dim = self._single_action_dim()
        if not hasattr(self, "_hidden_action_delay"):
            self._hidden_action_delay = torch.zeros(
                self.num_envs, dtype=torch.long, device=self.device
            )
            self._mechanism_regime = torch.zeros(
                self.num_envs, dtype=torch.long, device=self.device
            )
            self._delayed_action_queue = torch.zeros(
                self.num_envs, self.max_action_delay, action_dim,
                dtype=torch.float32, device=self.device,
            )
            self._nuisance_initial_xy = torch.full(
                (self.num_envs, 2), torch.nan, dtype=torch.float32, device=self.device
            )
        device_indices = torch.as_tensor(indices, dtype=torch.long, device=self.device)
        if self.suite_mode == "clean" or self.mechanism_mode == "nominal":
            regimes = np.zeros(batch, dtype=np.int64)
            delays = np.zeros(batch, dtype=np.int64)
        else:
            regimes = np.asarray(
                [self._batched_episode_rng.rngs[i].randint(0, 2) for i in indices],
                dtype=np.int64,
            )
            delays = np.asarray([self.delay_values[r] for r in regimes], dtype=np.int64)
        self._mechanism_regime[device_indices] = torch.as_tensor(
            regimes, dtype=torch.long, device=self.device
        )
        self._hidden_action_delay[device_indices] = torch.as_tensor(
            delays, dtype=torch.long, device=self.device
        )
        self._delayed_action_queue[device_indices] = 0
        self._oracle_bypass_once = False

        if self.suite_mode == "hidden_nuisance":
            with torch.device(self.device):
                corners = torch.tensor(
                    [[-0.22, -0.22], [-0.22, 0.22], [0.22, -0.22], [0.22, 0.22]],
                    dtype=torch.float32,
                )
                relevant_xy = torch.stack(
                    [self.obj.pose.p[device_indices, :2], self.goal_region.pose.p[device_indices, :2]],
                    dim=1,
                )
                distances = torch.linalg.norm(
                    corners[None, :, None, :] - relevant_xy[:, None, :, :], dim=-1
                )
                corner_index = distances.amin(dim=-1).argmax(dim=-1)
                xyz = torch.zeros((batch, 3), dtype=torch.float32)
                xyz[:, :2] = corners[corner_index]
                xyz[:, 2] = 0.02
                self.nuisance_cube.set_pose(Pose.create_from_pq(p=xyz))
                self._nuisance_initial_xy[device_indices] = xyz[:, :2]

    def _delay_agent_action(self, action: Any):
        tensor = common.to_tensor(action, device=self.device).clone()
        unbatched = tensor.ndim == 1
        batched = tensor.unsqueeze(0) if unbatched else tensor
        action_dim = self._single_action_dim()
        if batched.shape != (self.num_envs, action_dim):
            if not (self.num_envs == 1 and batched.shape[0] == 1):
                raise ValueError("action batch does not match vector environment")
        if self._oracle_bypass_once:
            self._oracle_bypass_once = False
            effective = batched
        else:
            effective = batched.clone()
            delayed = self._hidden_action_delay > 0
            if delayed.any():
                row = torch.arange(self.num_envs, device=self.device)
                queue_index = self.max_action_delay - self._hidden_action_delay
                effective[delayed] = self._delayed_action_queue[
                    row[delayed], queue_index[delayed]
                ]
        if self.max_action_delay:
            self._delayed_action_queue[:, :-1] = self._delayed_action_queue[:, 1:].clone()
            self._delayed_action_queue[:, -1] = batched
        return effective.squeeze(0) if unbatched else effective

    def _step_action(self, action):
        return super()._step_action(self._delay_agent_action(action))

    def oracle_compensate_action(self, action: Any):
        """Privileged upper bound that bypasses the hidden delay for one step."""
        self._oracle_bypass_once = True
        return action

    def evaluate(self):
        info = super().evaluate()
        if self.expose_audit_info and hasattr(self, "_hidden_action_delay"):
            info["benchmark/audit_hidden_action_delay"] = self._hidden_action_delay.clone()
            info["benchmark/audit_mechanism_regime"] = self._mechanism_regime.clone()
            if self.suite_mode == "hidden_nuisance":
                info["benchmark/audit_nuisance_xy"] = self.nuisance_cube.pose.p[:, :2].clone()
                info["benchmark/audit_nuisance_displacement"] = torch.linalg.norm(
                    self.nuisance_cube.pose.p[:, :2] - self._nuisance_initial_xy, dim=-1
                )
        return info

    def _get_obs_extra(self, info):
        obs = super()._get_obs_extra(info)
        if self.suite_mode == "hidden_nuisance" and self.obs_mode_struct.use_state:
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
                "hidden_action_delay": self._hidden_action_delay.detach().clone(),
                "mechanism_regime": self._mechanism_regime.detach().clone(),
                "delayed_action_queue": self._delayed_action_queue.detach().clone(),
                "nuisance_initial_xy": self._nuisance_initial_xy.detach().clone(),
                "oracle_bypass_once": bool(self._oracle_bypass_once),
            },
            exogenous_rng=[rng.get_state() for rng in self._batched_episode_rng.rngs],
        )

    def restore_counterfactual_state(self, snapshot: CounterfactualSnapshot):
        self.set_state_dict(clone_tree(snapshot.simulator))
        self._elapsed_steps.copy_(snapshot.benchmark["elapsed_steps"])
        self._hidden_action_delay.copy_(snapshot.benchmark["hidden_action_delay"])
        self._mechanism_regime.copy_(snapshot.benchmark["mechanism_regime"])
        self._delayed_action_queue.copy_(snapshot.benchmark["delayed_action_queue"])
        self._nuisance_initial_xy.copy_(snapshot.benchmark["nuisance_initial_xy"])
        self._oracle_bypass_once = bool(snapshot.benchmark["oracle_bypass_once"])
        for rng, state in zip(self._batched_episode_rng.rngs, snapshot.exogenous_rng):
            rng.set_state(state)

    def get_agent_observation(self):
        return self.get_obs(self.get_info())

    def get_task_only_observation(self):
        info = super().evaluate()
        return common.flatten_state_dict(
            {"agent": self._get_obs_agent(), "extra": PushCubeEnv._get_obs_extra(self, info)},
            use_torch=True,
            device=self.device,
        )

    def task_progress(self):
        """Official normalized dense progress, never used as task reward.

        The benchmark continues to emit the official sparse reward.  This
        potential is exposed only for candidate--control effect supervision.
        It contains no hidden-delay label.
        """
        info = super().evaluate()
        action_dim = self._single_action_dim()
        zero_action = torch.zeros(
            (self.num_envs, action_dim), dtype=torch.float32, device=self.device
        )
        return self.compute_normalized_dense_reward(
            obs=self.get_obs(info), action=zero_action, info=info
        ).detach().clone()
