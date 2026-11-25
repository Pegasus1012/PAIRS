"""Official Meta-World Drawer Open with hidden native slide friction."""

from __future__ import annotations

import mujoco

from metaworld.envs.mujoco.sawyer_xyz.v2.sawyer_drawer_open_v2 import (
    SawyerDrawerOpenEnvV2,
)

from task_causal_bench.protocol import BenchmarkSpec
from task_causal_bench.response import apply_response, coupling_to_angle_degrees, oracle_compensate
from .base import MetaWorldHiddenMechanismEnv


DRAWER_OPEN_HIDDEN_FRICTION_SPEC = BenchmarkSpec(
    benchmark_id="DrawerOpenHiddenResponse-v2",
    upstream_task_id="drawer-open-v2",
    platform="Meta-World-V2/MuJoCo",
    mechanism_name="cartesian_controller_frame_coupling",
    mechanism_values=(0.25, 1.75),
    nuisance_name=None,
    max_episode_steps=120,
)


class DrawerOpenHiddenFrictionEnv(MetaWorldHiddenMechanismEnv):
    """Change only the official drawer joint's MuJoCo friction loss."""

    def __init__(
        self,
        *,
        response_values: tuple[float, float] = (0.25, 1.75),
        drawer_friction: float = 0.5,
        expose_audit_info: bool = False,
        horizon: int = 120,
    ):
        super().__init__(
            SawyerDrawerOpenEnvV2(),
            mechanism_values=response_values,
            expose_audit_info=expose_audit_info,
            horizon=horizon,
        )
        self.drawer_friction = float(drawer_friction)

    def _drawer_dof(self) -> int:
        joint = mujoco.mj_name2id(
            self._env.model, mujoco.mjtObj.mjOBJ_JOINT, "goal_slidey"
        )
        return int(self._env.model.jnt_dofadr[joint])

    def _apply_hidden_mechanism(self) -> None:
        self._env.model.dof_frictionloss[self._drawer_dof()] = self.drawer_friction
        mujoco.mj_forward(self._env.model, self._env.data)

    def _audit_fields(self):
        dof = self._drawer_dof()
        return {
            "benchmark/audit_hidden_response": float(self._hidden_mechanism),
            "benchmark/audit_response_yaw_degrees": coupling_to_angle_degrees(self._hidden_mechanism),
            "benchmark/audit_drawer_qpos": float(self._env.data.qpos[dof]),
        }

    def step(self, action):
        return super().step(apply_response(action, self._hidden_mechanism))

    def oracle_compensate_action(self, action):
        return oracle_compensate(action, self._hidden_mechanism)
