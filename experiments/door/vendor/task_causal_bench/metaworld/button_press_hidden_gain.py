"""Official Meta-World Button Press with episode-hidden control gain."""

from __future__ import annotations

from metaworld.envs.mujoco.sawyer_xyz.v2.sawyer_button_press_v2 import (
    SawyerButtonPressEnvV2,
)

from task_causal_bench.protocol import BenchmarkSpec
from task_causal_bench.response import apply_response, coupling_to_angle_degrees, oracle_compensate
from .base import MetaWorldHiddenMechanismEnv


BUTTON_PRESS_HIDDEN_GAIN_SPEC = BenchmarkSpec(
    benchmark_id="ButtonPressHiddenResponse-v2",
    upstream_task_id="button-press-v2",
    platform="Meta-World-V2/MuJoCo",
    mechanism_name="cartesian_controller_frame_coupling",
    mechanism_values=(0.90, 1.10),
    nuisance_name=None,
    max_episode_steps=120,
)


class ButtonPressHiddenGainEnv(MetaWorldHiddenMechanismEnv):
    """Vary the official TCP delta controller gain, not reward or success."""

    def __init__(
        self,
        *,
        response_values: tuple[float, float] = (0.90, 1.10),
        expose_audit_info: bool = False,
        horizon: int = 120,
    ):
        super().__init__(
            SawyerButtonPressEnvV2(),
            mechanism_values=response_values,
            expose_audit_info=expose_audit_info,
            horizon=horizon,
        )
        self._nominal_action_scale = float(self._env.action_scale)

    def _apply_hidden_mechanism(self) -> None:
        self._env.action_scale = self._nominal_action_scale

    def _audit_fields(self):
        return {
            "benchmark/audit_hidden_response": float(self._hidden_mechanism),
            "benchmark/audit_response_yaw_degrees": coupling_to_angle_degrees(self._hidden_mechanism),
            "benchmark/audit_button_y": float(self._env._get_pos_objects()[1]),
        }

    def step(self, action):
        return super().step(apply_response(action, self._hidden_mechanism))

    def oracle_compensate_action(self, action):
        return oracle_compensate(action, self._hidden_mechanism)
