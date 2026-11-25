"""Official NutAssemblySquare with an episode-hidden controller-frame response."""

from __future__ import annotations

from copy import deepcopy
import os
import random
from typing import Any

os.environ.setdefault("MUJOCO_GL", "glx")

import gymnasium as gym
import numpy as np
import robosuite as suite
from robosuite import load_controller_config

from task_causal_bench.interfaces import CounterfactualSnapshot, clone_tree
from task_causal_bench.protocol import BenchmarkSpec
from task_causal_bench.response import apply_response, coupling_to_angle_degrees, oracle_compensate


NUT_ASSEMBLY_HIDDEN_CONTACT_SPEC = BenchmarkSpec(
    benchmark_id="NutAssemblyHiddenResponse-v2",
    upstream_task_id="NutAssemblySquare",
    platform="robosuite-1.4.1/MuJoCo",
    mechanism_name="cartesian_controller_frame_coupling",
    mechanism_values=(0.50, 1.50),
    nuisance_name=None,
    max_episode_steps=200,
)


def _copy_attributes(obj: Any, names: tuple[str, ...]) -> dict[str, Any]:
    return {name: clone_tree(getattr(obj, name)) for name in names if hasattr(obj, name)}


def _restore_attributes(obj: Any, values: dict[str, Any]) -> None:
    for name, value in values.items():
        setattr(obj, name, clone_tree(value))


def _copy_plain_state(obj: Any) -> dict[str, Any]:
    supported = (np.ndarray, np.generic, int, float, bool, str, type(None))
    return {
        name: clone_tree(value)
        for name, value in vars(obj).items()
        if isinstance(value, supported)
    }


class NutAssemblyHiddenContactEnv(gym.Env):
    """State-only wrapper that preserves official reward and success.

    The episode-hidden variable rotates commanded Cartesian x/y motion before
    it reaches the unmodified robosuite controller. Observations do not reveal
    the regime; official NutAssemblySquare physics, reward, and success remain
    unchanged. ``contact_friction`` is fixed in both regimes.
    """

    metadata = {"render_modes": []}
    num_envs = 1

    def __init__(
        self,
        *,
        response_values: tuple[float, float] = (0.50, 1.50),
        contact_friction: float = 1.0,
        expose_audit_info: bool = False,
        horizon: int = 200,
    ):
        values = tuple(float(value) for value in response_values)
        if len(values) != 2 or min(values) <= 0 or values[0] == values[1]:
            raise ValueError("response_values must contain two distinct positive values")
        self.mechanism_values = values
        self.response_values = values
        self.contact_friction = float(contact_friction)
        self.expose_audit_info = bool(expose_audit_info)
        self.from_pixels = False
        self.max_episode_steps = int(horizon)
        self._mechanism_rng = np.random.RandomState(0)
        self._mechanism_regime = 0
        self._hidden_response = values[0]

        controller = load_controller_config(default_controller="OSC_POSE")
        self._env = suite.make(
            env_name="NutAssemblySquare",
            robots="Panda",
            controller_configs=controller,
            use_camera_obs=False,
            use_object_obs=True,
            reward_shaping=False,
            reward_scale=1.0,
            has_renderer=False,
            has_offscreen_renderer=False,
            control_freq=20,
            horizon=int(horizon),
            ignore_done=False,
            hard_reset=False,
        )
        low, high = self._env.action_spec
        self.action_space = gym.spaces.Box(
            low=low.astype(np.float32), high=high.astype(np.float32), dtype=np.float32
        )
        observation = self._agent_observation()
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=observation.shape, dtype=np.float32
        )

    @property
    def unwrapped(self):
        return self

    @property
    def official_env(self):
        return self._env

    def _nut_geom_ids(self) -> np.ndarray:
        return np.asarray(self._env.obj_geom_id["SquareNut"], dtype=np.int64)

    def _apply_hidden_mechanism(self) -> None:
        geom_ids = self._nut_geom_ids()
        self._env.sim.model.geom_friction[geom_ids, 0] = self.contact_friction
        self._env.sim.forward()

    def _agent_observation(self) -> np.ndarray:
        observation = self._env._get_observations(force_update=True)
        return np.concatenate(
            (observation["robot0_proprio-state"], observation["object-state"])
        ).astype(np.float32)

    def get_agent_observation(self) -> np.ndarray:
        return self._agent_observation().copy()

    def get_observation(self) -> np.ndarray:
        return self.get_agent_observation()

    @property
    def n_stages(self) -> int:
        return 1

    @property
    def reward_mode(self) -> str:
        return "semi_sparse"

    def reset(self, *, seed: int | None = None, options=None):
        del options
        if seed is not None:
            seed = int(seed)
            self._mechanism_rng = np.random.RandomState(seed ^ 0x4E555443)
        numpy_rng = np.random.get_state()
        python_rng = random.getstate()
        try:
            if seed is not None:
                np.random.seed(seed)
                random.seed(seed)
            self._env.reset()
        finally:
            np.random.set_state(numpy_rng)
            random.setstate(python_rng)
        self._mechanism_regime = int(self._mechanism_rng.randint(0, 2))
        self._hidden_response = self.response_values[self._mechanism_regime]
        self._apply_hidden_mechanism()
        return self.get_agent_observation(), self._info()

    def _square_nut_displacement(self) -> float:
        body_id = self._env.obj_body_id["SquareNut"]
        return float(np.linalg.norm(self._env.sim.data.body_xpos[body_id, :2]))

    def _info(self) -> dict[str, Any]:
        info = {"success": bool(self._env._check_success())}
        if self.expose_audit_info:
            body_id = self._env.obj_body_id["SquareNut"]
            info.update(
                {
                    "benchmark/audit_mechanism_regime": self._mechanism_regime,
                    "benchmark/audit_hidden_response": self._hidden_response,
                    "benchmark/audit_response_yaw_degrees": coupling_to_angle_degrees(self._hidden_response),
                    "benchmark/audit_square_nut_position": self._env.sim.data.body_xpos[
                        body_id
                    ].copy(),
                }
            )
        return info

    def step(self, action):
        effective_action = apply_response(action, self._hidden_response)
        _, reward, done, _ = self._env.step(effective_action)
        return self.get_agent_observation(), float(reward), False, bool(done), self._info()

    def oracle_compensate_action(self, action):
        return oracle_compensate(action, self._hidden_response)

    def task_progress(self) -> float:
        """Official shaped-task potential while preserving sparse evaluation."""
        if self._env._check_success():
            return 1.0
        # robosuite's own staged rewards are bounded by 0.7.  Normalization
        # makes the effect scale comparable across tasks and uses no mechanism
        # label.
        return float(np.clip(max(self._env.staged_rewards()) / 0.7, 0.0, 1.0))

    def capture_counterfactual_state(self) -> CounterfactualSnapshot:
        self._env.sim.forward()
        self._env._obs_cache = {}
        data = self._env.sim.data
        controller = self._env.robots[0].controller
        interpolators = {}
        for name in ("interpolator_pos", "interpolator_ori"):
            value = getattr(controller, name, None)
            if value is not None:
                interpolators[name] = _copy_attributes(value, ("start", "goal", "step"))
        simulator = {
            "time": float(data.time),
            "qpos": data.qpos.copy(),
            "qvel": data.qvel.copy(),
            "act": data.act.copy(),
            "ctrl": data.ctrl.copy(),
            "qacc_warmstart": data.qacc_warmstart.copy(),
            "mocap_pos": data.mocap_pos.copy(),
            "mocap_quat": data.mocap_quat.copy(),
            "model_body_pos": self._env.sim.model.body_pos.copy(),
            "model_body_quat": self._env.sim.model.body_quat.copy(),
            "model_geom_friction": self._env.sim.model.geom_friction.copy(),
        }
        benchmark = {
            "timestep": int(self._env.timestep),
            "cur_time": float(self._env.cur_time),
            "done": bool(self._env.done),
            "mechanism_regime": int(self._mechanism_regime),
            "hidden_response": float(self._hidden_response),
            "objects_on_pegs": self._env.objects_on_pegs.copy(),
            "obj_to_use": self._env.obj_to_use,
            "nut_id": int(self._env.nut_id),
            "controller": _copy_plain_state(controller),
            "robot": _copy_attributes(
                self._env.robots[0], ("torques", "init_qpos", "eef_rot_offset")
            ),
            "gripper": _copy_attributes(
                self._env.robots[0].gripper, ("current_action",)
            ),
            "interpolators": interpolators,
        }
        exogenous_rng = {
            "mechanism": deepcopy(self._mechanism_rng.get_state()),
            "numpy_global": deepcopy(np.random.get_state()),
            "python_global": deepcopy(random.getstate()),
        }
        return CounterfactualSnapshot(simulator, benchmark, exogenous_rng)

    def restore_counterfactual_state(self, snapshot: CounterfactualSnapshot):
        data = self._env.sim.data
        model = self._env.sim.model
        for name in ("body_pos", "body_quat", "geom_friction"):
            getattr(model, name)[...] = np.asarray(snapshot.simulator[f"model_{name}"])
        for name in (
            "qpos", "qvel", "act", "ctrl", "qacc_warmstart", "mocap_pos", "mocap_quat"
        ):
            getattr(data, name)[...] = np.asarray(snapshot.simulator[name])
        data.time = float(snapshot.simulator["time"])
        self._env.timestep = int(snapshot.benchmark["timestep"])
        self._env.cur_time = float(snapshot.benchmark["cur_time"])
        self._env.done = bool(snapshot.benchmark["done"])
        self._mechanism_regime = int(snapshot.benchmark["mechanism_regime"])
        self._hidden_response = float(snapshot.benchmark["hidden_response"])
        self._env.objects_on_pegs[...] = snapshot.benchmark["objects_on_pegs"]
        self._env.obj_to_use = snapshot.benchmark["obj_to_use"]
        self._env.nut_id = int(snapshot.benchmark["nut_id"])
        self._apply_hidden_mechanism()
        controller = self._env.robots[0].controller
        _restore_attributes(controller, snapshot.benchmark["controller"])
        _restore_attributes(self._env.robots[0], snapshot.benchmark["robot"])
        _restore_attributes(self._env.robots[0].gripper, snapshot.benchmark["gripper"])
        for name, values in snapshot.benchmark["interpolators"].items():
            _restore_attributes(getattr(controller, name), values)
        self._mechanism_rng.set_state(deepcopy(snapshot.exogenous_rng["mechanism"]))
        np.random.set_state(deepcopy(snapshot.exogenous_rng["numpy_global"]))
        random.setstate(deepcopy(snapshot.exogenous_rng["python_global"]))
        self._env.sim.forward()
        self._env._obs_cache = {}

    def close(self):
        self._env.close()
