"""Official robosuite Door with an episode-hidden bounded Cartesian xy rotation."""

from __future__ import annotations

from copy import deepcopy
import os
from typing import Any

# robosuite 1.4.1 otherwise forces EGL at import time. State-only experiments
# create no renderer, so loading the GLX class without constructing a context is
# the portable headless path on CPU and GPU workers.
os.environ.setdefault("MUJOCO_GL", "glx")

import gymnasium as gym
import numpy as np
import robosuite as suite
from robosuite import load_controller_config

from task_causal_bench.interfaces import CounterfactualSnapshot, clone_tree
from task_causal_bench.protocol import BenchmarkSpec
from task_causal_bench.response import apply_response, coupling_to_angle_degrees, oracle_compensate


DOOR_HIDDEN_HINGE_SPEC = BenchmarkSpec(
    benchmark_id="DoorHiddenResponse-v2",
    upstream_task_id="Door",
    platform="robosuite-1.4.1/MuJoCo",
    mechanism_name="cartesian_controller_frame_coupling",
    mechanism_values=(0.40, 1.60),
    nuisance_name=None,
    max_episode_steps=80,
)


def _copy_attributes(obj: Any, names: tuple[str, ...]) -> dict[str, Any]:
    return {name: clone_tree(getattr(obj, name)) for name in names if hasattr(obj, name)}


def _restore_attributes(obj: Any, values: dict[str, Any]) -> None:
    for name, value in values.items():
        setattr(obj, name, clone_tree(value))


def _copy_plain_state(obj: Any) -> dict[str, Any]:
    """Copy controller state without serializing simulator object references."""
    supported = (np.ndarray, np.generic, int, float, bool, str, type(None))
    return {
        name: clone_tree(value)
        for name, value in vars(obj).items()
        if isinstance(value, supported)
    }


class DoorHiddenHingeEnv(gym.Env):
    """State-observation wrapper around the unchanged official Door task.

    The xy command response is rotated by the hidden calibration code.
    Hinge friction and damping are fixed parameters. Reward and success
    are delegated to robosuite's Door class.
    """

    metadata = {"render_modes": []}
    num_envs = 1

    def __init__(
        self,
        *,
        response_values: tuple[float, float] = (0.40, 1.60),
        hinge_friction: float = 0.5,
        hinge_damping: float = 0.10,
        expose_audit_info: bool = False,
        horizon: int = 80,
    ):
        values = tuple(float(x) for x in response_values)
        if len(values) != 2 or min(values) <= 0 or values[0] == values[1]:
            raise ValueError("response_values must contain two distinct positive values")
        if hinge_damping <= 0:
            raise ValueError("hinge_damping must be positive")
        self.mechanism_values = values
        self.response_values = values
        self.hinge_friction = float(hinge_friction)
        self.hinge_damping = float(hinge_damping)
        self.expose_audit_info = bool(expose_audit_info)
        self.from_pixels = False
        self.max_episode_steps = int(horizon)
        self._mechanism_rng = np.random.RandomState(0)
        self._mechanism_regime = 0
        self._hidden_response = values[0]

        controller = load_controller_config(default_controller="OSC_POSE")
        self._env = suite.make(
            env_name="Door",
            robots="Panda",
            controller_configs=controller,
            use_latch=False,
            use_camera_obs=False,
            use_object_obs=True,
            reward_shaping=False,
            reward_scale=1.0,
            has_renderer=False,
            has_offscreen_renderer=False,
            control_freq=10,
            horizon=int(horizon),
            ignore_done=False,
            hard_reset=False,
        )
        low, high = self._env.action_spec
        self.action_space = gym.spaces.Box(low=low.astype(np.float32), high=high.astype(np.float32), dtype=np.float32)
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

    def _hinge_dof(self) -> int:
        joint_id = self._env.sim.model.joint_name2id(self._env.door.hinge_joint)
        return int(self._env.sim.model.jnt_dofadr[joint_id])

    def _apply_hidden_mechanism(self) -> None:
        dof = self._hinge_dof()
        self._env.sim.model.dof_frictionloss[dof] = self.hinge_friction
        self._env.sim.model.dof_damping[dof] = self.hinge_damping
        self._env.sim.forward()

    def _agent_observation(self) -> np.ndarray:
        obs = self._env._get_observations(force_update=True)
        return np.concatenate((obs["robot0_proprio-state"], obs["object-state"])).astype(np.float32)

    def get_agent_observation(self) -> np.ndarray:
        return self._agent_observation().copy()

    # Minimal aliases used by platform adapters. They preserve the benchmark
    # observation and upstream sparse reward rather than introducing a second
    # task definition inside the learning code.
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
            self._mechanism_rng = np.random.RandomState(seed ^ 0x5EEDBEEF)
        global_rng = np.random.get_state()
        try:
            if seed is not None:
                np.random.seed(seed)
            self._env.reset()
        finally:
            np.random.set_state(global_rng)
        self._mechanism_regime = int(self._mechanism_rng.randint(0, 2))
        self._hidden_response = self.response_values[self._mechanism_regime]
        self._apply_hidden_mechanism()
        return self.get_agent_observation(), self._info()

    def _info(self) -> dict[str, Any]:
        info = {"success": bool(self._env._check_success())}
        if self.expose_audit_info:
            info.update(
                {
                    "benchmark/audit_mechanism_regime": self._mechanism_regime,
                    "benchmark/audit_hidden_response": self._hidden_response,
                    "benchmark/audit_response_yaw_degrees": coupling_to_angle_degrees(self._hidden_response),
                    "benchmark/audit_hinge_angle": float(
                        self._env.sim.data.qpos[self._env.hinge_qpos_addr]
                    ),
                }
            )
        return info

    def step(self, action):
        effective_action = apply_response(action, self._hidden_response)
        _, reward, done, _ = self._env.step(effective_action)
        info = self._info()
        return self.get_agent_observation(), float(reward), False, bool(done), info

    def oracle_compensate_action(self, action):
        return oracle_compensate(action, self._hidden_response)

    def task_progress(self) -> float:
        """Dense official-task potential without the hidden response label.

        A short paired probe usually changes the gripper-to-handle distance
        before it rotates the hinge.  Hinge angle alone therefore produced an
        all-zero learning target.  This potential uses the same reaching term
        as robosuite's shaped Door reward and adds continuous opening progress;
        sparse reward and the official success condition remain unchanged.
        """
        if self._env._check_success():
            return 1.0
        distance = float(np.linalg.norm(self._env._gripper_to_handle))
        reaching = 0.25 * (1.0 - np.tanh(10.0 * distance))
        hinge = float(self._env.sim.data.qpos[self._env.hinge_qpos_addr])
        opening = 0.75 * np.clip(hinge / 0.3, 0.0, 1.0)
        return float(np.clip(reaching + opening, 0.0, 1.0))

    def capture_counterfactual_state(self) -> CounterfactualSnapshot:
        # Canonicalize MuJoCo's derived kinematics before both recording the
        # state and constructing the factual observation. robosuite may leave
        # site_xpos from the final internal substep cached even though qpos is
        # already current; restore necessarily calls mj_forward, so doing the
        # same here is required for genuinely matched branch observations.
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
            # robosuite places the fixed-base Door by mutating model arrays,
            # rather than representing that pose in data.qpos. These fields
            # are therefore part of the counterfactual state, especially when
            # cloning into an independently constructed simulator instance.
            "model_body_pos": self._env.sim.model.body_pos.copy(),
            "model_body_quat": self._env.sim.model.body_quat.copy(),
            "model_dof_frictionloss": self._env.sim.model.dof_frictionloss.copy(),
            "model_dof_damping": self._env.sim.model.dof_damping.copy(),
        }
        benchmark = {
            "timestep": int(self._env.timestep),
            "cur_time": float(self._env.cur_time),
            "done": bool(self._env.done),
            "mechanism_regime": int(self._mechanism_regime),
            "hidden_response": float(self._hidden_response),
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
        }
        return CounterfactualSnapshot(simulator, benchmark, exogenous_rng)

    def restore_counterfactual_state(self, snapshot: CounterfactualSnapshot):
        data = self._env.sim.data
        model = self._env.sim.model
        for name in (
            "body_pos", "body_quat", "dof_frictionloss", "dof_damping"
        ):
            model_name = f"model_{name}"
            getattr(model, name)[...] = np.asarray(snapshot.simulator[model_name])
        for name in ("qpos", "qvel", "act", "ctrl", "qacc_warmstart", "mocap_pos", "mocap_quat"):
            target = getattr(data, name)
            target[...] = np.asarray(snapshot.simulator[name])
        data.time = float(snapshot.simulator["time"])
        self._env.timestep = int(snapshot.benchmark["timestep"])
        self._env.cur_time = float(snapshot.benchmark["cur_time"])
        self._env.done = bool(snapshot.benchmark["done"])
        self._mechanism_regime = int(snapshot.benchmark["mechanism_regime"])
        self._hidden_response = float(snapshot.benchmark["hidden_response"])
        self._apply_hidden_mechanism()
        controller = self._env.robots[0].controller
        _restore_attributes(controller, snapshot.benchmark["controller"])
        _restore_attributes(self._env.robots[0], snapshot.benchmark["robot"])
        _restore_attributes(self._env.robots[0].gripper, snapshot.benchmark["gripper"])
        for name, values in snapshot.benchmark["interpolators"].items():
            _restore_attributes(getattr(controller, name), values)
        self._mechanism_rng.set_state(deepcopy(snapshot.exogenous_rng["mechanism"]))
        np.random.set_state(deepcopy(snapshot.exogenous_rng["numpy_global"]))
        self._env.sim.forward()
        self._env._obs_cache = {}

    def close(self):
        self._env.close()
