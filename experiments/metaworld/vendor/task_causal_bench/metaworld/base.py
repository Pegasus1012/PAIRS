"""Exact-state wrapper shared by the Meta-World V2 benchmarks."""

from __future__ import annotations

from copy import deepcopy
import os
from typing import Any

# The benchmark is state-only. GLX lets MuJoCo import on CPU workers where EGL
# may be unavailable; no rendering context is constructed.
os.environ.setdefault("MUJOCO_GL", "glx")

import gymnasium as gym
import mujoco
import numpy as np

from task_causal_bench.interfaces import CounterfactualSnapshot, clone_tree


_MODEL_ARRAYS = (
    "body_pos",
    "body_quat",
    "dof_damping",
    "dof_frictionloss",
    "actuator_gainprm",
    "actuator_biasprm",
)


class MetaWorldHiddenMechanismEnv(gym.Env):
    """Preserve an official Meta-World task while hiding one mechanism."""

    metadata = {"render_modes": []}
    num_envs = 1
    mechanism_values: tuple[float, float]

    def __init__(self, official_env, *, mechanism_values, expose_audit_info, horizon):
        values = tuple(float(value) for value in mechanism_values)
        if len(values) != 2 or min(values) <= 0 or values[0] == values[1]:
            raise ValueError("mechanism_values must be two distinct positive values")
        self._env = official_env
        # Direct construction does not install an ML1 Task object. These flags
        # select the same official goal-hidden task without changing its reward.
        self._env._set_task_called = True
        self._env._freeze_rand_vec = False
        self._env.max_path_length = int(horizon)
        self.mechanism_values = values
        self.expose_audit_info = bool(expose_audit_info)
        self.max_episode_steps = int(horizon)
        self.from_pixels = False
        self._mechanism_rng = np.random.RandomState(0)
        self._mechanism_regime = 0
        self._hidden_mechanism = values[0]
        self._episode_success = False
        self._agent_obs = np.zeros(self._env.observation_space.shape, dtype=np.float32)
        self.action_space = self._env.action_space
        self.observation_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=self._env.observation_space.shape,
            dtype=np.float32,
        )

    @property
    def unwrapped(self):
        return self

    @property
    def official_env(self):
        return self._env

    @property
    def hidden_mechanism(self) -> float:
        return float(self._hidden_mechanism)

    def _apply_hidden_mechanism(self) -> None:
        raise NotImplementedError

    def _audit_fields(self) -> dict[str, Any]:
        raise NotImplementedError

    def get_agent_observation(self) -> np.ndarray:
        # The cache is the observation actually emitted by the official task.
        # In particular, reading it cannot advance Meta-World's frame stack.
        return self._agent_obs.copy()

    def get_observation(self) -> np.ndarray:
        return self.get_agent_observation()

    def _info(self, official_info=None) -> dict[str, Any]:
        info = dict(official_info or {})
        # Meta-World's standard metric is whether success was reached at any
        # point in the episode.  Some tasks can leave the success region again,
        # so reporting only the final step incorrectly turns successful
        # trajectories into failures.
        self._episode_success = bool(
            self._episode_success or bool(info.get("success", False))
        )
        info["success"] = self._episode_success
        if self.expose_audit_info:
            info["benchmark/audit_mechanism_regime"] = int(self._mechanism_regime)
            info.update(self._audit_fields())
        return info

    def reset(self, *, seed: int | None = None, options=None):
        del options
        if seed is not None:
            seed = int(seed)
            self._mechanism_rng = np.random.RandomState(seed ^ 0x4D455441)
            self._env.seed(seed)
        # Meta-World V2 samples reset geometry through NumPy's global RNG.
        global_rng = np.random.get_state()
        try:
            if seed is not None:
                np.random.seed(seed)
            observation, info = self._env.reset()
        finally:
            np.random.set_state(global_rng)
        self._episode_success = False
        self._mechanism_regime = int(self._mechanism_rng.randint(0, 2))
        self._hidden_mechanism = self.mechanism_values[self._mechanism_regime]
        self._apply_hidden_mechanism()
        # Re-read after mj_forward while retaining the official frame-stack.
        self._agent_obs = np.asarray(observation, dtype=np.float32).copy()
        return self.get_agent_observation(), self._info(info)

    def _official_step(self, action):
        return self._env.step(np.asarray(action, dtype=np.float64))

    def step(self, action):
        observation, reward, terminated, truncated, info = self._official_step(action)
        self._agent_obs = np.asarray(observation, dtype=np.float32).copy()
        return (
            self.get_agent_observation(),
            float(reward),
            bool(terminated),
            bool(truncated),
            self._info(info),
        )

    def capture_counterfactual_state(self) -> CounterfactualSnapshot:
        mujoco.mj_forward(self._env.model, self._env.data)
        spec = mujoco.mjtState.mjSTATE_FULLPHYSICS
        state = np.empty(mujoco.mj_stateSize(self._env.model, spec), dtype=np.float64)
        mujoco.mj_getState(self._env.model, self._env.data, state, spec)
        simulator = {"fullphysics": state}
        # mjSTATE_FULLPHYSICS intentionally excludes mocap targets.  The
        # Sawyer controller moves the end-effector by updating these targets,
        # so omitting them makes a restored branch start from the same qpos
        # but a different controller command.
        simulator["mocap_pos"] = self._env.data.mocap_pos.copy()
        simulator["mocap_quat"] = self._env.data.mocap_quat.copy()
        for name in _MODEL_ARRAYS:
            simulator[f"model_{name}"] = np.asarray(getattr(self._env.model, name)).copy()
        benchmark = {
            "mechanism_regime": int(self._mechanism_regime),
            "hidden_mechanism": float(self._hidden_mechanism),
            "agent_observation": self._agent_obs.copy(),
            "curr_path_length": int(self._env.curr_path_length),
            "prev_obs": clone_tree(self._env._prev_obs),
            "last_stable_obs": clone_tree(self._env._last_stable_obs),
            "did_see_sim_exception": bool(self._env._did_see_sim_exception),
            "target_pos": clone_tree(self._env._target_pos),
            "obj_init_pos": clone_tree(self._env.obj_init_pos),
            "init_tcp": clone_tree(self._env.init_tcp),
            "last_rand_vec": clone_tree(self._env._last_rand_vec),
            "action_scale": float(self._env.action_scale),
            "episode_success": bool(self._episode_success),
        }
        exogenous_rng = {
            "mechanism": deepcopy(self._mechanism_rng.get_state()),
            "environment": deepcopy(self._env.np_random.bit_generator.state),
            "numpy_global": deepcopy(np.random.get_state()),
        }
        return CounterfactualSnapshot(simulator, benchmark, exogenous_rng)

    def restore_counterfactual_state(self, snapshot: CounterfactualSnapshot):
        for name in _MODEL_ARRAYS:
            getattr(self._env.model, name)[...] = np.asarray(
                snapshot.simulator[f"model_{name}"]
            )
        spec = mujoco.mjtState.mjSTATE_FULLPHYSICS
        mujoco.mj_setState(
            self._env.model,
            self._env.data,
            np.asarray(snapshot.simulator["fullphysics"]),
            spec,
        )
        self._env.data.mocap_pos[...] = np.asarray(snapshot.simulator["mocap_pos"])
        self._env.data.mocap_quat[...] = np.asarray(snapshot.simulator["mocap_quat"])
        values = snapshot.benchmark
        self._mechanism_regime = int(values["mechanism_regime"])
        self._hidden_mechanism = float(values["hidden_mechanism"])
        self._agent_obs = np.asarray(values["agent_observation"], dtype=np.float32).copy()
        self._env.curr_path_length = int(values["curr_path_length"])
        self._env._prev_obs = clone_tree(values["prev_obs"])
        self._env._last_stable_obs = clone_tree(values["last_stable_obs"])
        self._env._did_see_sim_exception = bool(values["did_see_sim_exception"])
        self._env._target_pos = clone_tree(values["target_pos"])
        self._env.obj_init_pos = clone_tree(values["obj_init_pos"])
        self._env.init_tcp = clone_tree(values["init_tcp"])
        self._env._last_rand_vec = clone_tree(values["last_rand_vec"])
        self._env.action_scale = float(values["action_scale"])
        self._episode_success = bool(values.get("episode_success", False))
        self._mechanism_rng.set_state(deepcopy(snapshot.exogenous_rng["mechanism"]))
        self._env.np_random.bit_generator.state = deepcopy(
            snapshot.exogenous_rng["environment"]
        )
        np.random.set_state(deepcopy(snapshot.exogenous_rng["numpy_global"]))
        mujoco.mj_forward(self._env.model, self._env.data)

    def close(self):
        self._env.close()
