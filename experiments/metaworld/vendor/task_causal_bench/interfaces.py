"""Platform-neutral exact-state paired-intervention interface."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Callable, Protocol, Sequence

import numpy as np
import torch

from .accounting import InteractionLedger


def clone_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, dict):
        return {key: clone_tree(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(clone_tree(item) for item in value)
    if isinstance(value, list):
        return [clone_tree(item) for item in value]
    return deepcopy(value)


def tree_allclose(left, right, *, atol=1e-7) -> bool:
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            tree_allclose(left[key], right[key], atol=atol) for key in left
        )
    if isinstance(left, (tuple, list)):
        return len(left) == len(right) and all(
            tree_allclose(a, b, atol=atol) for a, b in zip(left, right)
        )
    if isinstance(left, torch.Tensor):
        return torch.allclose(left, torch.as_tensor(right), atol=atol, rtol=0)
    if isinstance(left, np.ndarray):
        return np.allclose(left, np.asarray(right), atol=atol, rtol=0)
    return left == right


class CounterfactualEnv(Protocol):
    num_envs: int

    def capture_counterfactual_state(self) -> "CounterfactualSnapshot": ...
    def restore_counterfactual_state(self, snapshot: "CounterfactualSnapshot"): ...
    def get_agent_observation(self): ...
    def step(self, action): ...


@dataclass(frozen=True)
class CounterfactualSnapshot:
    simulator: Any
    benchmark: Any
    exogenous_rng: Any


@dataclass
class BranchRollout:
    observations: list[Any]
    rewards: list[Any]
    terminated: list[Any]
    truncated: list[Any]
    infos: list[Any]


class PairedInterventionRunner:
    """Execute candidate/control chunks from an audited identical state."""

    def __init__(
        self,
        env: CounterfactualEnv,
        ledger: InteractionLedger,
        *,
        observation_atol: float = 1e-7,
    ):
        self.env = env
        self.ledger = ledger
        self.observation_atol = float(observation_atol)
        self.last_candidate_start = None
        self.last_control_start = None
        self.last_factual_start = None

    def _rollout(self, actions: Sequence, category: str) -> BranchRollout:
        output = BranchRollout([], [], [], [], [])
        for action in actions:
            observation, reward, terminated, truncated, info = self.env.step(action)
            output.observations.append(clone_tree(observation))
            output.rewards.append(clone_tree(reward))
            output.terminated.append(clone_tree(terminated))
            output.truncated.append(clone_tree(truncated))
            output.infos.append(clone_tree(info))
            self.ledger.charge(category, self.env.num_envs)
        return output

    def run(self, candidate_actions: Sequence, control_actions: Sequence):
        if len(candidate_actions) != len(control_actions):
            raise ValueError("candidate and control horizons must match")
        if len(candidate_actions) == 0:
            raise ValueError("paired horizon must be positive")
        factual = self.env.capture_counterfactual_state()
        start_observation = clone_tree(self.env.get_agent_observation())
        self.last_factual_start = clone_tree(start_observation)

        self.env.restore_counterfactual_state(factual)
        candidate_start = clone_tree(self.env.get_agent_observation())
        self.last_candidate_start = clone_tree(candidate_start)
        if not tree_allclose(
            start_observation, candidate_start, atol=self.observation_atol
        ):
            raise RuntimeError("candidate branch did not start from factual state")
        candidate = self._rollout(candidate_actions, "candidate")

        self.env.restore_counterfactual_state(factual)
        control_start = clone_tree(self.env.get_agent_observation())
        self.last_control_start = clone_tree(control_start)
        if not tree_allclose(
            start_observation, control_start, atol=self.observation_atol
        ):
            raise RuntimeError("control branch did not start from factual state")
        control = self._rollout(control_actions, "control")

        self.env.restore_counterfactual_state(factual)
        restored = clone_tree(self.env.get_agent_observation())
        if not tree_allclose(
            start_observation, restored, atol=self.observation_atol
        ):
            raise RuntimeError("factual state was not restored after paired query")
        self.ledger.assert_paired()
        return candidate, control
