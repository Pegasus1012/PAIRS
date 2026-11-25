"""Utilities for same-family baseline/oracle behavioral-cloning gates."""

from __future__ import annotations

from dataclasses import dataclass
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn


def _numpy(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def aligned_transitions(trajectory: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Read both robosuite-style and DEMO3-style demonstration layouts."""

    actions = [_numpy(value).astype(np.float32) for value in trajectory["actions"]]
    observations = trajectory.get("observations") or []
    if observations and len(observations) == len(actions):
        obs = [_numpy(value).astype(np.float32) for value in observations]
        act = actions
    else:
        next_observations = [
            _numpy(value).astype(np.float32)
            for value in trajectory["next_observations"]
        ]
        # DEMO3 datasets place a NaN sentinel at actions[0] and the initial
        # observation at next_observations[0].
        if len(next_observations) != len(actions):
            raise ValueError("trajectory observations/actions are not aligned")
        obs, act = next_observations[:-1], actions[1:]
    obs_array = np.stack(obs)
    act_array = np.stack(act)
    finite = np.isfinite(obs_array).all(axis=-1) & np.isfinite(act_array).all(axis=-1)
    return obs_array[finite], act_array[finite]


def load_paired_dataset(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load alternating low/high trajectories without reading hidden labels."""

    with Path(path).open("rb") as stream:
        trajectories = pickle.load(stream)
    if len(trajectories) < 2 or len(trajectories) % 2:
        raise ValueError("paired dataset must contain an even number of trajectories")
    observations, actions, regimes = [], [], []
    for index, trajectory in enumerate(trajectories):
        obs, act = aligned_transitions(trajectory)
        observations.append(obs)
        actions.append(act)
        # Pair order is collection metadata, not a mechanism label stored in
        # the learner observation. Only the privileged oracle consumes it.
        regimes.append(np.full(len(obs), index % 2, dtype=np.int64))
    return np.concatenate(observations), np.concatenate(actions), np.concatenate(regimes)


class BCPolicy(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, *, conditioned: bool):
        super().__init__()
        self.conditioned = bool(conditioned)
        input_dim = int(obs_dim) + (2 if conditioned else 0)
        self.network = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.LayerNorm(256),
            nn.Mish(),
            nn.Linear(256, 256),
            nn.Mish(),
            nn.Linear(256, action_dim),
            nn.Tanh(),
        )
        self.register_buffer("obs_mean", torch.zeros(obs_dim))
        self.register_buffer("obs_std", torch.ones(obs_dim))

    def set_normalization(self, observations: torch.Tensor) -> None:
        self.obs_mean.copy_(observations.mean(dim=0))
        self.obs_std.copy_(observations.std(dim=0).clamp_min(1e-3))

    def forward(self, observation: torch.Tensor, regime: torch.Tensor | None = None):
        features = (observation - self.obs_mean) / self.obs_std
        if self.conditioned:
            if regime is None:
                raise ValueError("conditioned BC policy requires a mechanism regime")
            if regime.ndim == 2 and regime.shape[-1] == 2:
                one_hot = regime.to(features.dtype)
            else:
                one_hot = torch.nn.functional.one_hot(regime.long(), 2).to(features.dtype)
            features = torch.cat((features, one_hot), dim=-1)
        return self.network(features)


@dataclass(frozen=True)
class BCTrainingResult:
    train_loss: float
    validation_loss: float
    steps: int


def train_bc_policy(
    policy: BCPolicy,
    observations: np.ndarray,
    actions: np.ndarray,
    regimes: np.ndarray,
    *,
    steps: int,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> BCTrainingResult:
    if steps < 1 or batch_size < 1:
        raise ValueError("steps and batch_size must be positive")
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    obs = torch.as_tensor(observations, dtype=torch.float32)
    act = torch.as_tensor(actions, dtype=torch.float32)
    regime = torch.as_tensor(
        regimes,
        dtype=torch.float32 if np.asarray(regimes).ndim == 2 else torch.long,
    )
    permutation = torch.randperm(len(obs), generator=generator)
    split = max(1, int(0.9 * len(obs)))
    train_index, validation_index = permutation[:split], permutation[split:]
    if not len(validation_index):
        validation_index = train_index[-1:]
    policy = policy.to(device)
    policy.set_normalization(obs[train_index].to(device))
    optimizer = torch.optim.AdamW(policy.parameters(), lr=3e-4, weight_decay=1e-5)
    last_loss = float("nan")
    policy.train()
    for _ in range(steps):
        sample = train_index[
            torch.randint(len(train_index), (batch_size,), generator=generator)
        ]
        prediction = policy(
            obs[sample].to(device),
            regime[sample].to(device) if policy.conditioned else None,
        )
        loss = torch.nn.functional.mse_loss(prediction, act[sample].to(device))
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite BC capacity loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.0)
        optimizer.step()
        last_loss = float(loss.detach().cpu())
    policy.eval()
    with torch.no_grad():
        validation_prediction = policy(
            obs[validation_index].to(device),
            regime[validation_index].to(device) if policy.conditioned else None,
        )
        validation_loss = float(
            torch.nn.functional.mse_loss(
                validation_prediction, act[validation_index].to(device)
            ).cpu()
        )
    return BCTrainingResult(last_loss, validation_loss, steps)
