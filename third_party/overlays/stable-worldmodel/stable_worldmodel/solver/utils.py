"""Shared utilities for planning solvers."""

import torch

from stable_worldmodel.protocols import Actionable


def prepare_init_action(
    model,
    info_dict: dict,
    init_action: torch.Tensor | None,
    horizon: int,
    n_envs: int,
    action_dim: int,
) -> torch.Tensor:
    """Extend or generate an initial action sequence to cover the full horizon.

    When the model implements the Actionable protocol, any missing planning
    steps are filled by calling
    ``model.get_action(info_dict, horizon=remaining, prefix_actions=init_action)``,
    so the actor is rolled out from the latent state reached after applying
    the existing warm-start actions.
    When the model is not Actionable, missing steps are zero-padded instead.
    If ``init_action`` already covers the full horizon it is returned unchanged.

    Args:
        model: The solver's world model.
        info_dict: Current observation dict with shape ``(n_envs, ...)``.
        init_action: Optional previous plan of shape ``(n_envs, t, action_dim)``
            where ``t <= horizon``.
        horizon: Full planning horizon expected by the solver.
        n_envs: Number of parallel environments.
        action_dim: Flattened action dimension.

    Returns:
        Action tensor of shape ``(n_envs, horizon, action_dim)``.
    """
    if init_action is not None:
        assert init_action.shape[0] == n_envs, (
            f'init_action batch size {init_action.shape[0]} != n_envs {n_envs}'
        )
        assert init_action.shape[2] == action_dim, (
            f'init_action action_dim {init_action.shape[2]} != action_dim {action_dim}'
        )

    n_prev = init_action.shape[1] if init_action is not None else 0
    remaining = horizon - n_prev

    if remaining <= 0:
        return init_action

    if not isinstance(model, Actionable):
        device = init_action.device if init_action is not None else 'cpu'
        tail = torch.zeros(n_envs, remaining, action_dim, device=device)
        if init_action is not None:
            return torch.cat([init_action, tail], dim=1)
        return tail

    with torch.no_grad():
        tail = model.get_action(
            info_dict, horizon=remaining, prefix_actions=init_action
        )
        # tail: (n_envs, remaining, action_dim)

    # Some Actionable models preserve either a singleton observation-history
    # axis, (B, 1, H, A), or the singleton action-block axis used by the
    # primitive-action contract, (B, H, 1, A).  Accept only those two exact,
    # unambiguous layouts; never squeeze an arbitrary dimension because that
    # could silently change the planning horizon.
    if tail.ndim == 4:
        if tuple(tail.shape) == (n_envs, 1, remaining, action_dim):
            tail = tail[:, 0]
        elif tuple(tail.shape) == (n_envs, remaining, 1, action_dim):
            tail = tail[:, :, 0]
    expected = (n_envs, remaining, action_dim)
    if tuple(tail.shape) != expected:
        raise RuntimeError(
            "Actionable.get_action returned an incompatible planning tensor: "
            f"got {tuple(tail.shape)}, expected {expected}. Check action_block "
            "against the world-model action dimension."
        )

    if init_action is not None:
        return torch.cat([init_action.to(tail.device), tail], dim=1)
    return tail
