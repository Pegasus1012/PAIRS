"""Small deployment-time components for DOPPLER action reranking."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch


class AnchoredResidualPolicy(torch.nn.Module):
    """Low-rank residual on a frozen continuous-action policy prior.

    The wrapped policy keeps its original log standard deviation.  DOPPLER
    learns only a bounded correction to the Gaussian mean, so counterfactual
    supervision can alter action generation without rewriting the pretrained
    world model or erasing its nominal behavior.
    """

    def __init__(self, base_policy, latent_dim, action_dim, rank=16,
                 max_mean_delta=1.0):
        super().__init__()
        self.base_policy = base_policy
        self.base_policy.requires_grad_(False)
        self.down = torch.nn.Linear(latent_dim, rank, bias=False)
        self.up = torch.nn.Linear(rank, action_dim, bias=False)
        torch.nn.init.normal_(self.down.weight, std=0.02)
        torch.nn.init.zeros_(self.up.weight)
        self.max_mean_delta = float(max_mean_delta)

    def residual(self, z):
        return self.max_mean_delta * torch.tanh(
            self.up(torch.nn.functional.silu(self.down(z)))
        )

    def forward(self, z):
        with torch.no_grad():
            base_mean, base_log_std = self.base_policy(z).chunk(2, dim=-1)
        return torch.cat([base_mean + self.residual(z), base_log_std], dim=-1)


def pusht_response_features(context):
    """Expand observable command/displacement history with geometry terms."""
    value = np.asarray(context, dtype=np.float32)
    steps = value.reshape(value.shape[0], -1, 4)
    command, displacement = steps[..., :2], steps[..., 2:]
    dot = np.sum(command * displacement, axis=-1, keepdims=True)
    cross = (
        command[..., :1] * displacement[..., 1:2]
        - command[..., 1:2] * displacement[..., :1]
    )
    command_norm = np.linalg.norm(command, axis=-1, keepdims=True)
    displacement_norm = np.linalg.norm(displacement, axis=-1, keepdims=True)
    denominator = np.maximum(command_norm * displacement_norm, 1e-6)
    cosine, sine = dot / denominator, cross / denominator
    engineered = np.concatenate(
        [dot, cross, command_norm, displacement_norm, cosine, sine], axis=-1
    ).reshape(value.shape[0], -1)
    return np.concatenate([value.reshape(value.shape[0], -1), engineered], axis=-1)


def pusht_contact_response_features(context):
    """Expand observable command/agent/block contact history."""
    value = np.asarray(context, dtype=np.float32)
    steps = value.reshape(value.shape[0], -1, 7)
    command = steps[..., :2]
    agent = steps[..., 2:4]
    block = steps[..., 4:6]
    contact_count = steps[..., 6:7]

    def geometry(left, right):
        dot = np.sum(left * right, axis=-1, keepdims=True)
        cross = left[..., :1] * right[..., 1:2] - left[..., 1:2] * right[..., :1]
        left_norm = np.linalg.norm(left, axis=-1, keepdims=True)
        right_norm = np.linalg.norm(right, axis=-1, keepdims=True)
        denominator = np.maximum(left_norm * right_norm, 1e-6)
        return np.concatenate(
            [dot, cross, left_norm, right_norm, dot / denominator, cross / denominator],
            axis=-1,
        )

    engineered = np.concatenate(
        [geometry(command, block), geometry(agent, block), contact_count], axis=-1
    )
    return np.concatenate(
        [value.reshape(value.shape[0], -1), engineered.reshape(value.shape[0], -1)],
        axis=-1,
    )


class PushTEliteScore(torch.nn.Module):
    """Score a CEM action sequence conditioned on the full PushT state."""

    def __init__(self, state_dim=15, sequence_dim=50, hidden_dim=128):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(state_dim + sequence_dim, hidden_dim),
            torch.nn.LayerNorm(hidden_dim),
            torch.nn.SiLU(),
            torch.nn.Linear(hidden_dim, hidden_dim),
            torch.nn.SiLU(),
            torch.nn.Linear(hidden_dim, 1),
        )

    def forward(self, state, sequences):
        if state.ndim == 2:
            state = state[:, None, :].expand(-1, sequences.shape[1], -1)
        flat_sequence = sequences.flatten(start_dim=2)
        return self.net(torch.cat([state, flat_sequence], dim=-1)).squeeze(-1)


class PushTResidualPlanNet(torch.nn.Module):
    """Generate a bounded residual around a frozen planner's action mean.

    The network is deliberately mechanism agnostic: it receives observable
    task state and the frozen planner's proposed sequence, then predicts a
    correction in normalized sequence coordinates.  It is trained from
    same-state outcome preferences rather than hidden dynamics parameters.
    """

    def __init__(self, state_dim=15, sequence_dim=50, hidden_dim=128,
                 rank=32, max_delta=2.0):
        super().__init__()
        self.max_delta = float(max_delta)
        self.trunk = torch.nn.Sequential(
            torch.nn.Linear(state_dim + sequence_dim, hidden_dim),
            torch.nn.LayerNorm(hidden_dim),
            torch.nn.SiLU(),
            torch.nn.Linear(hidden_dim, rank),
            torch.nn.SiLU(),
        )
        self.output = torch.nn.Linear(rank, sequence_dim)
        # Start exactly at the frozen planner.  Learning must earn every
        # deviation through measured counterfactual preferences.
        torch.nn.init.zeros_(self.output.weight)
        torch.nn.init.zeros_(self.output.bias)

    def forward(self, state, base_sequence):
        base_flat = base_sequence.flatten(start_dim=1)
        delta = self.max_delta * torch.tanh(
            self.output(self.trunk(torch.cat([state, base_flat], dim=-1)))
        )
        return base_flat + delta


class PushTBasisCoefficientNet(torch.nn.Module):
    """Generate bounded coefficients in a fixed shared action basis."""

    def __init__(self, context_dim, sequence_dim, basis_rank,
                 hidden_dim=128, max_coefficient=1.5):
        super().__init__()
        self.max_coefficient = float(max_coefficient)
        self.net = torch.nn.Sequential(
            torch.nn.Linear(context_dim + sequence_dim, hidden_dim),
            torch.nn.LayerNorm(hidden_dim),
            torch.nn.SiLU(),
            torch.nn.Linear(hidden_dim, hidden_dim),
            torch.nn.SiLU(),
            torch.nn.Linear(hidden_dim, basis_rank),
        )
        torch.nn.init.zeros_(self.net[-1].weight)
        torch.nn.init.zeros_(self.net[-1].bias)

    def forward(self, context, base_sequence):
        base_flat = base_sequence.flatten(start_dim=1)
        return self.max_coefficient * torch.tanh(
            self.net(torch.cat([context, base_flat], dim=-1))
        )


class PushTBasisCategoricalNet(torch.nn.Module):
    """Score fixed basis corrections with an action-conditioned shared head."""

    def __init__(self, context_dim, sequence_dim, basis_rank,
                 hidden_dim=128):
        super().__init__()
        codebook = torch.cat([
            torch.zeros(1, basis_rank),
            torch.eye(basis_rank),
            -torch.eye(basis_rank),
        ], dim=0)
        # Interleave +e_i and -e_i to match the sealed collection protocol.
        order = [0] + [index for pair in zip(
            range(1, 1 + basis_rank),
            range(1 + basis_rank, 1 + 2 * basis_rank),
        ) for index in pair]
        self.register_buffer("coefficient_codebook", codebook[order])
        self.net = torch.nn.Sequential(
            torch.nn.Linear(
                context_dim + sequence_dim + basis_rank, hidden_dim
            ),
            torch.nn.LayerNorm(hidden_dim),
            torch.nn.SiLU(),
            torch.nn.Linear(hidden_dim, hidden_dim),
            torch.nn.SiLU(),
            torch.nn.Linear(hidden_dim, 1),
        )
        # Candidate zero is the frozen planner. Equal initial logits keep the
        # adapter neutral until measured preferences supply a gradient.
        torch.nn.init.zeros_(self.net[-1].weight)
        torch.nn.init.zeros_(self.net[-1].bias)

    def forward(self, context, base_sequence):
        base_flat = base_sequence.flatten(start_dim=1)
        batch = context.shape[0]
        candidates = self.coefficient_codebook.shape[0]
        features = torch.cat([
            context[:, None].expand(-1, candidates, -1),
            base_flat[:, None].expand(-1, candidates, -1),
            self.coefficient_codebook[None].expand(batch, -1, -1),
        ], dim=-1)
        return self.net(features).squeeze(-1)


class PushTBasisFactorizedGateNet(torch.nn.Module):
    """Factorize whether to intervene from which basis direction to use."""

    def __init__(self, context_dim, sequence_dim, basis_rank, hidden_dim=16):
        super().__init__()
        self.basis_rank = int(basis_rank)
        self.trunk = torch.nn.Sequential(
            torch.nn.Linear(context_dim + sequence_dim, hidden_dim),
            torch.nn.LayerNorm(hidden_dim),
            torch.nn.SiLU(),
        )
        self.output = torch.nn.Linear(hidden_dim, 1 + basis_rank)
        torch.nn.init.zeros_(self.output.weight)
        torch.nn.init.zeros_(self.output.bias)

    def forward(self, context, base_sequence):
        base_flat = base_sequence.flatten(start_dim=1)
        values = self.output(self.trunk(torch.cat([context, base_flat], -1)))
        intervention = values[:, :1]
        direction = values[:, 1:]
        # Collection order is [0, +e1, -e1, ..., +er, -er]. The no-op logit
        # is the fixed reference; intervention must earn a positive advantage.
        signed = torch.stack(
            (intervention + direction, intervention - direction), dim=-1
        ).flatten(start_dim=1)
        return torch.cat((torch.zeros_like(intervention), signed), dim=-1)


class PushTBasisInternalizedPlanAdapter:
    """Deploy a policy whose residual is constrained to a shared basis."""

    def __init__(self, artifact: str | Path, device="cpu"):
        payload = torch.load(artifact, map_location=device, weights_only=False)
        self.model = PushTBasisCoefficientNet(**payload["model_config"]).to(device)
        self.model.load_state_dict(payload["state_dict"])
        self.model.eval()
        self.context_mean = torch.as_tensor(
            payload["context_mean"], dtype=torch.float32, device=device
        )
        self.context_std = torch.as_tensor(
            payload["context_std"], dtype=torch.float32, device=device
        )
        self.base_mean = torch.as_tensor(
            payload["base_mean"], dtype=torch.float32, device=device
        )
        self.base_std = torch.as_tensor(
            payload["base_std"], dtype=torch.float32, device=device
        )
        self.basis = torch.as_tensor(
            payload["normalized_basis"], dtype=torch.float32, device=device
        )
        self.metadata = json.loads(payload["metadata_json"])
        self.context_keys = tuple(self.metadata["context_keys"])
        self.device = torch.device(device)
        self.last_coefficients = None

    def _context(self, info_dict):
        values = []
        for key in self.context_keys:
            value = info_dict[key]
            if not torch.is_tensor(value):
                value = torch.as_tensor(value)
            value = value.to(self.device, dtype=torch.float32)
            values.append(value.reshape(value.shape[0], -1))
        return torch.cat(values, dim=-1)

    @torch.inference_mode()
    def __call__(self, info_dict, outputs):
        context = self._context(info_dict)
        base = outputs["actions"].to(self.device, dtype=torch.float32)
        solver_shape = base.shape
        plan_shape = tuple(self.basis.shape[1:])
        if base.ndim != 3 or base[0].numel() != int(np.prod(plan_shape)):
            raise ValueError(
                f"basis plan shape mismatch: solver={tuple(solver_shape)}, "
                f"basis={plan_shape}"
            )
        base = base.reshape(base.shape[0], *plan_shape)
        context_norm = (context - self.context_mean) / self.context_std
        base_norm = (base - self.base_mean) / self.base_std
        coefficients = self.model(context_norm, base_norm)
        residual = torch.einsum("br,rtd->btd", coefficients, self.basis)
        branch_steps = int(self.metadata.get("branch_steps", base.shape[1]))
        if branch_steps < residual.shape[1]:
            residual[:, branch_steps:] = 0
        self.last_coefficients = coefficients.detach().cpu().numpy()
        return (base + residual).reshape(solver_shape).detach().cpu()


class PushTBasisCategoricalPlanAdapter:
    """Deploy a learned categorical correction with one policy forward pass."""

    def __init__(
        self, artifact: str | Path, device="cpu", application_mode="repeated"
    ):
        payload = torch.load(artifact, map_location=device, weights_only=False)
        architecture = json.loads(payload["metadata_json"]).get(
            "policy_architecture", "action_conditioned_shared_scorer"
        )
        model_class = (
            PushTBasisFactorizedGateNet
            if architecture == "factorized_intervention_gate"
            else PushTBasisCategoricalNet
        )
        self.model = model_class(**payload["model_config"]).to(device)
        self.model.load_state_dict(payload["state_dict"])
        self.model.eval()
        self.context_mean = torch.as_tensor(
            payload["context_mean"], dtype=torch.float32, device=device
        )
        self.context_std = torch.as_tensor(
            payload["context_std"], dtype=torch.float32, device=device
        )
        self.base_mean = torch.as_tensor(
            payload["base_mean"], dtype=torch.float32, device=device
        )
        self.base_std = torch.as_tensor(
            payload["base_std"], dtype=torch.float32, device=device
        )
        self.basis = torch.as_tensor(
            payload["normalized_basis"], dtype=torch.float32, device=device
        )
        self.coefficient_codebook = torch.as_tensor(
            payload["candidate_coefficients"],
            dtype=torch.float32, device=device,
        )
        self.metadata = json.loads(payload["metadata_json"])
        self.context_keys = tuple(self.metadata["context_keys"])
        self.device = torch.device(device)
        if application_mode not in ("repeated", "one_shot"):
            raise ValueError(
                "basis application_mode must be repeated or one_shot"
            )
        self.application_mode = application_mode
        self.last_choice = None
        self.last_probabilities = None

    def _context(self, info_dict):
        values = []
        for key in self.context_keys:
            value = info_dict[key]
            if not torch.is_tensor(value):
                value = torch.as_tensor(value)
            value = value.to(self.device, dtype=torch.float32)
            values.append(value.reshape(value.shape[0], -1))
        return torch.cat(values, dim=-1)

    @torch.inference_mode()
    def __call__(self, info_dict, outputs):
        context = self._context(info_dict)
        base = outputs["actions"].to(self.device, dtype=torch.float32)
        solver_shape = base.shape
        plan_shape = tuple(self.basis.shape[1:])
        if base.ndim != 3 or base[0].numel() != int(np.prod(plan_shape)):
            raise ValueError(
                f"basis plan shape mismatch: solver={tuple(solver_shape)}, "
                f"basis={plan_shape}"
            )
        base = base.reshape(base.shape[0], *plan_shape)
        context_norm = (context - self.context_mean) / self.context_std
        base_norm = (base - self.base_mean) / self.base_std
        logits = self.model(context_norm, base_norm)
        probabilities = torch.softmax(logits, dim=-1)
        choices = torch.argmax(logits, dim=-1)
        coefficients = self.coefficient_codebook[choices]
        residual = torch.einsum("br,rtd->btd", coefficients, self.basis)
        ready_key = (
            "doppler_contact_response_just_ready"
            if self.application_mode == "one_shot"
            else "doppler_contact_response_ready"
        )
        ready = info_dict.get(ready_key)
        if ready is not None:
            if not torch.is_tensor(ready):
                ready = torch.as_tensor(ready)
            ready = ready.to(self.device, dtype=torch.bool).reshape(
                base.shape[0], -1
            ).all(-1)
            residual = residual * ready[:, None, None]
            choices = torch.where(ready, choices, torch.zeros_like(choices))
        branch_steps = int(self.metadata.get("branch_steps", base.shape[1]))
        if branch_steps < residual.shape[1]:
            residual[:, branch_steps:] = 0
        self.last_choice = choices.detach().cpu().numpy()
        self.last_probabilities = probabilities.detach().cpu().numpy()
        return (base + residual).reshape(solver_shape).detach().cpu()


def load_pusht_basis_plan_adapter(
    artifact: str | Path, device="cpu", application_mode="repeated"
):
    """Load the basis adapter type declared by a training artifact."""
    payload = torch.load(artifact, map_location="cpu", weights_only=False)
    metadata = json.loads(payload["metadata_json"])
    adapter_type = metadata.get("action_adapter_type", "continuous")
    if adapter_type == "categorical":
        return PushTBasisCategoricalPlanAdapter(
            artifact, device=device, application_mode=application_mode
        )
    if adapter_type == "continuous":
        return PushTBasisInternalizedPlanAdapter(artifact, device=device)
    raise ValueError(f"unknown shared-basis adapter type: {adapter_type}")


class PushTResidualPlanAdapter:
    """Deployment-time residual action generator learned by DOPPLER.

    Unlike :class:`PushTEliteReranker`, this adapter does not select among
    solver candidates.  It transforms the frozen solver mean with one learned
    forward pass, so deployment has no counterfactual branching or candidate
    reranking beyond the unchanged base planner.
    """

    def __init__(self, artifact: str | Path, device="cpu"):
        payload = torch.load(artifact, map_location=device, weights_only=False)
        self.model = PushTResidualPlanNet(**payload["model_config"]).to(device)
        self.model.load_state_dict(payload["state_dict"])
        self.model.eval()
        self.state_mean = torch.as_tensor(
            payload["state_mean"], dtype=torch.float32, device=device
        )
        self.state_std = torch.as_tensor(
            payload["state_std"], dtype=torch.float32, device=device
        )
        self.sequence_mean = torch.as_tensor(
            payload["sequence_mean"], dtype=torch.float32, device=device
        )
        self.sequence_std = torch.as_tensor(
            payload["sequence_std"], dtype=torch.float32, device=device
        )
        self.metadata = json.loads(payload["metadata_json"])
        self.device = torch.device(device)
        self.last_residual_norm = None

    @torch.inference_mode()
    def __call__(self, info_dict, outputs):
        states = info_dict["doppler_state"]
        if not torch.is_tensor(states):
            states = torch.as_tensor(states)
        states = states.to(self.device, dtype=torch.float32)
        if states.ndim == 3 and states.shape[1] == 1:
            states = states[:, 0]
        base = outputs["actions"].to(self.device, dtype=torch.float32)
        # The CEM solver stores action blocks as [B, horizon, block * 2],
        # while measurement groups store the same plan as [B, steps, 2].
        # Restore the measured layout for normalization and learning, then
        # return the solver's original layout to WorldModelPolicy.
        solver_shape = base.shape
        if base.ndim != 3 or base[0].numel() != self.sequence_mean.numel():
            raise ValueError(
                f"residual plan shape mismatch: solver={tuple(solver_shape)}, "
                f"measured={tuple(self.sequence_mean.shape)}"
            )
        base = base.reshape(base.shape[0], *self.sequence_mean.shape)
        state_norm = (states - self.state_mean) / self.state_std
        base_norm = (base - self.sequence_mean) / self.sequence_std
        generated_norm = self.model(state_norm, base_norm).reshape_as(base_norm)
        generated = generated_norm * self.sequence_std + self.sequence_mean
        self.last_residual_norm = torch.linalg.vector_norm(
            generated_norm - base_norm, dim=(-2, -1)
        ).detach().cpu().numpy()
        return generated.reshape(solver_shape).detach().cpu()


class PushTInternalizedPlanAdapter:
    """Direct action generator distilled from counterfactual task effects.

    The effect model is a training-time teacher only.  Deployment performs
    one adapter forward pass on observable context and the frozen CEM mean;
    it neither executes branches nor reranks measured candidates.
    """

    def __init__(self, artifact: str | Path, device="cpu"):
        payload = torch.load(artifact, map_location=device, weights_only=False)
        self.model = PushTResidualPlanNet(**payload["model_config"]).to(device)
        self.model.load_state_dict(payload["state_dict"])
        self.model.eval()
        self.context_mean = torch.as_tensor(
            payload["context_mean"], dtype=torch.float32, device=device
        )
        self.context_std = torch.as_tensor(
            payload["context_std"], dtype=torch.float32, device=device
        )
        self.sequence_mean = torch.as_tensor(
            payload["sequence_mean"], dtype=torch.float32, device=device
        )
        self.sequence_std = torch.as_tensor(
            payload["sequence_std"], dtype=torch.float32, device=device
        )
        self.metadata = json.loads(payload["metadata_json"])
        self.context_keys = tuple(self.metadata["context_keys"])
        self.device = torch.device(device)
        self.last_residual_norm = None

    def _context(self, info_dict):
        values = []
        for key in self.context_keys:
            value = info_dict[key]
            if not torch.is_tensor(value):
                value = torch.as_tensor(value)
            value = value.to(self.device, dtype=torch.float32)
            values.append(value.reshape(value.shape[0], -1))
        return torch.cat(values, dim=-1)

    @torch.inference_mode()
    def __call__(self, info_dict, outputs):
        context = self._context(info_dict)
        base = outputs["actions"].to(self.device, dtype=torch.float32)
        solver_shape = base.shape
        if base.ndim != 3 or base[0].numel() != self.sequence_mean.numel():
            raise ValueError(
                f"internalized plan shape mismatch: solver={tuple(solver_shape)}, "
                f"measured={tuple(self.sequence_mean.shape)}"
            )
        base = base.reshape(base.shape[0], *self.sequence_mean.shape)
        context = (context - self.context_mean) / self.context_std
        base_norm = (base - self.sequence_mean) / self.sequence_std
        generated_norm = self.model(context, base_norm).reshape_as(base_norm)
        branch_steps = int(self.metadata.get("branch_steps", base_norm.shape[1]))
        if branch_steps < base_norm.shape[1]:
            generated_norm[:, branch_steps:] = base_norm[:, branch_steps:]
        generated = generated_norm * self.sequence_std + self.sequence_mean
        self.last_residual_norm = torch.linalg.vector_norm(
            generated_norm - base_norm, dim=(-2, -1)
        ).detach().cpu().numpy()
        return generated.reshape(solver_shape).detach().cpu()


class PushTEliteReranker:
    """Callable plan selector consumed by ``WorldModelPolicy``."""

    def __init__(self, artifact: str | Path, device="cpu"):
        payload = torch.load(artifact, map_location=device, weights_only=False)
        config = payload["model_config"]
        self.model = PushTEliteScore(**config).to(device).eval()
        self.model.load_state_dict(payload["state_dict"])
        self.state_mean = torch.as_tensor(
            payload["state_mean"], dtype=torch.float32, device=device
        )
        self.state_std = torch.as_tensor(
            payload["state_std"], dtype=torch.float32, device=device
        )
        self.sequence_mean = torch.as_tensor(
            payload["sequence_mean"], dtype=torch.float32, device=device
        )
        self.sequence_std = torch.as_tensor(
            payload["sequence_std"], dtype=torch.float32, device=device
        )
        self.device = torch.device(device)
        self.metadata = json.loads(payload["metadata_json"])
        self.last_selected_indices = None

    @torch.inference_mode()
    def __call__(self, info_dict, outputs):
        states = info_dict["doppler_state"]
        if not torch.is_tensor(states):
            states = torch.as_tensor(states)
        states = states.to(self.device, dtype=torch.float32)
        if states.ndim == 3 and states.shape[1] == 1:
            states = states[:, 0]
        candidates = outputs["final_topk_candidates"].to(
            self.device, dtype=torch.float32
        )
        candidate_steps = candidates.reshape(
            candidates.shape[0], candidates.shape[1], -1, 2
        )
        states = (states - self.state_mean) / self.state_std
        candidates_norm = (
            candidate_steps - self.sequence_mean
        ) / self.sequence_std
        scores = self.model(states, candidates_norm)
        selected = scores.argmax(dim=1)
        self.last_selected_indices = selected.detach().cpu().numpy()
        batch = torch.arange(len(selected), device=self.device)
        return candidates[batch, selected].detach().cpu()


class PushTMPPIPreferenceGuidance:
    """Score every MPPI proposal with a learned PAIRS preference model.

    This uses the same artifact as :class:`PushTEliteReranker`, but exposes
    scores before elite selection instead of replacing the final plan.  The
    TD-MPC2 solver can therefore use measured-outcome preferences during each
    distribution update, including for trajectories proposed by an adapted
    actor and newly sampled trajectories that were never in the acquisition
    candidate set.
    """

    def __init__(self, artifact: str | Path, device="cpu"):
        payload = torch.load(artifact, map_location=device, weights_only=False)
        self.model = PushTEliteScore(**payload["model_config"]).to(device).eval()
        self.model.load_state_dict(payload["state_dict"])
        self.state_mean = torch.as_tensor(
            payload["state_mean"], dtype=torch.float32, device=device
        )
        self.state_std = torch.as_tensor(
            payload["state_std"], dtype=torch.float32, device=device
        )
        self.sequence_mean = torch.as_tensor(
            payload["sequence_mean"], dtype=torch.float32, device=device
        )
        self.sequence_std = torch.as_tensor(
            payload["sequence_std"], dtype=torch.float32, device=device
        )
        self.metadata = json.loads(payload["metadata_json"])
        self.device = torch.device(device)
        self.last_scores = None

    @torch.inference_mode()
    def __call__(self, info_dict, candidates):
        states = info_dict["doppler_state"]
        if not torch.is_tensor(states):
            states = torch.as_tensor(states)
        states = states.to(self.device, dtype=torch.float32)
        if states.ndim == 3 and states.shape[1] == 1:
            states = states[:, 0]

        candidates = candidates.to(self.device, dtype=torch.float32)
        if candidates.ndim != 4:
            raise ValueError(
                "MPPI preference candidates must have shape [B,K,H,A], got "
                f"{tuple(candidates.shape)}"
            )
        measured_shape = tuple(self.sequence_mean.shape)
        if candidates[0, 0].numel() != int(np.prod(measured_shape)):
            raise ValueError(
                "MPPI preference plan shape mismatch: "
                f"solver={tuple(candidates.shape[2:])}, measured={measured_shape}"
            )
        candidate_steps = candidates.reshape(
            candidates.shape[0], candidates.shape[1], *measured_shape
        )
        state_norm = (states - self.state_mean) / self.state_std
        candidate_norm = (
            candidate_steps - self.sequence_mean
        ) / self.sequence_std
        scores = self.model(state_norm, candidate_norm)
        self.last_scores = scores.detach().cpu().numpy()
        return scores


class PushTResponseAngleNet(torch.nn.Module):
    """Predict a bounded action-compensation angle from response history."""

    def __init__(self, context_dim=12, hidden_dim=64, angle_limit=60.0):
        super().__init__()
        self.angle_limit = float(angle_limit)
        self.net = torch.nn.Sequential(
            torch.nn.Linear(context_dim, hidden_dim),
            torch.nn.LayerNorm(hidden_dim),
            torch.nn.SiLU(),
            torch.nn.Linear(hidden_dim, hidden_dim),
            torch.nn.SiLU(),
            torch.nn.Linear(hidden_dim, 1),
        )

    def forward(self, context):
        return self.angle_limit * torch.tanh(self.net(context).squeeze(-1))


class PushTResponseMatrixNet(torch.nn.Module):
    """Predict a bounded residual linear map for planar actions."""

    def __init__(self, context_dim=30, hidden_dim=64, residual_limit=1.0):
        super().__init__()
        self.residual_limit = float(residual_limit)
        self.net = torch.nn.Sequential(
            torch.nn.Linear(context_dim, hidden_dim),
            torch.nn.LayerNorm(hidden_dim),
            torch.nn.SiLU(),
            torch.nn.Linear(hidden_dim, hidden_dim),
            torch.nn.SiLU(),
            torch.nn.Linear(hidden_dim, 4),
        )
        torch.nn.init.zeros_(self.net[-1].weight)
        torch.nn.init.zeros_(self.net[-1].bias)

    def forward(self, context):
        residual = self.residual_limit * torch.tanh(self.net(context))
        identity = torch.eye(2, dtype=residual.dtype, device=residual.device)
        return identity + residual.reshape(-1, 2, 2)


class PushTResponseMatrixAdapter:
    """Apply a learned unconstrained 2x2 action correction matrix."""

    def __init__(self, artifact: str | Path, device="cpu"):
        payload = torch.load(artifact, map_location=device, weights_only=False)
        config = payload["model_config"]
        self.model = PushTResponseMatrixNet(**config).to(device).eval()
        self.model.load_state_dict(payload["state_dict"])
        self.context_mean = torch.as_tensor(
            payload["context_mean"], dtype=torch.float32, device=device
        )
        self.context_std = torch.as_tensor(
            payload["context_std"], dtype=torch.float32, device=device
        )
        self.device = torch.device(device)
        self.metadata = json.loads(payload["metadata_json"])
        self.last_matrices = None

    @torch.inference_mode()
    def __call__(self, info_dict, actions):
        contexts = info_dict.get("doppler_response_context")
        ready = info_dict.get("doppler_response_ready")
        if contexts is None or ready is None:
            raise KeyError(
                "PushTResponseMatrixAdapter requires response context and readiness"
            )
        features = pusht_response_features(np.asarray(contexts, dtype=np.float32))
        x = torch.as_tensor(features, dtype=torch.float32, device=self.device)
        x = (x - self.context_mean) / self.context_std
        matrices = self.model(x).cpu().numpy()
        ready = np.asarray(ready).reshape(len(matrices), -1)[:, -1].astype(bool)
        matrices[~ready] = np.eye(2, dtype=np.float32)
        output = np.einsum("bij,bj->bi", matrices, np.asarray(actions, dtype=np.float32))
        self.last_matrices = matrices
        return output


class PushTSystemIDAdapter:
    """Analytical online dynamics-identification baseline for PushT.

    The adapter observes the same command--displacement prefix as DOPPLER and
    estimates the planar action rotation with a weighted Procrustes fit.  It
    neither reads the hidden mechanism nor executes counterfactual branches.
    """

    def __init__(self, activation_threshold_degrees=5.0, max_degrees=60.0,
                 min_command_energy=1e-6):
        self.activation_threshold_degrees = float(activation_threshold_degrees)
        self.max_degrees = float(max_degrees)
        self.min_command_energy = float(min_command_energy)
        self.last_angles_degrees = None
        self.last_active = None

    def __call__(self, info_dict, actions):
        contexts = info_dict.get("doppler_response_context")
        ready = info_dict.get("doppler_response_ready")
        if contexts is None or ready is None:
            raise KeyError(
                "PushTSystemIDAdapter requires response context and readiness"
            )
        value = np.asarray(contexts, dtype=np.float32)
        steps = value.reshape(value.shape[0], -1, 4)
        commands, displacements = steps[..., :2], steps[..., 2:]
        ready = np.asarray(ready).reshape(len(steps), -1)[:, -1].astype(bool)
        energy = np.sum(np.square(commands), axis=(-1, -2))
        dot = np.sum(commands * displacements, axis=(-1, -2))
        cross = np.sum(
            commands[..., 0] * displacements[..., 1]
            - commands[..., 1] * displacements[..., 0],
            axis=-1,
        )
        # The observed response is R(theta) a.  Deployment must apply
        # R(-theta) to the command, hence the minus sign.
        angles = -np.rad2deg(np.arctan2(cross, dot)).astype(np.float32)
        angles = np.clip(angles, -self.max_degrees, self.max_degrees)
        active = (
            ready
            & (energy >= self.min_command_energy)
            & (np.abs(angles) >= self.activation_threshold_degrees)
        )
        angles[~active] = 0.0
        output = np.asarray(actions, dtype=np.float32).copy()
        radians = np.deg2rad(angles[active])
        cos, sin = np.cos(radians), np.sin(radians)
        selected = output[active].copy()
        output[active, 0] = cos * selected[:, 0] - sin * selected[:, 1]
        output[active, 1] = sin * selected[:, 0] + cos * selected[:, 1]
        self.last_angles_degrees = angles
        self.last_active = active
        return output


class PushTResponseAdapter:
    """Apply a learned residual rotation using observable response history.

    The adapter sees only ``doppler_response_context`` (raw commands and
    measured displacements) and its readiness flag.  It never receives the
    environment's hidden rotation and performs no online branching.
    """

    def __init__(self, artifact: str | Path, device="cpu",
                 activation_threshold_degrees: float | None = None):
        payload = torch.load(artifact, map_location=device, weights_only=False)
        config = payload["model_config"]
        self.model = PushTResponseAngleNet(**config).to(device).eval()
        self.model.load_state_dict(payload["state_dict"])
        self.context_mean = torch.as_tensor(
            payload["context_mean"], dtype=torch.float32, device=device
        )
        self.context_std = torch.as_tensor(
            payload["context_std"], dtype=torch.float32, device=device
        )
        self.device = torch.device(device)
        self.metadata = json.loads(payload["metadata_json"])
        if activation_threshold_degrees is None:
            activation_threshold_degrees = self.metadata.get(
                "activation_threshold_degrees", 0.0
            )
        self.activation_threshold_degrees = float(activation_threshold_degrees)
        if self.activation_threshold_degrees < 0:
            raise ValueError("activation_threshold_degrees must be non-negative")
        self.last_angles_degrees = None
        self.last_active = None

    @torch.inference_mode()
    def __call__(self, info_dict, actions):
        context_key = self.metadata.get(
            "input_context_key", "doppler_response_context"
        )
        ready_key = self.metadata.get(
            "input_ready_key", "doppler_response_ready"
        )
        contexts = info_dict.get(context_key)
        ready = info_dict.get(ready_key)
        if contexts is None or ready is None:
            raise KeyError(
                f"PushTResponseAdapter requires {context_key} and {ready_key}"
            )
        contexts = np.asarray(contexts)
        contexts = contexts.reshape(contexts.shape[0], -1)
        ready = np.asarray(ready).reshape(contexts.shape[0], -1)[:, -1]
        ready = ready.astype(bool)
        output = np.asarray(actions, dtype=np.float32).copy()
        angles = np.zeros(len(output), dtype=np.float32)
        if ready.any():
            selected_contexts = contexts[ready]
            if self.metadata.get("feature_transform") == "response_geometry_v1":
                selected_contexts = pusht_response_features(selected_contexts)
            elif self.metadata.get("feature_transform") == "contact_response_geometry_v1":
                selected_contexts = pusht_contact_response_features(
                    selected_contexts
                )
            x = torch.as_tensor(
                selected_contexts, dtype=torch.float32, device=self.device
            )
            x = (x - self.context_mean) / self.context_std
            predicted = self.model(x)
            angles[ready] = predicted.detach().cpu().numpy()
            active = ready.copy()
            active[ready] = (
                np.abs(angles[ready]) >= self.activation_threshold_degrees
            )
            angles[~active] = 0.0
            radians = np.deg2rad(angles[active])
            cos, sin = np.cos(radians), np.sin(radians)
            selected = output[active].copy()
            output[active, 0] = cos * selected[:, 0] - sin * selected[:, 1]
            output[active, 1] = sin * selected[:, 0] + cos * selected[:, 1]
        else:
            active = ready.copy()
        self.last_angles_degrees = angles
        self.last_active = active
        return output
