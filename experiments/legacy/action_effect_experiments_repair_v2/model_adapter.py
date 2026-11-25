"""Context-conditioned centered predictor residual; Do-JEPA-inspired control.

This is a local controlled baseline, not a reproduction of official Do-JEPA.
The action encoder, visual encoder and original predictor remain frozen.
"""
from __future__ import annotations

from types import MethodType
import copy

import torch
from torch import nn


class CenteredEffectAdapter(nn.Module):
    def __init__(self, z_dim, action_dim, context_dim=12, width=4):
        super().__init__()
        self.spec = dict(z_dim=z_dim, action_dim=action_dim,
                         context_dim=context_dim, width=width)
        size = z_dim + action_dim + context_dim
        self.register_buffer("mean", torch.zeros(size))
        self.register_buffer("scale", torch.ones(size))
        self.net = nn.Sequential(nn.Linear(size, width), nn.SiLU(), nn.Linear(width, z_dim))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z, action_emb, noop_emb, context):
        x = torch.cat([z, action_emb, context], -1).float()
        x0 = torch.cat([z, noop_emb.expand_as(action_emb), context], -1).float()
        return self.net((x - self.mean) / self.scale) - self.net((x0 - self.mean) / self.scale)


def _install(model, checkpoint):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if payload.get("kind") == "full_predictor":
        return install_full_predictor(model, payload)
    device = next(model.parameters()).device
    adapter = CenteredEffectAdapter(**payload["spec"]).to(device).eval()
    adapter.load_state_dict(payload["state_dict"], strict=True)
    adapter.requires_grad_(False)
    noop = payload["noop_emb"].to(device)
    original_predict, original_cost = model.predict, model.get_cost
    active_context = None
    active_ready = None

    def cost(self, info, candidates):
        nonlocal active_context, active_ready
        context = info["doppler_response_context"]
        # CEM expands every info field to [env, sample, history, feature].
        active_context = context[..., -1, :].reshape(-1, adapter.spec["context_dim"]).to(device).float()
        # Policy preprocessing retains boolean fields as Python lists; CEM
        # expands tensors/arrays across samples but leaves those lists alone.
        ready = torch.as_tensor(info["doppler_response_ready"], device=device, dtype=torch.bool)
        if ready.numel() == len(active_context):
            active_ready = ready.reshape(-1)
        elif ready.shape[0] == candidates.shape[0]:
            active_ready = ready.reshape(candidates.shape[0], -1)[:, -1].repeat_interleave(candidates.shape[1])
        else:
            raise ValueError("response readiness does not align with CEM samples")
        try:
            return original_cost(info, candidates)
        finally:
            active_context = None
            active_ready = None

    def predict(self, emb, act_emb):
        prediction = original_predict(emb, act_emb)
        if active_context is None or len(active_context) != len(emb):
            raise RuntimeError("predictor residual called without aligned observable response context")
        context = active_context[:, None].expand(-1, emb.shape[1], -1)
        delta = adapter(emb, act_emb, noop, context).to(prediction.dtype)
        return prediction + delta * active_ready[:, None, None]

    model.predict = MethodType(predict, model)
    model.get_cost = MethodType(cost, model)
    # The original predict method is never serialized or mutated on disk.
    return adapter


def install_full_predictor(model, payload):
    """Use updated predictor only after the common observable prefix."""
    device = next(model.parameters()).device
    updated = copy.deepcopy(model.predictor).to(device).eval().requires_grad_(False)
    updated.load_state_dict(payload["predictor_state_dict"], strict=True)
    original_predict, original_cost = model.predict, model.get_cost
    active_ready = None

    def cost(self, info, candidates):
        nonlocal active_ready
        b, samples = candidates.shape[:2]
        ready = torch.as_tensor(info["doppler_response_ready"], device=device, dtype=torch.bool)
        if ready.numel() == b*samples:
            active_ready = ready.reshape(-1)
        else:
            active_ready = ready.reshape(b, -1)[:, -1].repeat_interleave(samples)
        try:
            return original_cost(info, candidates)
        finally:
            active_ready = None

    def predict(self, emb, act_emb):
        if active_ready is None or len(active_ready) != len(emb):
            raise RuntimeError("full predictor called without aligned response readiness")
        base = original_predict(emb, act_emb)
        prediction = updated(emb, act_emb)
        shape = prediction.shape
        prediction = self.pred_proj(prediction.reshape(-1, shape[-1])).reshape(base.shape)
        return torch.where(active_ready[:, None, None], prediction, base)

    model.get_cost = MethodType(cost, model)
    model.predict = MethodType(predict, model)
    return updated


def install(model, checkpoint):
    # Loading a frozen adapter must not shift subsequent CEM sampling.
    with torch.random.fork_rng():
        return _install(model, checkpoint)
