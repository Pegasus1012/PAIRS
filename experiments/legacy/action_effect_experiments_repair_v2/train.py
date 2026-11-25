"""Train a centered predictor adapter on the same executed branch pool."""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from model_adapter import CenteredEffectAdapter
from protocol import ANGLES, ROOT, arm, load_npz, sha256, write_json


def load_pool(collection):
    rows, traces = [], []
    for angle in ANGLES:
        tag = arm(angle)
        rows.append(load_npz(collection / tag / "pusht" / f"{tag}.npz"))
        traces.append(load_npz(collection / tag / "trace.npz"))
    reference = rows[ANGLES.index(0)]
    ready = reference["episode_response_context_ready"].astype(bool)
    for row, trace in zip(rows, traces):
        if not np.array_equal(row["episode_response_context_ready"].astype(bool), ready):
            raise ValueError("outcome readiness differs across branches")
        if not np.array_equal(trace["ready"].astype(bool), ready):
            raise ValueError("trace and outcome readiness differ")
    # Unready groups are already excluded by both predictor training recipes.
    # The outcome writer zero-fills their contexts; trace keeps partial history.
    # Check retained contexts strictly, without modifying either raw artifact.
    for row, trace in zip(rows, traces):
        for key in ("selection_indices", "seeds", "episode_hidden_rotation_degrees"):
            if not np.array_equal(row[key], reference[key]):
                raise ValueError(f"unmatched branch metadata: {key}")
        if not np.allclose(row["episode_response_contexts"], reference["episode_response_contexts"], atol=1e-6, rtol=0):
            raise ValueError("unmatched response prefixes")
        if not np.allclose(trace["z"][:, :4], traces[0]["z"][:, :4], atol=1e-6, rtol=0):
            raise ValueError("frozen latent histories differ before intervention")
        if not np.allclose(trace["context"][ready], reference["episode_response_contexts"][ready], atol=1e-6, rtol=0):
            raise ValueError("trace and outcome contexts differ")
        if not np.array_equal(trace["block_times"], traces[0]["block_times"]):
            raise ValueError("traces have unequal rollout horizons")
    placebo = load_npz(collection / "placebo_p00" / "pusht/placebo_p00.npz")
    for key in ("selection_indices", "episode_successes", "episode_scores", "episode_response_contexts"):
        if not np.array_equal(placebo[key], reference[key]):
            raise ValueError(f"identical-action placebo mismatch: {key}")
    placebo_trace = load_npz(collection / "placebo_p00/trace.npz")
    ref_trace = traces[ANGLES.index(0)]
    if not np.allclose(placebo_trace["z"], ref_trace["z"], atol=1e-6, rtol=0):
        raise ValueError("identical-action latent trajectory mismatch")
    return rows, traces


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--collection", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--epochs", type=int, default=800)
    p.add_argument("--patience", type=int, default=100)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    rows, traces = load_pool(args.collection)
    times = traces[0]["block_times"]
    # Layout [start, candidate, block, feature], preserving group splits.
    z = np.stack([t["z"][:, times] for t in traces], 1)
    y = np.stack([t["z"][:, times + 5] for t in traces], 1)
    a = np.stack([t["action_emb"] for t in traces], 1)
    base = np.stack([t["base_prediction"] for t in traces], 1)
    valid = np.stack([t["block_valid"] for t in traces], 1)
    ready = np.stack([t["ready"].astype(bool) for t in traces]).all(0)
    # Match the policy trainer's drop-incomplete-groups BEFORE splitting.
    selection_indices = rows[0]["selection_indices"][ready]
    dropped_incomplete_groups = int((~ready).sum())
    z, y, a, base, valid = [x[ready] for x in (z, y, a, base, valid)]
    n = len(z)
    if n < 16:
        raise ValueError("formal training requires at least 16 restored groups")
    # Same unstratified split recipe as historical ordinal policy training.
    ids = np.random.default_rng(70000 + args.seed).permutation(n)
    n_val = max(8, round(.25 * n))
    val_ids, train_ids = ids[:n_val], ids[n_val:]
    if len(train_ids) < 8:
        raise ValueError("too few training groups")
    ctx = traces[0]["context"][ready, None, None]
    ctx = np.broadcast_to(ctx, z.shape[:-1] + (ctx.shape[-1],)).copy()
    tensors = [torch.tensor(x, device=args.device, dtype=torch.float32) for x in (z, a, ctx, y, base)]
    zt, at, ct, yt, bt = tensors
    mask = torch.tensor(valid, device=args.device)
    noop = torch.tensor(traces[0]["noop_emb"], device=args.device)
    torch.manual_seed(80000 + args.seed)
    # Choose width analytically from the policy head's 6,337-parameter budget;
    # no validation/test search over model capacities.
    width = max(1, round((6337 - z.shape[-1]) /
                        (2*z.shape[-1] + a.shape[-1] + ctx.shape[-1] + 1)))
    adapter = CenteredEffectAdapter(z.shape[-1], a.shape[-1], width=width).to(args.device)
    with torch.no_grad():
        inputs = torch.cat([zt[train_ids], at[train_ids], ct[train_ids]], -1)[mask[train_ids]]
        adapter.mean.copy_(inputs.mean(0))
        scale = inputs.std(0, unbiased=False)
        adapter.scale.copy_(torch.where(scale < 1e-5, 1., scale))
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=5e-4, weight_decay=1e-4)
    ref = ANGLES.index(0)

    def loss(group_ids, regularize):
        residual = adapter(zt[group_ids], at[group_ids], noop, ct[group_ids])
        prediction = bt[group_ids] + residual
        # Each restored group receives equal weight, regardless of survival.
        factual = (prediction - yt[group_ids]).square().mean(-1)
        vm = mask[group_ids]
        counts = vm.sum((1, 2))
        usable = counts > 0
        if not usable.any():
            raise ValueError("no valid post-prefix transitions")
        factual = ((factual * vm).sum((1, 2))[usable] / counts[usable]).mean()
        # Only the FIRST block has a shared source state across candidates.
        pair_valid = vm[:, :, 0] & vm[:, ref:ref+1, 0]
        pair_valid[:, ref] = False
        delta = prediction[:, :, 0] - prediction[:, ref:ref+1, 0]
        target = yt[group_ids, :, 0] - yt[group_ids, ref:ref+1, 0]
        effect = (delta - target).square().mean(-1)
        counts = pair_valid.sum(1)
        usable = counts > 0
        if not usable.any():
            raise ValueError("no valid same-source effect pairs")
        effect = ((effect * pair_valid).sum(1)[usable] / counts[usable]).mean()
        penalty = .002 * residual.square().mean() if regularize else 0.
        return factual + effect + penalty

    best, history = None, []
    for epoch in range(args.epochs):
        optimizer.zero_grad(set_to_none=True)
        objective = loss(train_ids, True)
        if not torch.isfinite(objective):
            raise RuntimeError("nonfinite training loss")
        objective.backward()
        optimizer.step()
        with torch.no_grad():
            validation = float(loss(val_ids, False))
        history.append(dict(epoch=epoch, training=float(objective.detach()), validation=validation))
        if best is None or validation < best["loss"]:
            best = dict(loss=validation, epoch=epoch, state=copy.deepcopy(adapter.state_dict()))
        elif epoch - best["epoch"] >= args.patience:
            break
    metadata = dict(schema="doppler.paired_effect_predictor_adapter.v1", spec=adapter.spec,
                    trainable_parameters=sum(x.numel() for x in adapter.parameters()),
                    seed=args.seed, train_selection_indices=selection_indices[train_ids].tolist(),
                    validation_selection_indices=selection_indices[val_ids].tolist(),
                    dropped_incomplete_groups=dropped_incomplete_groups,
                    best_epoch=best["epoch"], best_validation_loss=best["loss"],
                    source_pool=str(args.collection.resolve()),
                    base_checkpoint_sha256=sha256(ROOT / "checkpoints/pusht/lewm_object.ckpt"),
                    trace_sha256={arm(x): sha256(args.collection / arm(x) / "trace.npz") for x in ANGLES},
                    objective="group-mean factual one-block MSE + first-block paired-effect MSE + .002 residual L2",
                    scope="local Do-JEPA-inspired predictor control; not official reproduction",
                    context="same observable 12-dimensional three-action response prefix; no hidden angle")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(spec=adapter.spec, state_dict=best["state"], noop_emb=noop.cpu(), metadata=metadata), args.output)
    write_json(args.output.with_suffix(".json"), dict(metadata=metadata, history=history))


if __name__ == "__main__":
    main()
