#!/usr/bin/env python3
"""Train a response-conditioned PushT adapter from same-start branch groups."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from pairs.core import (
    PushTResponseAngleNet,
    pusht_response_features,
)


VARIANTS = ("paired", "unpaired", "shuffled")
OBJECTIVES = ("pairwise", "best_action_imitation")


def arm_name(angle: int) -> str:
    return f"comp_{'m' if angle < 0 else 'p'}{abs(angle):02d}"


def load_grid(root: Path, angles: list[int], drop_incomplete_groups: bool = False):
    rows = []
    required = (
        "selection_indices",
        "episode_hidden_rotation_degrees",
        "episode_response_contexts",
        "episode_response_context_ready",
        "episode_successes",
        "episode_scores",
    )
    for angle in angles:
        path = root / arm_name(angle) / "pusht" / f"{arm_name(angle)}.npz"
        with np.load(path, allow_pickle=False) as data:
            missing = [key for key in required if key not in data.files]
            if missing:
                raise KeyError(f"{path} is missing required fields: {missing}")
            rows.append({key: np.asarray(data[key]) for key in required})
    reference = rows[0]
    for row in rows[1:]:
        if not np.array_equal(row["selection_indices"], reference["selection_indices"]):
            raise RuntimeError("branch arms do not use identical starts")
        if not np.array_equal(
            row["episode_hidden_rotation_degrees"],
            reference["episode_hidden_rotation_degrees"],
        ):
            raise RuntimeError("branch arms do not use identical mechanisms")
        if not np.allclose(
            row["episode_response_contexts"],
            reference["episode_response_contexts"],
            atol=1e-6,
            rtol=0,
        ):
            raise RuntimeError("unadapted response prefixes differ across arms")
    ready = reference["episode_response_context_ready"].astype(bool)
    for row in rows[1:]:
        if not np.array_equal(
            row["episode_response_context_ready"].astype(bool), ready
        ):
            raise RuntimeError(
                "response-context readiness differs across counterfactual arms"
            )
    if not ready.all():
        if not drop_incomplete_groups:
            raise RuntimeError("some branch groups lack a complete response context")
        dropped = int((~ready).sum())
        total = len(ready)
        rows = [
            {
                key: value[ready]
                if np.asarray(value).ndim > 0 and len(np.asarray(value)) == total
                else value
                for key, value in row.items()
            }
            for row in rows
        ]
        reference = rows[0]
        reference["dropped_incomplete_groups"] = np.asarray([dropped], dtype=np.int64)
    else:
        reference["dropped_incomplete_groups"] = np.asarray([0], dtype=np.int64)
    contexts = reference["episode_response_contexts"].astype(np.float32)
    successes = np.stack(
        [row["episode_successes"].astype(np.float32) for row in rows], axis=1
    )
    scores = np.stack(
        [row["episode_scores"].astype(np.float32) for row in rows], axis=1
    )
    # Success is lexicographically more important than peak overlap.  The
    # score breaks ties and lets informative non-binary groups contribute.
    utility = successes * 2.0 + scores
    return contexts, successes, scores, utility, reference


def relative_bins(utility: np.ndarray, bins: int) -> np.ndarray:
    labels = np.zeros_like(utility, dtype=np.int64)
    for i, values in enumerate(utility):
        order = np.argsort(np.argsort(values, kind="stable"), kind="stable")
        labels[i] = np.minimum(bins - 1, order * bins // len(values))
        # Equal outcomes must have equal labels; otherwise stable sorting
        # would create preferences unsupported by measured effects.
        for value in np.unique(values):
            mask = np.isclose(values, value, atol=1e-7, rtol=0)
            labels[i, mask] = int(np.round(labels[i, mask].mean()))
    return labels


def transform(contexts, labels, variant, seed):
    rng = np.random.default_rng(80_000 + seed)
    x, y = contexts.copy(), labels.copy()
    if variant == "paired":
        return x, y
    if variant == "unpaired":
        # Preserve both context and action-outcome marginals while destroying
        # their same-episode correspondence.
        return x[rng.permutation(len(x))], y
    if variant == "shuffled":
        for i in range(len(y)):
            y[i] = y[i, rng.permutation(y.shape[1])]
        return x, y
    raise ValueError(variant)


def select_groups(contexts, successes, scores, utility, source, max_groups, seed):
    """Select a deterministic, regime-balanced subset for scaling studies."""
    total = len(contexts)
    if max_groups <= 0 or max_groups >= total:
        return contexts, successes, scores, utility, source
    if max_groups < 1:
        raise ValueError("max_groups must be positive or zero for all groups")
    regimes = np.asarray(source["episode_hidden_rotation_degrees"])
    values = np.unique(regimes)
    rng = np.random.default_rng(seed)
    base, remainder = divmod(max_groups, len(values))
    selected = []
    for rank, value in enumerate(values):
        ids = np.flatnonzero(regimes == value)
        take = base + int(rank < remainder)
        if take > len(ids):
            raise RuntimeError(
                f"cannot draw {take} groups from regime {value} with {len(ids)} groups"
            )
        selected.extend(rng.permutation(ids)[:take].tolist())
    selected = np.asarray(sorted(selected), dtype=np.int64)
    subset_source = {
        key: np.asarray(value)[selected]
        if np.asarray(value).ndim > 0 and len(np.asarray(value)) == total
        else value
        for key, value in source.items()
    }
    return (
        contexts[selected],
        successes[selected],
        scores[selected],
        utility[selected],
        subset_source,
    )


def comparisons(labels: np.ndarray, ids: np.ndarray):
    state_ids = []
    winners = []
    losers = []
    group_ids = []
    n_groups = 0
    for idx in ids:
        pairs = [
            (hi, lo)
            for hi in range(labels.shape[1])
            for lo in range(labels.shape[1])
            if labels[idx, hi] > labels[idx, lo]
        ]
        if pairs:
            for winner, loser in pairs:
                state_ids.append(int(idx))
                winners.append(winner)
                losers.append(loser)
                group_ids.append(n_groups)
            n_groups += 1
    return {
        "state": torch.as_tensor(state_ids, dtype=torch.long),
        "winner": torch.as_tensor(winners, dtype=torch.long),
        "loser": torch.as_tensor(losers, dtype=torch.long),
        "group": torch.as_tensor(group_ids, dtype=torch.long),
        "n_groups": n_groups,
    }


def best_action_targets(labels: np.ndarray, ids: np.ndarray):
    """Return the measured best-candidate set for each informative group.

    Tied maxima remain a set-valued target instead of being resolved using
    candidate order.  The imitation loss accepts the closest member of that
    set, so it never manufactures a preference absent from measured outcomes.
    """
    state_ids = []
    target_masks = []
    tied_best_groups = 0
    uninformative_groups = 0
    for idx in ids:
        row = labels[idx]
        if int(row.max()) == int(row.min()):
            uninformative_groups += 1
            continue
        winners = np.flatnonzero(row == row.max())
        if len(winners) != 1:
            tied_best_groups += 1
        state_ids.append(int(idx))
        mask = np.zeros(labels.shape[1], dtype=bool)
        mask[winners] = True
        target_masks.append(mask)
    return {
        "state": torch.as_tensor(state_ids, dtype=torch.long),
        "target_mask": torch.as_tensor(np.asarray(target_masks), dtype=torch.bool),
        "n_groups": len(state_ids),
        "tied_best_groups": tied_best_groups,
        "uninformative_groups": uninformative_groups,
    }


def objective(
    model,
    x,
    groups,
    angles,
    temperature,
    anchor_weight,
    nominal_x=None,
    nominal_anchor_weight=0.0,
):
    predictions = model(x)
    state_predictions = predictions[groups["state"]]
    score_w = -0.5 * (
        (state_predictions - angles[groups["winner"]]) / temperature
    ).square()
    score_l = -0.5 * (
        (state_predictions - angles[groups["loser"]]) / temperature
    ).square()
    pair_losses = F.softplus(-(score_w - score_l))
    group_sums = torch.zeros(
        groups["n_groups"], dtype=pair_losses.dtype, device=pair_losses.device
    ).scatter_add(0, groups["group"], pair_losses)
    group_counts = torch.zeros_like(group_sums).scatter_add(
        0, groups["group"], torch.ones_like(pair_losses)
    )
    ranking = (group_sums / group_counts).mean()
    loss = ranking + anchor_weight * (
        predictions / model.angle_limit
    ).square().mean()
    if nominal_x is not None and len(nominal_x):
        nominal_prediction = model(nominal_x)
        loss = loss + nominal_anchor_weight * (
            nominal_prediction / model.angle_limit
        ).square().mean()
    return loss


def imitation_objective(
    model,
    x,
    groups,
    angles,
    temperature,
    anchor_weight,
    nominal_x=None,
    nominal_anchor_weight=0.0,
):
    """Directly regress to each group's uniquely best measured correction."""
    predictions = model(x)
    selected = predictions[groups["state"]]
    candidate_targets = angles[None, :].expand(len(selected), -1)
    # The pairwise arm uses the same temperature as its action-distance scale.
    # Normalizing by it gives the imitation arm a dimensionless, robust loss
    # without introducing a separately tuned target scale.
    candidate_losses = F.smooth_l1_loss(
        selected[:, None].expand_as(candidate_targets) / temperature,
        candidate_targets / temperature,
        reduction="none",
    )
    candidate_losses = candidate_losses.masked_fill(
        ~groups["target_mask"], float("inf")
    )
    imitation = candidate_losses.min(dim=1).values.mean()
    loss = imitation + anchor_weight * (
        predictions / model.angle_limit
    ).square().mean()
    if nominal_x is not None and len(nominal_x):
        nominal_prediction = model(nominal_x)
        loss = loss + nominal_anchor_weight * (
            nominal_prediction / model.angle_limit
        ).square().mean()
    return loss


@torch.inference_mode()
def pair_accuracy(model, x, groups, angles):
    prediction = model(x)
    state_predictions = prediction[groups["state"]]
    dw = (state_predictions - angles[groups["winner"]]).square()
    dl = (state_predictions - angles[groups["loser"]]).square()
    return float((dw < dl).float().mean()) if len(dw) else float("nan")


@torch.inference_mode()
def best_action_accuracy(model, x, groups, angles):
    predictions = model(x)[groups["state"]]
    nearest = (predictions[:, None] - angles[None, :]).abs().argmin(dim=1)
    correct = groups["target_mask"].gather(1, nearest[:, None]).squeeze(1)
    return float(correct.float().mean()) if len(nearest) else float("nan")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--collection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--objective", choices=OBJECTIVES, default="pairwise")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--angles", type=int, nargs="+", default=[-45, -30, -15, 0, 15, 30, 45])
    parser.add_argument("--bins", type=int, default=3)
    parser.add_argument(
        "--success-only",
        action="store_true",
        help="construct preferences only from terminal success; ignore dense-score ties",
    )
    parser.add_argument("--epochs", type=int, default=800)
    parser.add_argument("--patience", type=int, default=100)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--temperature", type=float, default=15.0)
    parser.add_argument("--anchor-weight", type=float, default=0.002)
    parser.add_argument(
        "--nominal-anchor-npz",
        type=Path,
        default=None,
        help="disjoint nominal-response rows whose desired correction is zero",
    )
    parser.add_argument("--nominal-anchor-weight", type=float, default=0.0)
    parser.add_argument(
        "--max-groups",
        type=int,
        default=0,
        help="regime-balanced group limit; zero uses the complete collection",
    )
    parser.add_argument("--group-seed", type=int, default=20261030)
    parser.add_argument(
        "--informative-split",
        action="store_true",
        help="place informative groups in both train and validation splits",
    )
    parser.add_argument(
        "--drop-incomplete-groups",
        action="store_true",
        help=(
            "drop response-incomplete groups only when every counterfactual arm "
            "has the identical readiness mask"
        ),
    )
    args = parser.parse_args()

    contexts, successes, scores, utility, source = load_grid(
        args.collection, args.angles, args.drop_incomplete_groups
    )
    if args.success_only:
        utility = successes.copy()
    contexts, successes, scores, utility, source = select_groups(
        contexts,
        successes,
        scores,
        utility,
        source,
        args.max_groups,
        args.group_seed,
    )
    labels = relative_bins(utility, args.bins)
    contexts, labels = transform(contexts, labels, args.variant, args.seed)
    contexts = pusht_response_features(contexts)
    rng = np.random.default_rng(70_000 + args.seed)
    ids = np.arange(len(contexts))
    if args.informative_split:
        informative_ids = ids[
            np.asarray([len(np.unique(row)) > 1 for row in labels], dtype=bool)
        ]
        informative_ids = rng.permutation(informative_ids)
        n_val = max(2, round(0.25 * len(ids)))
        n_val = min(n_val, len(informative_ids) - 8)
        if n_val < 2:
            raise RuntimeError("not enough informative groups for a valid split")
        val_ids = informative_ids[:n_val]
        train_ids = np.setdiff1d(ids, val_ids, assume_unique=True)
    else:
        ids = rng.permutation(ids)
        n_val = max(8, round(0.25 * len(ids)))
        val_ids, train_ids = ids[:n_val], ids[n_val:]
    if args.objective == "pairwise":
        train_groups = comparisons(labels, train_ids)
        val_groups = comparisons(labels, val_ids)
    else:
        train_groups = best_action_targets(labels, train_ids)
        val_groups = best_action_targets(labels, val_ids)
    if train_groups["n_groups"] < 8 or val_groups["n_groups"] < 2:
        raise RuntimeError("insufficient informative groups for adapter training")

    mean = contexts[train_ids].mean(axis=0)
    std = contexts[train_ids].std(axis=0)
    std[std < 1e-5] = 1.0
    x = torch.as_tensor((contexts - mean) / std, dtype=torch.float32)
    nominal_x = None
    nominal_anchor_rows = 0
    if args.nominal_anchor_npz is not None:
        with np.load(args.nominal_anchor_npz, allow_pickle=False) as nominal:
            nominal_contexts = np.asarray(
                nominal["episode_response_contexts"], dtype=np.float32
            )
            nominal_ready = np.asarray(
                nominal["episode_response_context_ready"], dtype=bool
            )
        nominal_contexts = nominal_contexts[nominal_ready]
        if not len(nominal_contexts):
            raise RuntimeError("nominal anchor has no complete response contexts")
        nominal_contexts = pusht_response_features(nominal_contexts)
        nominal_x = torch.as_tensor(
            (nominal_contexts - mean) / std, dtype=torch.float32
        )
        nominal_anchor_rows = len(nominal_x)
    angles = torch.as_tensor(args.angles, dtype=torch.float32)
    torch.manual_seed(args.seed)
    model_config = {
        "context_dim": contexts.shape[1],
        "hidden_dim": 64,
        "angle_limit": 60.0,
    }
    model = PushTResponseAngleNet(**model_config)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    best = {"loss": float("inf"), "epoch": -1, "state": None}
    stale = 0
    for epoch in range(args.epochs):
        model.train()
        optimizer.zero_grad()
        loss_fn = objective if args.objective == "pairwise" else imitation_objective
        loss = loss_fn(
            model, x, train_groups, angles, args.temperature,
            args.anchor_weight, nominal_x, args.nominal_anchor_weight,
        )
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(
                model, x, val_groups, angles, args.temperature,
                args.anchor_weight, nominal_x, args.nominal_anchor_weight,
            ))
        if val_loss < best["loss"] - 1e-6:
            best = {
                "loss": val_loss,
                "epoch": epoch,
                "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            }
            stale = 0
        else:
            stale += 1
        if stale >= args.patience:
            break
    model.load_state_dict(best["state"])
    model.eval()
    accuracy_fn = pair_accuracy if args.objective == "pairwise" else best_action_accuracy
    train_accuracy = accuracy_fn(model, x, train_groups, angles)
    val_accuracy = accuracy_fn(model, x, val_groups, angles)
    informative = int(sum(len(np.unique(row)) > 1 for row in labels))
    metadata = {
        "schema": "doppler.pusht.response_adapter.v1",
        "variant": args.variant,
        "objective": args.objective,
        "seed": args.seed,
        "collection": str(args.collection),
        "angles_degrees": args.angles,
        "source_groups": int(len(contexts)),
        "available_source_groups": int(
            len(contexts) + int(np.asarray(source["dropped_incomplete_groups"])[0])
        ),
        "dropped_incomplete_groups": int(
            np.asarray(source["dropped_incomplete_groups"])[0]
        ),
        "group_subset_seed": args.group_seed,
        "informative_split": args.informative_split,
        "informative_groups": informative,
        "train_groups": train_groups["n_groups"],
        "validation_groups": val_groups["n_groups"],
        "best_epoch": best["epoch"],
        "train_accuracy": train_accuracy,
        "validation_accuracy": val_accuracy,
        "train_pair_accuracy": train_accuracy if args.objective == "pairwise" else None,
        "validation_pair_accuracy": val_accuracy if args.objective == "pairwise" else None,
        "train_best_action_accuracy": (
            train_accuracy if args.objective == "best_action_imitation" else None
        ),
        "validation_best_action_accuracy": (
            val_accuracy if args.objective == "best_action_imitation" else None
        ),
        "train_tied_best_groups": int(train_groups.get("tied_best_groups", 0)),
        "validation_tied_best_groups": int(val_groups.get("tied_best_groups", 0)),
        "training_gate_pass": bool(np.isfinite(val_accuracy)),
        "optimizer": "AdamW",
        "learning_rate": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "temperature": float(args.temperature),
        "anchor_weight": float(args.anchor_weight),
        "bins": int(args.bins),
        "input_contract": "observable command-displacement prefix only",
        "feature_transform": "response_geometry_v1",
        "label_contract": (
            (
                "same-start terminal-success ordering only"
                if args.success_only
                else "same-start relative outcome bins"
            )
            if args.objective == "pairwise"
            else "set of best corrections from same-start relative outcome bins"
        ),
        "success_only": bool(args.success_only),
        "nominal_anchor_rows": int(nominal_anchor_rows),
        "nominal_anchor_weight": float(args.nominal_anchor_weight),
        "nominal_anchor_source": (
            str(args.nominal_anchor_npz) if args.nominal_anchor_npz else None
        ),
    }
    payload = {
        "model_config": model_config,
        "state_dict": model.state_dict(),
        "context_mean": torch.as_tensor(mean),
        "context_std": torch.as_tensor(std),
        "metadata_json": json.dumps(metadata),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output)
    args.output.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
