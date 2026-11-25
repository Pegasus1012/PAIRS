#!/usr/bin/env python3
"""Train the same PushT action adapter from factual bandit feedback only.

Each input row is one unique deployment start, one independently explored
compensation, and its observed terminal utility.  No state is replayed under a
second action and no relative/counterfactual label is constructed.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from stable_worldmodel.doppler import PushTResponseAngleNet, pusht_response_features


DEFAULT_ANGLES = (-45, -30, -15, 0, 15, 30, 45)


def load_factual(path: Path, angles: list[int], max_missing_fraction: float):
    with np.load(path, allow_pickle=False) as loaded:
        required = {
            "selection_indices",
            "episode_response_contexts",
            "episode_response_context_ready",
            "episode_command_compensation_degrees",
            "episode_successes",
            "episode_scores",
        }
        missing = required.difference(loaded.files)
        if missing:
            raise KeyError(f"factual collection missing fields: {sorted(missing)}")
        data = {key: np.asarray(loaded[key]) for key in loaded.files}
    indices = np.asarray(data["selection_indices"], dtype=np.int64)
    if len(indices) != len(np.unique(indices)):
        raise RuntimeError("factual baseline requires one unique start per rollout")
    ready = np.asarray(data["episode_response_context_ready"], dtype=bool)
    missing = int((~ready).sum())
    missing_fraction = missing / max(len(ready), 1)
    if missing_fraction > max_missing_fraction:
        raise RuntimeError(
            "too many factual rollouts lack the observable response prefix: "
            f"missing={missing}/{len(ready)} fraction={missing_fraction:.6f} "
            f"limit={max_missing_fraction:.6f}"
        )
    actions = np.asarray(
        data["episode_command_compensation_degrees"], dtype=np.float32
    )[ready]
    support = np.asarray(angles, dtype=np.float32)
    matches = np.isclose(actions[:, None], support[None, :], atol=1e-6, rtol=0)
    if not matches.any(axis=1).all() or not (matches.sum(axis=1) == 1).all():
        raise RuntimeError("factual actions do not lie on the declared support")
    action_ids = matches.argmax(axis=1).astype(np.int64)
    contexts = pusht_response_features(
        np.asarray(data["episode_response_contexts"], dtype=np.float32)[ready]
    )
    successes = np.asarray(data["episode_successes"], dtype=np.float32)[ready]
    scores = np.asarray(data["episode_scores"], dtype=np.float32)[ready]
    utility = successes * 2.0 + scores
    audit = {
        "interaction_rollouts": int(len(ready)),
        "usable_response_rollouts": int(ready.sum()),
        "missing_response_rollouts": missing,
        "missing_response_fraction": float(missing_fraction),
    }
    return data, contexts, action_ids, utility, audit


def bandit_objective(
    model,
    x,
    action_ids,
    utility,
    angles,
    reward_baseline,
    temperature,
    anchor_weight,
):
    prediction = model(x)
    logits = -0.5 * ((prediction[:, None] - angles[None, :]) / temperature).square()
    log_prob = torch.log_softmax(logits, dim=1)
    chosen = log_prob[torch.arange(len(action_ids)), action_ids]
    advantage = utility - reward_baseline
    reinforce = -(advantage.detach() * chosen).mean()
    anchor = anchor_weight * (prediction / model.angle_limit).square().mean()
    return reinforce + anchor


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--collection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--angles", type=int, nargs="+", default=list(DEFAULT_ANGLES))
    parser.add_argument("--epochs", type=int, default=800)
    parser.add_argument("--patience", type=int, default=100)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--temperature", type=float, default=15.0)
    parser.add_argument("--anchor-weight", type=float, default=0.002)
    parser.add_argument("--max-missing-response-fraction", type=float, default=0.02)
    args = parser.parse_args()

    source, contexts, action_ids, utility, audit = load_factual(
        args.collection, args.angles, args.max_missing_response_fraction
    )
    rng = np.random.default_rng(90_000 + args.seed)
    ids = rng.permutation(len(contexts))
    n_val = max(8, round(0.25 * len(ids)))
    val_ids, train_ids = ids[:n_val], ids[n_val:]
    support = set(range(len(args.angles)))
    if set(action_ids[train_ids]) != support or set(action_ids[val_ids]) != support:
        raise RuntimeError("train/validation split does not cover every explored action")

    mean = contexts[train_ids].mean(axis=0)
    std = contexts[train_ids].std(axis=0)
    std[std < 1e-5] = 1.0
    x = torch.as_tensor((contexts - mean) / std, dtype=torch.float32)
    actions_t = torch.as_tensor(action_ids, dtype=torch.long)
    utility_t = torch.as_tensor(utility, dtype=torch.float32)
    angles_t = torch.as_tensor(args.angles, dtype=torch.float32)
    reward_baseline = utility_t[train_ids].mean()

    torch.manual_seed(args.seed)
    model_config = {
        "context_dim": int(contexts.shape[1]),
        "hidden_dim": 64,
        "angle_limit": 60.0,
    }
    model = PushTResponseAngleNet(**model_config)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    best = {"loss": math.inf, "epoch": -1, "state": None}
    stale = 0
    for epoch in range(args.epochs):
        model.train()
        optimizer.zero_grad()
        objective = bandit_objective(
            model,
            x[train_ids],
            actions_t[train_ids],
            utility_t[train_ids],
            angles_t,
            reward_baseline,
            args.temperature,
            args.anchor_weight,
        )
        objective.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            validation = float(
                bandit_objective(
                    model,
                    x[val_ids],
                    actions_t[val_ids],
                    utility_t[val_ids],
                    angles_t,
                    reward_baseline,
                    args.temperature,
                    args.anchor_weight,
                )
            )
        if validation < best["loss"] - 1e-6:
            best = {
                "loss": validation,
                "epoch": epoch,
                "state": {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                },
            }
            stale = 0
        else:
            stale += 1
        if stale >= args.patience:
            break
    if best["state"] is None or not np.isfinite(best["loss"]):
        raise RuntimeError("factual adapter optimization did not produce a finite model")
    model.load_state_dict(best["state"])

    counts = {
        str(angle): int((np.asarray(action_ids) == i).sum())
        for i, angle in enumerate(args.angles)
    }
    metadata = {
        "schema": "doppler.pusht.factual_bandit_adapter.v1",
        "variant": "factual_online_update",
        "seed": args.seed,
        "collection": str(args.collection.resolve()),
        "source_rollouts": audit["interaction_rollouts"],
        "usable_response_rollouts": audit["usable_response_rollouts"],
        "missing_response_rollouts": audit["missing_response_rollouts"],
        "missing_response_fraction": audit["missing_response_fraction"],
        "unique_source_starts": int(len(np.unique(source["selection_indices"]))),
        "action_counts": counts,
        "train_rollouts": int(len(train_ids)),
        "validation_rollouts": int(len(val_ids)),
        "best_epoch": int(best["epoch"]),
        "validation_bandit_loss": float(best["loss"]),
        "training_gate_pass": True,
        "input_contract": "observable command-displacement prefix only",
        "feature_transform": "response_geometry_v1",
        "label_contract": (
            "one unique start, one explored action, one observed outcome; "
            "no same-state counterfactual or relative label"
        ),
        "objective": "uniform-exploration off-policy REINFORCE with global baseline",
        "interaction_budget_definition": "one environment episode per source row",
    }
    payload = {
        "model_config": model_config,
        "state_dict": model.state_dict(),
        "context_mean": mean.astype(np.float32),
        "context_std": std.astype(np.float32),
        "metadata_json": json.dumps(metadata),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output)
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
