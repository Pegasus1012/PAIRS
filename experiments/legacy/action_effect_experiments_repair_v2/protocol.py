"""Dependency-light protocol and statistics; never infer results from missing files."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ["pusht_heterogeneous_closed_loop_20261030_v1",
           "pusht_independent_repeat_seed31001", "pusht_independent_repeat_seed31002"]
SEEDS = [20261030, 31001, 31002]
ANGLES = [-45, -30, -15, 0, 15, 30, 45]


def arm(angle):
    return f"comp_{'m' if angle < 0 else 'p'}{abs(angle):02d}"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def ranking_metrics(predicted_utility, measured_utility):
    """Return per-start metrics. Positive utility always means preferred.

    Tied predicted scores count as half an ordering error. Uninformative
    measured groups have NaN ordering error, not an artificial zero.
    Selection regret uses all groups, including ties (zero regret).
    """
    pred, truth = map(lambda x: np.asarray(x, dtype=float),
                      (predicted_utility, measured_utility))
    if pred.shape != truth.shape or pred.ndim != 2 or not np.isfinite(pred).all() or not np.isfinite(truth).all():
        raise ValueError("finite aligned [start, candidate] arrays required")
    errors = np.full(len(pred), np.nan)
    correlations = np.full(len(pred), np.nan)
    def ranks(values):
        order = np.argsort(values, kind='stable')
        result = np.empty(len(values), float)
        for value in np.unique(values):
            positions = np.flatnonzero(values[order] == value)
            result[order[positions]] = positions.mean()
        return result
    for i in range(len(pred)):
        rp, ry = ranks(pred[i]), ranks(truth[i])
        if rp.std() > 0 and ry.std() > 0:
            correlations[i] = np.corrcoef(rp, ry)[0, 1]
        a, b = np.triu_indices(pred.shape[1], 1)
        dp, dy = pred[i, a] - pred[i, b], truth[i, a] - truth[i, b]
        informative = np.abs(dy) > 1e-7
        if informative.any():
            tied = np.abs(dp[informative]) <= 1e-7
            wrong = dp[informative] * dy[informative] < 0
            errors[i] = np.mean(np.where(tied, .5, wrong.astype(float)))
    # Average over all predicted maxima, avoiding candidate-order tie bias.
    top = np.isclose(pred, pred.max(1, keepdims=True), atol=1e-7, rtol=0)
    selected = (top * truth).sum(1) / top.sum(1)
    return {"ordering_error": errors, "selection_regret": truth.max(1) - selected,
            "spearman": correlations}


def bootstrap_mean_ci(values, seed=20261106, repetitions=2000):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return {"n": 0, "mean": None, "ci95": None}
    rng = np.random.default_rng(seed)
    draws = values[rng.integers(len(values), size=(repetitions, len(values)))].mean(1)
    return {"n": len(values), "mean": float(values.mean()),
            "ci95": np.quantile(draws, [.025, .975]).tolist()}


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)
