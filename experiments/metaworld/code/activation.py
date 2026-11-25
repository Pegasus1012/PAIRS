"""Nominal-only split-conformal gate for deciding whether to use an adapter.

The gate consumes only nominal calibration contexts.  It does not accept task
outcomes, shift labels, hidden simulator parameters, or method-specific inputs.
Its score is a regularized Mahalanobis distance in train-standardized context
space.  The finite-sample calibration p-value uses >= ties, which is
conservative.  This controls rejection frequency under exchangeability of
nominal calibration and future nominal contexts; it is not a guarantee of task
success or a safety guarantee under shifted contexts.
"""
from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np

MODEL_VERSION = "nominal_split_conformal_mahalanobis_v1"
SHRINKAGE = 0.10
RIDGE = 1e-8


def _matrix(values: Any, name: str) -> np.ndarray:
    """Require finite 2-D numeric context data; never silently reshape it."""
    try:
        arr = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite numeric matrix") from exc
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 1:
        raise ValueError(f"{name} must have shape (n>=2, d>=1)")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains nonfinite values")
    return arr


def _score(z: np.ndarray, precision: np.ndarray) -> np.ndarray:
    return np.maximum(np.einsum("...i,ij,...j->...", z, precision, z), 0.0)


def fit_gate(train_contexts: Any, cal_contexts: Any, alpha: float = 0.05) -> dict:
    """Fit a fixed nominal-only anomaly gate.

    Args:
        train_contexts: independent nominal contexts used for scaling and
            covariance estimation, shape (n_train, d).
        cal_contexts: disjoint nominal contexts used only for conformal
            calibration, shape (n_cal, d).
        alpha: nominal false-rejection target for the conformal test. With 64
            calibration samples the attainable p-values are multiples of 1/65.

    Returns:
        A JSON-serializable dictionary. Callers should preserve it verbatim
        alongside the training/calibration split manifest.
    """
    train = _matrix(train_contexts, "train_contexts")
    cal = _matrix(cal_contexts, "cal_contexts")
    if train.shape[1] != cal.shape[1]:
        raise ValueError("train_contexts and cal_contexts dimensions differ")
    if not isinstance(alpha, (int, float)) or not math.isfinite(float(alpha)):
        raise ValueError("alpha must be finite")
    alpha = float(alpha)
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be strictly between 0 and 1")

    # Center and scale from nominal fit contexts only. A constant coordinate
    # gets unit scale so it remains finite; covariance regularization below
    # handles the resulting zero-variance dimension.
    center = train.mean(axis=0)
    scale = train.std(axis=0, ddof=0)
    scale = np.where(scale < 1e-12, 1.0, scale)
    z_train = (train - center) / scale
    z_cal = (cal - center) / scale

    covariance = np.atleast_2d(np.cov(z_train, rowvar=False, ddof=1))
    d = train.shape[1]
    # Fixed identity shrinkage makes the inverse stable for d near n and
    # constant/collinear coordinates; the tiny ridge protects roundoff.
    covariance = (1.0 - SHRINKAGE) * covariance + SHRINKAGE * np.eye(d)
    covariance = covariance + RIDGE * np.eye(d)
    try:
        precision = np.linalg.inv(covariance)
    except np.linalg.LinAlgError as exc:
        raise ValueError("regularized nominal covariance is not invertible") from exc
    calibration_scores = _score(z_cal, precision)

    # Split-conformal upper order statistic, 1-indexed rank. This is the
    # conventional finite-sample quantile; decisions below use the equivalent
    # conservative rank p-value, including ties with >=.
    n_cal = int(cal.shape[0])
    rank = min(n_cal, int(math.ceil((n_cal + 1) * (1.0 - alpha))))
    threshold = float(np.sort(calibration_scores)[rank - 1])
    model = {
        "version": MODEL_VERSION,
        "score": "squared_mahalanobis_train_standardized",
        "alpha": alpha,
        "dimension": int(d),
        "n_train": int(train.shape[0]),
        "n_calibration": n_cal,
        "shrinkage": SHRINKAGE,
        "ridge": RIDGE,
        "center": center.tolist(),
        "scale": scale.tolist(),
        "precision": precision.tolist(),
        "calibration_scores": calibration_scores.tolist(),
        "conformal_rank_1based": rank,
        "threshold": threshold,
        "tie_rule": "pvalue=(1 + count(calibration_score >= test_score))/(n_calibration + 1); activate iff pvalue > alpha",
        "inputs_used": ["nominal_train_contexts", "nominal_calibration_contexts"],
        "guarantee_scope": "nominal false-rejection control under exchangeability; not task-success safety or shifted-context guarantee",
    }
    # Fail early if a future edit accidentally adds a non-JSON scalar.
    import json
    json.dumps(model, allow_nan=False)
    return model


def gate_decision(context: Any, model: Mapping[str, Any]) -> dict:
    """Return deterministic adapter activation decision for one context.

    The caller should use the same gate model for paired and factual adapters.
    A false decision returns no adapter correction (the frozen action path).
    """
    if not isinstance(model, Mapping) or model.get("version") != MODEL_VERSION:
        raise ValueError("unsupported or malformed activation gate model")
    try:
        d = int(model["dimension"])
        alpha = float(model["alpha"])
        center = np.asarray(model["center"], dtype=np.float64)
        scale = np.asarray(model["scale"], dtype=np.float64)
        precision = np.asarray(model["precision"], dtype=np.float64)
        cal_scores = np.asarray(model["calibration_scores"], dtype=np.float64)
        threshold = float(model["threshold"])
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError("malformed activation gate model") from exc
    if d < 1 or not (0.0 < alpha < 1.0):
        raise ValueError("malformed activation gate dimensions or alpha")
    if center.shape != (d,) or scale.shape != (d,) or precision.shape != (d, d):
        raise ValueError("malformed activation gate parameter dimensions")
    if cal_scores.ndim != 1 or cal_scores.size < 1:
        raise ValueError("malformed activation calibration scores")
    if not all(np.isfinite(a).all() for a in (center, scale, precision, cal_scores)):
        raise ValueError("activation gate model contains nonfinite values")
    if np.any(scale <= 0.0) or not math.isfinite(threshold):
        raise ValueError("activation gate scale or threshold is invalid")
    try:
        x = np.asarray(context, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("context must be a finite numeric vector") from exc
    if x.shape != (d,):
        raise ValueError(f"context must have shape ({d},), got {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError("context contains nonfinite values")
    score = float(_score(((x - center) / scale)[None, :], precision)[0])
    # >= counts ties as at least as anomalous, avoiding anti-conservative
    # randomized tie-breaking. The added one is the test point itself.
    pvalue = float((1 + np.count_nonzero(cal_scores >= score)) / (cal_scores.size + 1))
    return {
        # Activate only when a nominal-context conformal test rejects the
        # nominal calibration distribution; typical contexts stay frozen.
        "activate": bool(pvalue <= alpha),
        "score": score,
        "pvalue": pvalue,
        "threshold": threshold,
    }
