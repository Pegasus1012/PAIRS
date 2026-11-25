"""Shared baseline--oracle qualification for all benchmark platforms.

Capacity calibration is deliberately separate from method training.  A task is
eligible only when an unconditioned controller leaves meaningful headroom and
the *same controller family* with privileged mechanism information can recover
reliable task success.  This prevents selecting tasks that are merely hard, or
tasks for which the hidden mechanism cannot change a useful decision.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Iterable


@dataclass(frozen=True)
class CapacityThresholds:
    min_baseline_success: float = 0.10
    max_baseline_success: float = 0.70
    min_oracle_success: float = 0.80
    min_oracle_regime_success: float = 0.70
    min_oracle_gap: float = 0.15
    min_episodes: int = 64

    def __post_init__(self) -> None:
        rates = (
            self.min_baseline_success,
            self.max_baseline_success,
            self.min_oracle_success,
            self.min_oracle_regime_success,
            self.min_oracle_gap,
        )
        if any(value < 0.0 or value > 1.0 for value in rates):
            raise ValueError("capacity rate thresholds must lie in [0, 1]")
        if self.min_baseline_success > self.max_baseline_success:
            raise ValueError("baseline success interval is empty")
        if self.min_episodes < 1:
            raise ValueError("min_episodes must be positive")


REQUIRED_METRICS = (
    "baseline_success",
    "oracle_success",
    "oracle_regime_0_success",
    "oracle_regime_1_success",
    "episodes",
    "oracle_uses_mechanism",
    "same_controller_family",
    "equal_action_budget",
)


def qualify_capacity_row(
    row: dict[str, Any], thresholds: CapacityThresholds | None = None
) -> dict[str, Any]:
    """Return an auditable gate decision for one mechanism setting."""

    thresholds = thresholds or CapacityThresholds()
    missing = [key for key in REQUIRED_METRICS if row.get(key) is None]
    if missing:
        raise ValueError(f"capacity row missing metrics: {missing}")
    baseline = float(row["baseline_success"])
    oracle = float(row["oracle_success"])
    oracle_regimes = (
        float(row["oracle_regime_0_success"]),
        float(row["oracle_regime_1_success"]),
    )
    episodes = int(row["episodes"])
    for name, value in (
        ("baseline_success", baseline),
        ("oracle_success", oracle),
        ("oracle_regime_0_success", oracle_regimes[0]),
        ("oracle_regime_1_success", oracle_regimes[1]),
    ):
        if value < 0.0 or value > 1.0:
            raise ValueError(f"{name} must lie in [0, 1]")
    gap = oracle - baseline
    gates = {
        "enough_episodes": episodes >= thresholds.min_episodes,
        "baseline_has_headroom": (
            thresholds.min_baseline_success
            <= baseline
            <= thresholds.max_baseline_success
        ),
        "oracle_reliable": oracle >= thresholds.min_oracle_success,
        "oracle_reliable_in_both_regimes": (
            min(oracle_regimes) >= thresholds.min_oracle_regime_success
        ),
        "mechanism_information_has_value": gap >= thresholds.min_oracle_gap,
        "oracle_actually_uses_mechanism": bool(row["oracle_uses_mechanism"]),
        "same_controller_family": bool(row["same_controller_family"]),
        "equal_action_budget": bool(row["equal_action_budget"]),
    }
    result = dict(row)
    result.update(
        {
            "oracle_gap": gap,
            "gates": gates,
            "eligible": all(gates.values()),
        }
    )
    return result


def summarize_capacity_rows(
    *,
    benchmark_id: str,
    rows: Iterable[dict[str, Any]],
    calibration_seed_range: tuple[int, int],
    thresholds: CapacityThresholds | None = None,
) -> dict[str, Any]:
    """Qualify and rank settings without inspecting validation/test seeds."""

    thresholds = thresholds or CapacityThresholds()
    start, stop = (int(value) for value in calibration_seed_range)
    if start > stop:
        raise ValueError("invalid calibration seed range")
    qualified = [qualify_capacity_row(row, thresholds) for row in rows]
    eligible = sorted(
        (row for row in qualified if row["eligible"]),
        key=lambda row: (row["oracle_gap"], row["oracle_success"]),
        reverse=True,
    )
    return {
        "schema_version": 1,
        "scope": "calibration_only",
        "benchmark_id": benchmark_id,
        "calibration_seed_range": [start, stop],
        "thresholds": asdict(thresholds),
        "settings": qualified,
        "eligible_count": len(eligible),
        "recommended": eligible[0] if eligible else None,
        "capacity_gate_passed": bool(eligible),
    }
