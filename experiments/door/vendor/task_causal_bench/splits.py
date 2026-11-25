"""Checked-in seed split loading and test-partition protection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from .protocol import SeedSplit


@dataclass(frozen=True)
class FrozenSeedSplit:
    benchmark_id: str
    namespace: str
    split: SeedSplit
    test_status: str


def _expand(bounds) -> tuple[int, ...]:
    if not isinstance(bounds, list) or len(bounds) != 2:
        raise ValueError("seed bounds must be a two-element list")
    start, stop = (int(value) for value in bounds)
    if stop < start:
        raise ValueError("seed range stop must be >= start")
    return tuple(range(start, stop + 1))


def load_frozen_split(path: str | Path) -> FrozenSeedSplit:
    path = Path(path)
    raw = yaml.safe_load(path.read_text())
    split = SeedSplit(
        calibration=_expand(raw["calibration"]),
        validation=_expand(raw["validation"]),
        test=_expand(raw["test"]),
    )
    expected = SeedSplit.deterministic(
        raw["namespace"],
        calibration=len(split.calibration),
        validation=len(split.validation),
        test=len(split.test),
    )
    if split != expected:
        raise ValueError("checked-in seed ranges do not match deterministic split")
    status = str(raw["test_status"])
    if status not in {"embargoed", "released"}:
        raise ValueError("test_status must be embargoed or released")
    return FrozenSeedSplit(
        benchmark_id=str(raw["benchmark_id"]),
        namespace=str(raw["namespace"]),
        split=split,
        test_status=status,
    )


def calibration_seeds(path: str | Path, count: int | None = None) -> tuple[int, ...]:
    seeds = load_frozen_split(path).split.calibration
    if count is None:
        return seeds
    if count <= 0 or count > len(seeds):
        raise ValueError("calibration count is outside the frozen partition")
    return seeds[:count]


def formal_test_seeds(path: str | Path) -> tuple[int, ...]:
    frozen = load_frozen_split(path)
    if frozen.test_status != "released":
        raise RuntimeError("formal test partition is embargoed until benchmark freeze")
    return frozen.split.test
