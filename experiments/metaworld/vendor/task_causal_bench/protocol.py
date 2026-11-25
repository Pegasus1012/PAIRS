"""Immutable benchmark metadata and calibration/test seed separation."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from typing import Sequence


@dataclass(frozen=True)
class BenchmarkSpec:
    benchmark_id: str
    upstream_task_id: str
    platform: str
    mechanism_name: str
    mechanism_values: tuple[float, ...]
    nuisance_name: str | None
    max_episode_steps: int
    protocol_version: int = 1

    def __post_init__(self):
        if not self.benchmark_id or not self.upstream_task_id:
            raise ValueError("benchmark and upstream task ids are required")
        if len(self.mechanism_values) < 2:
            raise ValueError("at least two mechanism values are required")
        if len(set(self.mechanism_values)) != len(self.mechanism_values):
            raise ValueError("mechanism values must be distinct")
        if any(value <= 0 for value in self.mechanism_values):
            raise ValueError("mechanism values must be positive")
        if self.max_episode_steps < 2:
            raise ValueError("max_episode_steps must exceed one")


@dataclass(frozen=True)
class SeedSplit:
    calibration: tuple[int, ...]
    validation: tuple[int, ...]
    test: tuple[int, ...]

    def __post_init__(self):
        groups = [set(self.calibration), set(self.validation), set(self.test)]
        if any(not group for group in groups):
            raise ValueError("every seed partition must be non-empty")
        if groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2]:
            raise ValueError("seed partitions must be disjoint")

    @classmethod
    def deterministic(
        cls, namespace: str, *, calibration=100, validation=50, test=200
    ) -> "SeedSplit":
        if min(calibration, validation, test) <= 0:
            raise ValueError("partition sizes must be positive")
        digest = sha256(namespace.encode("utf-8")).digest()
        offset = int.from_bytes(digest[:4], "little") % 1_000_000
        sequence = tuple(range(offset, offset + calibration + validation + test))
        return cls(
            sequence[:calibration],
            sequence[calibration : calibration + validation],
            sequence[calibration + validation :],
        )

    def assert_not_test(self, seeds: Sequence[int]):
        leaked = set(int(seed) for seed in seeds) & set(self.test)
        if leaked:
            raise ValueError(f"formal test seeds used during calibration: {sorted(leaked)}")
