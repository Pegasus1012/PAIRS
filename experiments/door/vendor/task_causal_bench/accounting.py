"""Charged simulator-interaction accounting."""

from dataclasses import dataclass


@dataclass
class InteractionLedger:
    primary: int = 0
    candidate: int = 0
    control: int = 0
    evaluation: int = 0

    def charge(self, category: str, transitions: int):
        if category not in {"primary", "candidate", "control", "evaluation"}:
            raise ValueError(f"unknown interaction category: {category}")
        transitions = int(transitions)
        if transitions < 0:
            raise ValueError("cannot charge negative interactions")
        setattr(self, category, getattr(self, category) + transitions)

    @property
    def training(self):
        return self.primary + self.candidate + self.control

    @property
    def total(self):
        return self.training + self.evaluation

    def assert_paired(self):
        if self.candidate != self.control:
            raise RuntimeError(
                "matched branches have unequal cost: "
                f"candidate={self.candidate} control={self.control}"
            )
