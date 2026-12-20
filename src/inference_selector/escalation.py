from typing import Literal, Self

from pydantic import model_validator

from .schemas import Amount, CostUnit, Count, PositiveCount, Schema, Score

Direction = Literal["escalate", "deescalate"]
Signal = Literal[
    "failed_tests",
    "unexpected_complexity",
    "unsuccessful_attempts",
    "new_dependencies",
    "increased_risk",
    "contradictory_evidence",
    "insufficient_capability",
    "resolved_uncertainty",
    "architecture_complete",
    "mechanical_remaining_work",
    "reduced_verification",
]

ESCALATION_SIGNALS = frozenset(
    {
        "failed_tests",
        "unexpected_complexity",
        "unsuccessful_attempts",
        "new_dependencies",
        "increased_risk",
        "contradictory_evidence",
        "insufficient_capability",
    }
)


class EscalationPolicy(Schema):
    max_attempts: PositiveCount = 3
    max_total_budget: Amount | None = None
    cost_unit: CostUnit | None = None
    minimum_suitability_change: Score = 0.02

    @model_validator(mode="after")
    def validate_budget(self) -> Self:
        if self.max_total_budget is not None and self.cost_unit is None:
            raise ValueError("An escalation budget requires a cost_unit")
        return self


class ReassessmentSignals(Schema):
    signals: tuple[Signal, ...] = ()
    unsuccessful_attempts: Count = 0
    operational_risk: Score | None = None
    spent: Amount | None = None
    direction: Direction | None = None

    def recommended_direction(self) -> Direction | None:
        if self.direction is not None:
            return self.direction
        if (
            self.unsuccessful_attempts
            or self.operational_risk
            or ESCALATION_SIGNALS.intersection(self.signals)
        ):
            return "escalate"
        return "deescalate" if self.signals else None
