from collections.abc import Sequence
from typing import Annotated, Protocol

from pydantic import Field

from ..schemas import Amount, CostUnit, Schema, Score, Text


class DecisionRecord(Schema):
    decision_id: Text
    profile_key: Text
    model_id: Text
    provider: Text
    category: tuple[Text, ...]
    classifier_backend: Text
    estimated_execution_cost: Amount | None
    cost_unit: CostUnit | None
    estimated_latency_ms: Amount | None


class ExecutionFeedback(Schema):
    success: Annotated[bool, Field(strict=True)]
    actual_cost: Amount | None = None
    cost_unit: CostUnit | None = None
    latency_ms: Amount | None = None
    quality_score: Score | None = None


class Outcome(Schema):
    decision: DecisionRecord
    feedback: ExecutionFeedback


class FeedbackStore(Protocol):
    def record_decision(self, decision: DecisionRecord) -> None: ...

    def record_feedback(self, decision_id: str, feedback: ExecutionFeedback) -> None: ...

    def outcomes(
        self,
        *,
        profile_key: str | None = None,
        category: tuple[str, ...] | None = None,
        classifier_backend: str | None = None,
    ) -> Sequence[Outcome]: ...


def validated_feedback(decision: DecisionRecord, feedback: ExecutionFeedback) -> ExecutionFeedback:
    if feedback.actual_cost is None:
        if feedback.cost_unit is not None:
            raise ValueError("Feedback cost_unit requires actual_cost")
        return feedback
    unit = feedback.cost_unit or decision.cost_unit
    if unit is None:
        raise ValueError("Provide the unit for actual_cost")
    if decision.cost_unit is not None and unit != decision.cost_unit:
        raise ValueError("Feedback cost_unit does not match the decision cost_unit")
    return feedback.model_copy(update={"cost_unit": unit})
