"""Validated public inputs and structured routing results."""

from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

Text = Annotated[str, Field(strict=True, min_length=1, pattern=r"\S")]
Score = Annotated[float, Field(strict=True, ge=0, le=1, allow_inf_nan=False)]
Amount = Annotated[float, Field(strict=True, ge=0, allow_inf_nan=False)]
Count = Annotated[int, Field(strict=True, ge=0)]
PositiveCount = Annotated[int, Field(strict=True, gt=0)]
CostUnit = Annotated[str, Field(strict=True, pattern=r"^(index|[A-Z]{3})$")]
ConfidenceType = Literal["empirical_success_rate", "classification_validation_rate"]
DecisionBasis = Literal["heuristic", "calibrated"]


class Schema(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class ModelProfile(Schema):
    id: Text
    provider: Text
    display_name: Text | None = None
    reasoning_level: Text | None = None
    reasoning_capacity: Score | None = None
    context_window: PositiveCount | None = None
    max_output_tokens: PositiveCount | None = None
    supported_modalities: frozenset[Text] = frozenset({"text"})
    supported_tools: frozenset[Text] = frozenset()
    capability_score: Score | None = None
    domain_capabilities: dict[Text, Score] = Field(default_factory=dict)
    input_price_per_million_tokens: Amount | None = None
    output_price_per_million_tokens: Amount | None = None
    cached_input_price_per_million_tokens: Amount | None = None
    currency: Annotated[str, Field(strict=True, pattern=r"^[A-Z]{3}$")] = "USD"
    cost_index: Amount | None = None
    estimated_latency_ms: Amount | None = None
    estimated_reasoning_tokens: Count = 0
    availability: Annotated[bool, Field(strict=True)] = True
    metadata: dict[Text, JsonValue] = Field(default_factory=dict)
    calibration_revision: Text | None = None


class ExecutionContext(Schema):
    """Caller-supplied execution facts and mandatory requirements."""

    required_modalities: frozenset[Text] = frozenset()
    required_tools: frozenset[Text] = frozenset()
    context_tokens: Count = 0
    cached_input_tokens: Count = 0
    input_tokens: Count | None = None
    output_tokens: PositiveCount | None = None
    minimum_reasoning_capacity: Score | None = None
    operational_risk: Score | None = None


class TaskClassification(Schema):
    domains: Annotated[tuple[Text, ...], Field(min_length=1)]
    task_types: Annotated[tuple[Text, ...], Field(min_length=1)]
    logical_complexity: Score
    reasoning_depth: Score
    ambiguity: Score
    context_requirements: Score
    architectural_complexity: Score
    execution_scope: Score
    operational_risk: Score
    verification_requirements: Score
    required_modalities: frozenset[Text] = frozenset({"text"})
    required_tools: frozenset[Text] = frozenset()
    estimated_output_tokens: PositiveCount
    signals: tuple[Text, ...] = ()


class CostQuote(Schema):
    amount: Amount
    unit: CostUnit


class ClassificationResult(Schema):
    task: TaskClassification
    backend: Text
    overhead: CostQuote | None = None
    overhead_unknown: bool = False
    confidence: Score | None = None
    confidence_type: Literal["classification_validation_rate"] | None = None
    warnings: tuple[str, ...] = ()

    @model_validator(mode="after")
    def consistent_estimates(self) -> Self:
        if (self.confidence is None) != (self.confidence_type is None):
            raise ValueError("classification confidence and confidence_type must be paired")
        if self.overhead is not None and self.overhead_unknown:
            raise ValueError("classification overhead cannot be both known and unknown")
        return self


class CostEstimate(Schema):
    execution_cost: Amount | None = None
    routing_cost: Amount | None = None
    recovery_cost: Amount | None = None
    total_cost: Amount | None = None
    unit: CostUnit | None = None
    input_tokens: Count
    output_tokens: Count
    cached_input_tokens: Count
    reasoning_tokens: Count
    token_estimation: Text
    warnings: tuple[str, ...] = ()


class Candidate(Schema):
    model_id: Text
    provider: Text
    reasoning_level: Text | None = None
    suitability_score: Score
    success_probability: Score | None = None
    calibration_samples: Count = 0
    calibration_version: Text | None = None
    success_probability_lower_bound: Score | None = None
    estimated_latency_ms: Amount | None = None
    cost: CostEstimate


class RejectedCandidate(Schema):
    model_id: Text
    provider: Text
    reasons: tuple[Text, ...]


class RoutingDecision(Schema):
    decision_id: Text
    model_id: Text
    provider: Text
    reasoning_level: Text | None
    strategy: Text
    task_classification: TaskClassification
    complexity_score: Score
    suitability_score: Score
    estimated_cost: Amount | None
    cost_unit: CostUnit | None
    estimated_latency_ms: Amount | None
    confidence: Score | None
    confidence_type: ConfidenceType | None
    decision_basis: DecisionBasis
    reason: Text
    fallback_model_id: Text | None
    ranked_candidates: tuple[Candidate, ...]
    rejected_candidates: tuple[RejectedCandidate, ...]
    warnings: tuple[str, ...]
    classifier_backend: Text
    routing_latency_ms: Amount
    classification_latency_ms: Amount
    classification_cost: CostQuote | None = None
    classification_overhead_unknown: bool = False
    execution_context: ExecutionContext = Field(default_factory=ExecutionContext)
    attempt: PositiveCount = 1
    prior_model_ids: tuple[Text, ...] = ()

    def to_dict(self) -> dict[str, JsonValue]:
        from typing import cast

        return cast(dict[str, JsonValue], self.model_dump(mode="json"))

    def to_json(self, *, indent: int | None = None) -> str:
        return self.model_dump_json(indent=indent)
