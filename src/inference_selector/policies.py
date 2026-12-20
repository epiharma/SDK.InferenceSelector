from typing import Self

from pydantic import Field, model_validator

from .schemas import Amount, CostUnit, PositiveCount, Schema, Score, Text

BUILTIN_STRATEGIES = frozenset(
    {"best_value", "lowest_cost", "max_quality", "lowest_latency", "balanced", "adaptive"}
)


class ComplexityWeights(Schema):
    logical_complexity: Amount = 0.30
    reasoning_depth: Amount = 0.24
    ambiguity: Amount = 0.10
    context_requirements: Amount = 0.07
    architectural_complexity: Amount = 0.13
    execution_scope: Amount = 0.08
    verification_requirements: Amount = 0.08

    @model_validator(mode="after")
    def nonzero(self) -> Self:
        if not any(self.model_dump().values()):
            raise ValueError("at least one complexity weight must be positive")
        return self


class RoutingPolicy(Schema):
    strategy: Text = "best_value"
    allowed_providers: frozenset[Text] | None = None
    cost_unit: CostUnit | None = None
    max_budget: Amount | None = None
    recovery_cost: Amount | None = None
    minimum_suitability: Score = 0.50
    minimum_success_probability: Score = 0.75
    risk_suitability_increase: Score = 0.14
    risk_probability_increase: Score = 0.12
    domain_weight: Score = 0.25
    reasoning_weight: Score = 0.20
    requirement_weight: Score = 0.80
    minimum_reasoning_capacity: Score | None = None
    require_known_limits: bool = False
    latency_penalty_per_second: Amount = 0
    unknown_latency_ms: Amount = 10_000
    balanced_cost_weight: Amount = 0.45
    balanced_quality_weight: Amount = 0.40
    balanced_latency_weight: Amount = 0.15
    adaptive_risk_threshold: Score = 0.60
    calibration_min_samples: PositiveCount = 30
    complexity_weights: ComplexityWeights = Field(default_factory=ComplexityWeights)

    @model_validator(mode="after")
    def validate_policy(self) -> Self:
        if self.cost_unit is None and (
            self.max_budget is not None
            or self.recovery_cost is not None
            or self.latency_penalty_per_second
        ):
            raise ValueError("budget, recovery cost and latency penalties require a cost_unit")
        if not any(
            (self.balanced_cost_weight, self.balanced_quality_weight, self.balanced_latency_weight)
        ):
            raise ValueError("at least one balanced weight must be positive")
        return self
