from collections.abc import Sequence
from math import inf
from typing import Protocol

from .exceptions import InferenceSelectorError
from .policies import BUILTIN_STRATEGIES, RoutingPolicy
from .schemas import Candidate, TaskClassification

COST_STRATEGIES = frozenset({"best_value", "lowest_cost", "balanced", "adaptive"})


class Optimizer(Protocol):
    def rank(
        self, candidates: Sequence[Candidate], policy: RoutingPolicy, task: TaskClassification
    ) -> Sequence[Candidate]: ...


def _cost(candidate: Candidate, *, include_recovery: bool, execution_only: bool = False) -> float:
    if execution_only:
        value = candidate.cost.execution_cost
    else:
        value = candidate.cost.execution_cost
        if value is not None:
            value += candidate.cost.routing_cost or 0
            if include_recovery:
                value += candidate.cost.recovery_cost or 0
    return value if value is not None else inf


def _latency(candidate: Candidate) -> float:
    return candidate.estimated_latency_ms if candidate.estimated_latency_ms is not None else inf


def _normalize(value: float, maximum: float) -> float:
    if value == inf:
        return 1.0
    return value / maximum if maximum else 0.0


class BuiltinOptimizer:
    def rank(
        self, candidates: Sequence[Candidate], policy: RoutingPolicy, task: TaskClassification
    ) -> Sequence[Candidate]:
        strategy = policy.strategy
        if strategy not in BUILTIN_STRATEGIES:
            raise InferenceSelectorError(f"Unknown strategy: {strategy}")
        if strategy == "adaptive":
            strategy = (
                "max_quality"
                if task.operational_risk >= policy.adaptive_risk_threshold
                else "best_value"
            )
        all_calibrated = all(candidate.success_probability is not None for candidate in candidates)
        costs = [_cost(candidate, include_recovery=all_calibrated) for candidate in candidates]
        max_cost = max((value for value in costs if value < inf), default=0.0)
        max_latency = max(
            (value for item in candidates if (value := _latency(item)) < inf), default=0.0
        )

        def rank_key(candidate: Candidate) -> tuple[tuple[float, ...], str, str]:
            quality = candidate.suitability_score
            if all_calibrated and candidate.success_probability is not None:
                quality = candidate.success_probability
            cost = _cost(
                candidate, include_recovery=all_calibrated, execution_only=strategy == "lowest_cost"
            )
            latency = _latency(candidate)
            metric: tuple[float, ...]
            if strategy == "max_quality":
                metric = (-quality, latency)
            elif strategy == "lowest_latency":
                metric = (latency, -quality)
            elif strategy == "balanced":
                scale = max(
                    policy.balanced_cost_weight,
                    policy.balanced_quality_weight,
                    policy.balanced_latency_weight,
                )
                metric = (
                    (policy.balanced_cost_weight / scale) * _normalize(cost, max_cost)
                    + (policy.balanced_quality_weight / scale) * (1 - quality)
                    + (policy.balanced_latency_weight / scale) * _normalize(latency, max_latency),
                    -quality,
                )
            elif strategy == "best_value" and policy.latency_penalty_per_second:
                expected_latency = policy.unknown_latency_ms if latency == inf else latency
                metric = (
                    cost + (expected_latency / 1_000) * policy.latency_penalty_per_second,
                    -quality,
                    latency,
                )
            else:
                metric = (cost, -quality, latency)
            return metric, candidate.provider, candidate.model_id

        return sorted(candidates, key=rank_key)
