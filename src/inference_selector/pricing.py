"""Produce auditable estimates in one unit at a time."""

import re
import unicodedata
from dataclasses import dataclass
from decimal import Decimal
from math import isfinite
from typing import Protocol

from pydantic import TypeAdapter

from .exceptions import InferenceSelectorError
from .policies import RoutingPolicy
from .schemas import CostEstimate, CostQuote, Count, ExecutionContext, ModelProfile

_COUNT = TypeAdapter(Count)


class TokenEstimator(Protocol):
    name: str

    def count_tokens(self, text: str, model: ModelProfile) -> int: ...


class HeuristicTokenEstimator:
    name = "unicode-heuristic"

    def count_tokens(self, text: str, model: ModelProfile) -> int:
        # Approximate Latin runs with four UTF-8 bytes per token. Count CJK
        # characters and punctuation individually to avoid low word-count estimates.
        tokens = 0
        for part in re.findall(r"[^\W_]+|[^\s]", text, flags=re.UNICODE):
            byte_count = len(part.encode("utf-8", errors="replace"))
            wide = sum(unicodedata.east_asian_width(char) in {"W", "F"} for char in part)
            tokens += max(wide, (byte_count + 3) // 4)
        return tokens


@dataclass(frozen=True)
class Usage:
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int
    reasoning_tokens: int
    estimator_name: str


def estimate_usage(
    prompt: str,
    context: ExecutionContext,
    output_tokens: int,
    model: ModelProfile,
    estimator: TokenEstimator,
) -> Usage:
    if context.input_tokens is None:
        input_tokens = _COUNT.validate_python(estimator.count_tokens(prompt, model))
        name = estimator.name
    else:
        input_tokens = context.input_tokens
        name = "caller-supplied"
    input_tokens += context.context_tokens
    if context.cached_input_tokens > input_tokens:
        raise InferenceSelectorError("Cached input tokens exceed total input tokens")
    return Usage(
        input_tokens,
        output_tokens,
        context.cached_input_tokens,
        model.estimated_reasoning_tokens,
        name,
    )


def priced_units(model: ModelProfile, usage: Usage) -> frozenset[str]:
    units = set()
    if model.cost_index is not None:
        units.add("index")
    if (
        usage.input_tokens == 0
        or model.input_price_per_million_tokens is not None
        or (
            usage.input_tokens == usage.cached_input_tokens
            and model.cached_input_price_per_million_tokens is not None
        )
    ) and model.output_price_per_million_tokens is not None:
        units.add(model.currency)
    return frozenset(units)


def _execution_cost(model: ModelProfile, usage: Usage, unit: str | None) -> float | None:
    if unit == "index":
        return model.cost_index
    if unit is None or unit != model.currency or unit not in priced_units(model, usage):
        return None
    input_price = model.input_price_per_million_tokens or 0.0
    cached_price = model.cached_input_price_per_million_tokens
    if cached_price is None:
        cached_price = input_price
    total = (
        (usage.input_tokens - usage.cached_input_tokens) * Decimal(str(input_price))
        + usage.cached_input_tokens * Decimal(str(cached_price))
        + (usage.output_tokens + usage.reasoning_tokens)
        * Decimal(str(model.output_price_per_million_tokens or 0.0))
    ) / 1_000_000
    value = float(total)
    return value if isfinite(value) else None


def estimate_cost(
    model: ModelProfile,
    usage: Usage,
    unit: str | None,
    classification_cost: CostQuote | None,
    classification_overhead_unknown: bool,
    success_probability: float | None,
    policy: RoutingPolicy,
) -> CostEstimate:
    execution = _execution_cost(model, usage, unit)
    warnings: list[str] = []
    if execution is None:
        warnings.append("Execution cost is unknown in the selected unit")
    if (
        usage.cached_input_tokens
        and unit == model.currency
        and model.cached_input_price_per_million_tokens is None
    ):
        warnings.append("Cached inputs use the regular input price")
    routing: float | None = 0.0
    if classification_overhead_unknown:
        routing = None
        warnings.append("Classification overhead is unknown")
    elif classification_cost is not None:
        if classification_cost.unit == unit:
            routing = classification_cost.amount
        else:
            routing = None
            warnings.append("Classification cost uses a different unit")
    recovery: float | None = None
    if policy.recovery_cost is not None:
        if success_probability is None:
            warnings.append("Expected recovery cost needs calibrated success evidence")
        else:
            recovery = (1 - success_probability) * policy.recovery_cost
    total = None
    if execution is not None and routing is not None:
        estimate = execution + routing + (recovery or 0.0)
        if isfinite(estimate):
            total = estimate
        else:
            warnings.append("Total cost exceeds representable range")
    return CostEstimate(
        execution_cost=execution,
        routing_cost=routing,
        recovery_cost=recovery,
        total_cost=total,
        unit=unit,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        cached_input_tokens=usage.cached_input_tokens,
        reasoning_tokens=usage.reasoning_tokens,
        token_estimation=usage.estimator_name,
        warnings=tuple(warnings),
    )
