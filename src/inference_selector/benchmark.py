"""Reproducible routing-only benchmark with synthetic profiles and prompts."""

from collections import Counter
from dataclasses import dataclass
from statistics import median, quantiles

from .router import Router
from .schemas import ExecutionContext, ModelProfile


@dataclass(frozen=True)
class _Case:
    category: str
    prompt: str
    expected_type: str
    context: ExecutionContext = ExecutionContext()


CASES = (
    _Case("simple_question", "What is the capital of Poland?", "question"),
    _Case("translation", "Przetłumacz ten akapit na angielski.", "translation"),
    _Case("text_transformation", "Sort alphabetically: awl, hammer, chisel.", "transformation"),
    _Case("code_generation", "Write a function to split a list into pages.", "code_generation"),
    _Case("routine_debugging", "Debug a TypeError when sorting mixed types.", "debugging"),
    _Case(
        "complex_debugging", "Investigate a race condition in a distributed system.", "debugging"
    ),
    _Case(
        "mathematical_reasoning", "Prove that the sum of two even integers is even.", "reasoning"
    ),
    _Case("architecture_design", "Design the architecture for a regional message bus.", "design"),
    _Case("security_sensitive_engineering", "Review access control for sensitive data.", "review"),
    _Case(
        "multi_step_workflow",
        "Design a multi-step document review workflow.",
        "workflow",
        ExecutionContext(required_tools=frozenset({"search"}), context_tokens=10_000),
    ),
)

PROFILES = (
    ModelProfile(
        id="demo-small",
        provider="synthetic-a",
        capability_score=0.32,
        cost_index=1,
        context_window=8_000,
        max_output_tokens=1_024,
    ),
    ModelProfile(
        id="demo-medium",
        provider="synthetic-a",
        capability_score=0.59,
        cost_index=2,
        context_window=16_000,
        max_output_tokens=2_048,
    ),
    ModelProfile(
        id="demo-large",
        provider="synthetic-b",
        capability_score=0.86,
        cost_index=4,
        context_window=32_000,
        max_output_tokens=4_096,
        supported_tools=frozenset({"search"}),
    ),
    ModelProfile(
        id="demo-max",
        provider="synthetic-b",
        capability_score=1.0,
        cost_index=8,
        context_window=64_000,
        max_output_tokens=8_192,
        supported_tools=frozenset({"search"}),
    ),
)


def _latency(values: list[float]) -> dict[str, float]:
    return {
        "p50_ms": round(median(values), 6),
        "p95_ms": round(quantiles(values, n=100, method="inclusive")[94], 6),
    }


def run_benchmark(iterations: int = 100) -> dict[str, object]:
    if not 1 <= iterations <= 10_000:
        raise ValueError("Benchmark iterations must be between 1 and 10000")
    router = Router()
    profiles = {profile.id: profile for profile in PROFILES}
    selections: Counter[str] = Counter()
    classification_times, routing_times = [], []
    rows = []
    total_difference = 0.0
    consistent = constraints = type_matches = 0
    for case in CASES:
        selected: Counter[str] = Counter()
        constraint_passes = type_passes = 0
        difference = 0.0
        for iteration in range(iterations):
            decision = router.select(
                case.prompt, PROFILES[:: (-1 if iteration % 2 else 1)], case.context
            )
            classification_times.append(decision.classification_latency_ms)
            routing_times.append(decision.routing_latency_ms)
            selected[decision.model_id] += 1
            winner = profiles[decision.model_id]
            usage = decision.ranked_candidates[0].cost
            constraint_passes += (
                winner.availability
                and case.context.required_tools <= winner.supported_tools
                and case.context.required_modalities <= winner.supported_modalities
                and usage.input_tokens + usage.output_tokens + usage.reasoning_tokens
                <= (winner.context_window or 0)
                and usage.output_tokens + usage.reasoning_tokens <= (winner.max_output_tokens or 0)
            )
            type_passes += case.expected_type in decision.task_classification.task_types
            observed = [
                candidate.cost.total_cost
                for candidate in decision.ranked_candidates
                if candidate.cost.total_cost is not None
            ]
            if observed and decision.estimated_cost is not None:
                difference += max(observed) - decision.estimated_cost
        selections.update(selected)
        consistent += len(selected) == 1
        constraints += constraint_passes
        type_matches += type_passes
        total_difference += difference
        rows.append(
            {
                "category": case.category,
                "selected_models": dict(sorted(selected.items())),
                "consistent": len(selected) == 1,
                "constraint_passes": constraint_passes,
                "expected_type_matches": type_passes,
                "mean_index_difference_from_highest_cost_eligible": difference / iterations,
            }
        )
    count = iterations * len(CASES)
    return {
        "kind": "synthetic_routing_only",
        "iterations_per_case": iterations,
        "routes": count,
        "classification_latency": _latency(classification_times),
        "routing_latency": _latency(routing_times),
        "consistent_cases": consistent,
        "cases": len(CASES),
        "constraint_passes": constraints,
        "expected_type_matches": type_matches,
        "model_distribution": dict(sorted(selections.items())),
        "mean_index_difference_from_highest_cost_eligible": total_difference / count,
        "per_category": rows,
    }
