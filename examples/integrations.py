"""Local routing examples using synthetic catalogs and execution callbacks."""

from collections.abc import Callable, Mapping
from pathlib import Path

from inference_selector import (
    EscalationPolicy,
    ExecutionContext,
    ReassessmentSignals,
    Router,
    RoutingPolicy,
    load_models,
)

CATALOG = Path(__file__).with_name("models.json")


def codex_orchestration(prompt: str) -> dict[str, str | None]:
    """Pass the profile and reasoning label to the orchestrator's configured adapter."""
    decision = Router().select(prompt, load_models(CATALOG))
    return {
        "profile_id": decision.model_id,
        "reasoning_level": decision.reasoning_level,
        "fallback_profile": decision.fallback_model_id,
    }


def agentic_rag(question: str, retrieved_tokens: int) -> str:
    context = ExecutionContext(
        required_tools=frozenset({"retrieve"}), context_tokens=retrieved_tokens, output_tokens=500
    )
    return Router().select(question, load_models(CATALOG), context).model_id


def multi_agent_assignment(tasks_by_role: Mapping[str, str]) -> dict[str, str]:
    router = Router()
    models = load_models(CATALOG)
    return {role: router.select(task, models).model_id for role, task in tasks_by_role.items()}


def custom_gateway(
    prompt: str, providers: Mapping[str, Callable[[str, str, str | None], str]]
) -> str:
    policy = RoutingPolicy(allowed_providers=frozenset(providers), cost_unit="index")
    decision = Router(policy).select(prompt, load_models(CATALOG))
    return providers[decision.provider](prompt, decision.model_id, decision.reasoning_level)


def adaptive_reasoning() -> tuple[str, str]:
    router = Router(escalation_policy=EscalationPolicy(max_attempts=3))
    models = load_models(CATALOG)
    initial = router.select("Debug a TypeError.", models)
    next_step = router.reassess(
        initial,
        prompt="Investigate a race condition in a distributed system.",
        models=models,
        signals=ReassessmentSignals(signals=("failed_tests", "new_dependencies")),
    )
    return initial.model_id, next_step.model_id


if __name__ == "__main__":
    print(codex_orchestration("Investigate a race condition in a distributed system"))
    print(agentic_rag("What were the conclusions in those reports?", 10_000))
    print(
        multi_agent_assignment(
            {"translator": "Translate into French", "reviewer": "Debug TypeError"}
        )
    )
    print(
        custom_gateway(
            "What's the capital of Poland?",
            {
                "gateway-a": lambda prompt, model, effort: (
                    f"Local stub would use {model}, {effort}"
                ),
                "gateway-b": lambda prompt, model, effort: (
                    f"Local stub would use {model}, {effort}"
                ),
            },
        )
    )
    print(adaptive_reasoning())
