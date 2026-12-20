from .policies import RoutingPolicy
from .schemas import ExecutionContext, ModelProfile, TaskClassification


def capability_rejections(
    model: ModelProfile,
    task: TaskClassification,
    context: ExecutionContext,
    policy: RoutingPolicy,
    input_tokens: int,
) -> tuple[str, ...]:
    reasons: list[str] = []
    if not model.availability:
        reasons.append("Model is unavailable")
    if policy.allowed_providers is not None and model.provider not in policy.allowed_providers:
        reasons.append("Provider is excluded by policy")
    for label, required, supported in (
        ("modalities", task.required_modalities, model.supported_modalities),
        ("tools", task.required_tools, model.supported_tools),
    ):
        missing = required - supported
        if missing:
            reasons.append(f"Missing {label}: {', '.join(sorted(missing))}")
    output = task.estimated_output_tokens + model.estimated_reasoning_tokens
    for label, limit, required_tokens, explicitly_required in (
        (
            "Context window",
            model.context_window,
            input_tokens + output,
            context.input_tokens is not None or context.context_tokens > 0,
        ),
        ("Output token limit", model.max_output_tokens, output, context.output_tokens is not None),
    ):
        if limit is None and (policy.require_known_limits or explicitly_required):
            reasons.append(f"{label} is unknown")
        elif limit is not None and limit < required_tokens:
            reasons.append(f"{label} {limit} is below required {required_tokens} tokens")
    minimum = max(context.minimum_reasoning_capacity or 0, policy.minimum_reasoning_capacity or 0)
    if minimum and (model.reasoning_capacity is None or model.reasoning_capacity < minimum):
        reasons.append(f"Explicit reasoning capacity of at least {minimum:g} is required")
    return tuple(reasons)


def suitability(
    model: ModelProfile,
    task: TaskClassification,
    complexity: float,
    policy: RoutingPolicy,
) -> float | None:
    general = model.capability_score
    domain_scores = [model.domain_capabilities.get(domain, general) for domain in task.domains]
    known = [score for score in domain_scores if score is not None]
    if general is None:
        if len(known) < len(domain_scores):
            return None
        general = min(known)
    capability = (1 - policy.domain_weight) * general + policy.domain_weight * min(known)
    reasoning = model.reasoning_capacity if model.reasoning_capacity is not None else capability
    match = (1 - policy.reasoning_weight) * capability + policy.reasoning_weight * reasoning
    demand = (
        policy.requirement_weight * complexity
        + (1 - policy.requirement_weight) * task.reasoning_depth
    )
    return round(min(1.0, max(0.0, (1 + match - demand) / 2)), 12)
