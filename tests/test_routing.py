import json
import socket

import pytest
from pydantic import ValidationError

from inference_selector import (
    EscalationPolicy,
    ExecutionContext,
    ModelProfile,
    ModelRegistryError,
    NoEligibleModelError,
    ReassessmentError,
    ReassessmentSignals,
    Router,
    RoutingDecision,
    RoutingPolicy,
    InferenceSelectorError,
)
from inference_selector.policies import ComplexityWeights
from inference_selector.pricing import HeuristicTokenEstimator


def profile(model_id, capability=0.8, **kwargs):
    baseline = {
        "provider": "synthetic",
        "cost_index": 1.0,
        "context_window": 4096,
        "max_output_tokens": 2048,
        "estimated_latency_ms": 100,
    }
    return ModelProfile(id=model_id, capability_score=capability, **(baseline | kwargs))


def test_best_value_brief_api_and_json_roundtrip(monkeypatch):
    def offline(*args, **kwargs):
        raise AssertionError("Unexpected network access")

    monkeypatch.setattr(socket, "create_connection", offline)
    monkeypatch.setattr(socket, "socket", offline)
    models = [
        ModelProfile(
            id=name, provider="any", reasoning_level=name, capability_score=score, cost_index=price
        )
        for name, score, price in (
            ("fast", 0.30, 1),
            ("medium", 0.55, 2),
            ("high", 0.85, 4),
            ("extra", 1.0, 8),
        )
    ]
    router = Router()
    decision = router.select("Investigate a race condition in a distributed system", models)
    assert decision.model_id == "high"
    assert decision.fallback_model_id == "extra"
    assert decision.reasoning_level == "high"
    assert decision.estimated_cost == 4
    assert decision.confidence is None and decision.confidence_type is None
    assert decision.decision_basis == "heuristic"
    assert {item.model_id for item in decision.rejected_candidates} == {"fast", "medium"}
    assert any("unverified" in warning for warning in decision.warnings)
    assert RoutingDecision.model_validate_json(decision.to_json()) == decision
    assert json.loads(decision.to_json())["model_id"] == decision.to_dict()["model_id"]
    assert router.select("What is 2 + 2?", iter(reversed(models))).model_id == "fast"


@pytest.mark.parametrize(
    ("strategy", "expected"),
    [
        ("best_value", "cheap"),
        ("lowest_cost", "cheap"),
        ("max_quality", "quality"),
        ("lowest_latency", "speed"),
        ("balanced", "quality"),
        ("adaptive", "cheap"),
    ],
)
def test_strategies(strategy, expected):
    policy = RoutingPolicy(
        strategy=strategy,
        balanced_cost_weight=0,
        balanced_quality_weight=1,
        balanced_latency_weight=0,
    )
    models = [
        profile("cheap", 0.6, cost_index=1, estimated_latency_ms=150),
        profile("quality", 1, cost_index=5, estimated_latency_ms=600),
        profile("speed", 0.8, cost_index=4, estimated_latency_ms=50),
        profile("unavailable", 1, availability=False, estimated_latency_ms=0, cost_index=0),
    ]
    assert Router(policy).select("What is the capital of Poland?", models).model_id == expected


def test_adaptive_risk_and_latency_penalty():
    models = [profile("fast", 1, cost_index=2), profile("cheap", 0.8, estimated_latency_ms=5000)]
    policy = RoutingPolicy(cost_unit="index", latency_penalty_per_second=1)
    assert Router(policy).select("A question", models).model_id == "fast"
    models = [profile("high-quality", 1, cost_index=2), profile("cheap", 0.9)]
    decision = Router(RoutingPolicy(strategy="adaptive")).select(
        "A question", models, ExecutionContext(operational_risk=0.9)
    )
    assert decision.model_id == "high-quality"


def test_stable_tie_break_and_dynamic_catalog():
    router = Router()
    models = [profile("z", provider="a"), profile("a", provider="z"), profile("x", provider="a")]
    assert [item.model_id for item in router.select("question", models).ranked_candidates] == [
        "x",
        "z",
        "a",
    ]
    assert router.select("question", reversed(models)).model_id == "x"
    assert router.select("question", [models[0]]).model_id == "z"
    assert router.select("question", [models[0]]).fallback_model_id is None


def test_hard_filters_and_rejection_reasons():
    policy = RoutingPolicy(
        cost_unit="index",
        max_budget=3,
        allowed_providers=frozenset({"a"}),
        require_known_limits=True,
    )
    context = ExecutionContext(
        required_modalities=frozenset({"image"}),
        required_tools=frozenset({"retrieve"}),
        context_tokens=900,
        output_tokens=400,
        minimum_reasoning_capacity=0.50,
    )
    usable = dict(
        provider="a",
        supported_modalities=frozenset({"text", "image"}),
        supported_tools=frozenset({"retrieve"}),
        reasoning_capacity=0.6,
    )
    models = [profile("valid", **usable)]
    variations = {
        "provider": {"provider": "b"},
        "unavailable": {"availability": False},
        "modality": {"supported_modalities": frozenset({"text"})},
        "tools": {"supported_tools": frozenset()},
        "reasoning": {"reasoning_capacity": None},
        "context": {"context_window": 1200},
        "output": {"max_output_tokens": 390},
        "unknown": {"context_window": None},
        "budget": {"cost_index": 4},
        "unpriced": {"cost_index": None},
    }
    models.extend(profile(label, **(usable | change)) for label, change in variations.items())
    decision = Router(policy).select("Compare the records", models, context)
    assert decision.model_id == "valid"
    rejected = {
        item.model_id: " ".join(item.reasons).lower() for item in decision.rejected_candidates
    }
    for model, phrase in {
        "provider": "provider",
        "unavailable": "unavailable",
        "modality": "modalities",
        "tools": "tools",
        "reasoning": "reasoning",
        "context": "context window",
        "output": "output token",
        "unknown": "unknown",
        "budget": "budget",
        "unpriced": "cost metadata",
    }.items():
        assert phrase in rejected[model]


def test_domain_metadata_and_missing_quality():
    decision = Router().select(
        "Debug the TypeError",
        [
            profile("unknown", None),
            profile("specialist", None, domain_capabilities={"software": 0.85}, cost_index=2),
        ],
    )
    assert decision.model_id == "specialist"
    assert "capability metadata" in decision.rejected_candidates[0].reasons[0]


def test_exact_usage_requires_a_declared_limit_and_initial_attempt_respects_total_budget():
    policy = EscalationPolicy(max_total_budget=0.3, cost_unit="index")
    router = Router(escalation_policy=policy)
    with pytest.raises(NoEligibleModelError, match="Context window is unknown"):
        router.select(
            "Question", [profile("m", context_window=None)], ExecutionContext(input_tokens=42)
        )
    with pytest.raises(NoEligibleModelError, match="Output token limit is unknown"):
        router.select(
            "Question", [profile("m", max_output_tokens=None)], ExecutionContext(output_tokens=42)
        )
    with pytest.raises(NoEligibleModelError, match="budget"):
        router.select("Question", [profile("m", cost_index=0.4)])
    assert router.select("Question", [profile("m", cost_index=0.3)]).estimated_cost == 0.3


def test_money_cost_and_provider_tokenizer():
    class Estimator:
        name = "fixture-exact"

        def count_tokens(self, text, model):
            return 100

    model = profile(
        "priced",
        cost_index=None,
        input_price_per_million_tokens=2,
        output_price_per_million_tokens=5,
        cached_input_price_per_million_tokens=0.4,
        estimated_reasoning_tokens=50,
    )
    context = ExecutionContext(context_tokens=20, cached_input_tokens=40, output_tokens=100)
    decision = Router(provider_tokenizers={"synthetic": Estimator()}).select(
        "Question", [model], context
    )
    cost = decision.ranked_candidates[0].cost
    assert cost.unit == "USD"
    assert (
        cost.input_tokens,
        cost.cached_input_tokens,
        cost.output_tokens,
        cost.reasoning_tokens,
    ) == (120, 40, 100, 50)
    assert cost.token_estimation == "fixture-exact"
    assert cost.execution_cost == pytest.approx((80 * 2 + 40 * 0.4 + 150 * 5) / 1e6)
    assert decision.estimated_cost == cost.execution_cost
    assert HeuristicTokenEstimator().count_tokens("翻译!", model) == 3


def test_missing_price_and_cache_metadata():
    unpriced = profile("unpriced", cost_index=None)
    router = Router()
    decision = router.select("Question", [unpriced], ExecutionContext(input_tokens=2))
    assert decision.estimated_cost is None and decision.cost_unit is None
    assert "unknown" in " ".join(decision.warnings)
    all_cached = ExecutionContext(input_tokens=5, cached_input_tokens=5, output_tokens=7)
    cash = profile(
        "priced",
        cost_index=None,
        input_price_per_million_tokens=2,
        output_price_per_million_tokens=5,
    )
    decision = router.select("Question", [cash], all_cached)
    assert decision.estimated_cost == pytest.approx(45 / 1e6)
    assert "Cached inputs use the regular input price" in decision.warnings
    cash_without_regular = cash.model_copy(
        update={"input_price_per_million_tokens": None, "cached_input_price_per_million_tokens": 1}
    )
    assert router.select("Question", [cash_without_regular], all_cached).estimated_cost == 40 / 1e6
    with pytest.raises(InferenceSelectorError, match="Cached input"):
        router.select("Question", [cash], ExecutionContext(input_tokens=2, cached_input_tokens=3))


def test_mixed_costs_never_compared_silently():
    dollars = profile(
        "USD",
        1,
        cost_index=None,
        input_price_per_million_tokens=1,
        output_price_per_million_tokens=1,
    )
    index = profile("index")
    with pytest.raises(InferenceSelectorError, match="incompatible cost units"):
        Router().select("Question", [dollars, index])
    chosen = Router(RoutingPolicy(cost_unit="index")).select("Question", [dollars, index])
    assert chosen.model_id == "index"
    assert chosen.ranked_candidates[1].cost.total_cost is None
    quality = Router(RoutingPolicy(strategy="max_quality")).select("Question", [index, dollars])
    assert [candidate.cost.unit for candidate in quality.ranked_candidates] == ["USD", "index"]
    dual = dollars.model_copy(update={"cost_index": 2})
    assert Router().select("Question", [dual, index]).cost_unit == "index"
    with pytest.raises(InferenceSelectorError, match="incompatible cost units"):
        Router().select(
            "Question",
            [
                dollars,
                profile(
                    "EUR",
                    cost_index=None,
                    currency="EUR",
                    input_price_per_million_tokens=1,
                    output_price_per_million_tokens=1,
                ),
            ],
        )


def test_invalid_inputs():
    with pytest.raises(NoEligibleModelError, match="No models"):
        Router().select("Question", [])
    with pytest.raises(NoEligibleModelError) as error:
        Router().select("Question", [profile("off", availability=False)])
    assert error.value.rejections[0].model_id == "off"
    with pytest.raises(ModelRegistryError, match="Duplicate"):
        Router().select("Question", [profile("duplicate"), profile("duplicate")])
    with pytest.raises(ModelRegistryError, match="ModelProfile"):
        Router().select("Question", [{}])
    with pytest.raises(ValidationError):
        Router().select("   ", [profile("a")])
    with pytest.raises(ValidationError):
        profile("bad", capability=1.5)
    with pytest.raises(ValidationError):
        profile("bad", estimated_latency_ms=float("inf"))
    with pytest.raises(ValidationError):
        profile("bad", currency="rel")
    with pytest.raises(ValidationError):
        profile("bad", availability="false")
    with pytest.raises(ValidationError, match="require a cost_unit"):
        RoutingPolicy(max_budget=25)
    with pytest.raises(ValidationError, match="balanced weight"):
        RoutingPolicy(balanced_cost_weight=0, balanced_quality_weight=0, balanced_latency_weight=0)
    with pytest.raises(ValidationError, match="complexity weight"):
        ComplexityWeights(
            logical_complexity=0,
            reasoning_depth=0,
            context_requirements=0,
            ambiguity=0,
            architectural_complexity=0,
            execution_scope=0,
            verification_requirements=0,
        )
    with pytest.raises(InferenceSelectorError, match="Unknown strategy"):
        Router(RoutingPolicy(strategy="custom"))


def test_optimizer_permutation_guard_and_telemetry():
    class Reverse:
        def rank(self, candidates, policy, task):
            return reversed(candidates)

    class BadOptimizer:
        def rank(self, candidates, policy, task):
            return [candidates[0].model_copy(update={"suitability_score": 1.0})]

    class Telemetry:
        def emit(self, event):
            assert "A private prompt" not in event.model_dump_json()
            self.event = event
            raise RuntimeError("internal detail")

    telemetry = Telemetry()
    router = Router(RoutingPolicy(strategy="custom"), optimizer=Reverse(), telemetry=telemetry)
    decision = router.select("A private prompt", [profile("one"), profile("two")])
    assert decision.model_id == "two" and decision.strategy == "custom"
    assert telemetry.event.decision_id == decision.decision_id
    assert "Opt-in telemetry sink failed" in decision.warnings
    with pytest.raises(InferenceSelectorError, match="unchanged"):
        Router(optimizer=BadOptimizer()).select("Question", [profile("one")])


def test_escalation_and_deescalation_with_chain_limits():
    models = [
        profile("low", 0.3, cost_index=1),
        profile("medium", 0.6, cost_index=2),
        profile("high", 0.87, cost_index=4),
        profile("max", 1, cost_index=8),
    ]
    router = Router(
        escalation_policy=EscalationPolicy(
            max_attempts=3,
            max_total_budget=8,
            cost_unit="index",
        )
    )
    first = router.select("Debug a TypeError", models)
    assert first.model_id == "medium"
    with pytest.raises(ReassessmentError, match="cumulative spend"):
        router.reassess(
            first,
            prompt="Race condition",
            models=models,
            signals=ReassessmentSignals(signals=("failed_tests",)),
        )
    with pytest.raises(ReassessmentError, match="exhausted"):
        router.reassess(
            first,
            prompt="Race condition",
            models=models,
            signals=ReassessmentSignals(spent=10, unsuccessful_attempts=1),
        )
    with pytest.raises(NoEligibleModelError, match="budget"):
        router.reassess(
            first,
            prompt="Race condition",
            models=models,
            signals=ReassessmentSignals(spent=5, unsuccessful_attempts=1),
        )
    with pytest.raises(ReassessmentError, match="previous model"):
        router.reassess(
            first,
            prompt="Race condition",
            models=[models[-1]],
            signals=ReassessmentSignals(spent=2, unsuccessful_attempts=1),
        )
    second = router.reassess(
        first,
        prompt="Race condition",
        models=models,
        signals=ReassessmentSignals(
            signals=("failed_tests",),
            spent=2,
            operational_risk=0.1,
        ),
    )
    assert second.model_id == "high" and second.attempt == 2
    assert second.prior_model_ids == ("medium",)
    third = router.reassess(
        second,
        prompt="Sort alphabetically",
        models=models,
        signals=ReassessmentSignals(signals=("mechanical_remaining_work",), spent=6),
    )
    assert third.model_id == "low" and third.prior_model_ids == ("medium", "high")
    with pytest.raises(ReassessmentError, match="Maximum"):
        router.reassess(
            third,
            prompt="A question",
            models=models,
            signals=ReassessmentSignals(direction="escalate", spent=7),
        )
    with pytest.raises(ReassessmentError, match="signals"):
        router.reassess(first, prompt="A question", models=models, signals=ReassessmentSignals())
    wrong_unit = Router(RoutingPolicy(cost_unit="USD"), escalation_policy=router.escalation_policy)
    with pytest.raises(ReassessmentError, match="units differ"):
        wrong_unit.reassess(
            first,
            prompt="A question",
            models=models,
            signals=ReassessmentSignals(direction="escalate", spent=1),
        )
