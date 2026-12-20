import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import pytest

from inference_selector import ModelProfile, Router, RoutingPolicy, UnknownDecisionError
from inference_selector.calibration import profile_key
from inference_selector.feedback import MemoryFeedbackStore, SQLiteFeedbackStore

PROMPT = "Private customer prompt: handle reference KZ-1260."


def roster():
    return [
        ModelProfile(
            id="basic", provider="a", capability_score=0.6, cost_index=1, estimated_latency_ms=60
        ),
        ModelProfile(id="strong", provider="b", capability_score=1, cost_index=3),
    ]


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_feedback_storage_report_and_idempotency(backend, tmp_path):
    path = tmp_path / "feedback.sqlite3"
    store = SQLiteFeedbackStore(path) if backend == "sqlite" else MemoryFeedbackStore()
    model = roster()[0]
    decision = Router(feedback_store=store).select(PROMPT, [model])
    reopened = SQLiteFeedbackStore(path) if backend == "sqlite" else store
    router = Router(feedback_store=reopened)
    sample = dict(success=True, actual_cost=1.5, latency_ms=80, quality_score=0.92)
    router.feedback(decision.decision_id, **sample)
    router.feedback(decision.decision_id, **sample, cost_unit="index")
    (report,) = router.feedback_report()
    assert report["samples"] == 1
    assert report["mean_quality_score"] == 0.92
    assert report["mean_absolute_latency_error_ms"] == 20
    assert report["mean_absolute_cost_error_by_unit"] == {"index": 0.5}
    assert report["calibration_version"]
    with pytest.raises(ValueError, match="different feedback"):
        router.feedback(decision.decision_id, success=False)
    with pytest.raises(ValueError, match="does not match"):
        router.feedback(decision.decision_id, success=True, actual_cost=1, cost_unit="EUR")
    with pytest.raises(UnknownDecisionError):
        router.feedback("unknown", success=False)
    assert PROMPT not in reopened.outcomes()[0].model_dump_json()
    if backend == "sqlite":
        assert b"KZ-1260" not in path.read_bytes()


def test_sqlite_concurrent_feedback(tmp_path):
    store = SQLiteFeedbackStore(tmp_path / "concurrent.sqlite3")
    router = Router(feedback_store=store)
    decision = router.select(PROMPT, roster())
    with ThreadPoolExecutor(max_workers=5) as executor:
        list(executor.map(lambda _: router.feedback(decision.decision_id, success=True), range(15)))
    assert len(store.outcomes()) == 1
    with closing(sqlite3.connect(tmp_path / "concurrent.sqlite3")) as connection:
        assert connection.execute("SELECT COUNT(*) FROM routing_decisions_v1").fetchone()[0] == 1


def test_outcome_cohorts_and_expected_recovery_cost():
    models = roster()
    router = Router(
        RoutingPolicy(
            cost_unit="index",
            recovery_cost=4,
            minimum_success_probability=0.5,
            calibration_min_samples=6,
        )
    )
    for _ in range(5):
        decision = router.select(PROMPT, models[:1])
        assert decision.confidence is None
        router.feedback(decision.decision_id, success=True)
    decision = router.select(PROMPT, models[:1])
    assert decision.confidence is None
    assert decision.ranked_candidates[0].calibration_samples == 5
    router.feedback(decision.decision_id, success=True)
    for i in range(4):
        router.feedback(router.select(PROMPT, models[:1]).decision_id, success=i < 3)
    decision = router.select(PROMPT, models)
    assert decision.model_id == "basic"
    assert decision.decision_basis == "calibrated"
    assert decision.confidence_type == "empirical_success_rate"
    assert decision.confidence == pytest.approx(0.9)
    candidate = decision.ranked_candidates[0]
    assert candidate.success_probability_lower_bound < 0.9
    assert candidate.calibration_samples == 10
    assert candidate.cost.recovery_cost == pytest.approx(0.4)
    assert decision.estimated_cost == pytest.approx(1.4)
    assert any("mixed calibration" in warning for warning in decision.warnings)

    unrelated = [
        models[0].model_copy(update={"provider": "unrelated"}),
        models[0].model_copy(update={"reasoning_level": "different"}),
        models[0].model_copy(update={"calibration_revision": "new deployment"}),
    ]
    for model in unrelated:
        candidate = router.select(PROMPT, [model]).ranked_candidates[0]
        assert candidate.calibration_samples == 0
    other_task = router.select("Translate a Spanish sentence", models)
    assert other_task.confidence is None


def test_below_floor_calibration_rejects_even_when_price_is_low():
    router = Router(RoutingPolicy(calibration_min_samples=3))
    models = roster()
    for _ in range(3):
        decision = router.select(PROMPT, models)
        router.feedback(decision.decision_id, success=False)
    decision = router.select(PROMPT, models)
    assert decision.model_id == "strong"
    assert "Calibrated success lower bound" in decision.rejected_candidates[0].reasons[0]


def test_calibrated_choices_rank_by_expected_cost():
    router = Router(
        RoutingPolicy(
            cost_unit="index",
            recovery_cost=25,
            calibration_min_samples=20,
            minimum_success_probability=0.45,
        )
    )
    cheap, strong = roster()
    for i in range(20):
        for model in (cheap, strong):
            decision = router.select(PROMPT, [model])
            router.feedback(decision.decision_id, success=model == strong or i < 17)
    decision = router.select(PROMPT, [cheap, strong])
    assert decision.model_id == "strong"
    assert decision.ranked_candidates[1].cost.total_cost == pytest.approx(4.75)
    assert decision.estimated_cost == 3


def test_feedback_missing_unit_and_profile_version():
    router = Router()
    model = roster()[0].model_copy(update={"cost_index": None})
    decision = router.select(PROMPT, [model])
    with pytest.raises(ValueError, match="Provide the unit"):
        router.feedback(decision.decision_id, success=True, actual_cost=0.12)
    with pytest.raises(ValueError, match="requires actual_cost"):
        router.feedback(decision.decision_id, success=True, cost_unit="USD")
    router.feedback(decision.decision_id, success=True, actual_cost=0.12, cost_unit="USD")
    assert router.feedback_report()[0]["mean_absolute_cost_error_by_unit"] == {}
    assert profile_key(model) == profile_key(model.model_copy(update={"display_name": "Renamed"}))
    assert profile_key(model) != profile_key(model.model_copy(update={"capability_score": 0.25}))
