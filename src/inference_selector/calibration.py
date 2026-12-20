import hashlib
import json
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from math import sqrt
from statistics import mean

from .feedback import FeedbackStore, Outcome
from .schemas import ModelProfile, TaskClassification

CALIBRATION_VERSION = "observed-rate-wilson95-v1"


@dataclass(frozen=True)
class Calibration:
    probability: float | None
    samples: int
    lower_bound: float | None = None
    version: str = CALIBRATION_VERSION


def profile_key(profile: ModelProfile) -> str:
    data = profile.model_dump(mode="json", exclude={"display_name"})
    data["supported_modalities"] = sorted(profile.supported_modalities)
    data["supported_tools"] = sorted(profile.supported_tools)
    payload = json.dumps(data, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def task_category(task: TaskClassification, complexity: float) -> tuple[str, ...]:
    tier = "high" if complexity >= 0.65 else "medium" if complexity >= 0.35 else "low"
    risk = "high" if task.operational_risk >= 0.65 else "ordinary"
    return (
        *(f"domain={domain}" for domain in sorted(set(task.domains))),
        *(f"type={kind}" for kind in sorted(set(task.task_types))),
        f"complexity={tier}",
        f"risk={risk}",
    )


def estimate_success(
    store: FeedbackStore, key: str, category: tuple[str, ...], backend: str, min_samples: int
) -> Calibration:
    outcomes = store.outcomes(profile_key=key, category=category, classifier_backend=backend)
    samples = len(outcomes)
    if samples < min_samples:
        return Calibration(None, samples)
    probability = sum(item.feedback.success for item in outcomes) / samples
    z = 1.959963984540054
    center = probability + z**2 / (2 * samples)
    radius = z * sqrt((probability * (1 - probability) + z**2 / (4 * samples)) / samples)
    lower = max(0.0, (center - radius) / (1 + z**2 / samples))
    return Calibration(probability, samples, lower)


def feedback_report(outcomes: Sequence[Outcome]) -> list[dict[str, object]]:
    groups: dict[tuple[str, str, str, tuple[str, ...], str], list[Outcome]] = defaultdict(list)
    for item in outcomes:
        decision = item.decision
        groups[
            (
                decision.provider,
                decision.model_id,
                decision.profile_key,
                decision.category,
                decision.classifier_backend,
            )
        ].append(item)
    report: list[dict[str, object]] = []
    for (provider, model, key, category, backend), group in sorted(groups.items()):
        cost_errors: dict[str, list[float]] = defaultdict(list)
        latency_errors = []
        quality = []
        for item in group:
            decision, feedback = item.decision, item.feedback
            if (
                decision.estimated_execution_cost is not None
                and feedback.actual_cost is not None
                and decision.cost_unit is not None
                and decision.cost_unit == feedback.cost_unit
            ):
                cost_errors[decision.cost_unit].append(
                    abs(decision.estimated_execution_cost - feedback.actual_cost)
                )
            if decision.estimated_latency_ms is not None and feedback.latency_ms is not None:
                latency_errors.append(abs(decision.estimated_latency_ms - feedback.latency_ms))
            if feedback.quality_score is not None:
                quality.append(feedback.quality_score)
        report.append(
            {
                "provider": provider,
                "model_id": model,
                "profile_key": key,
                "category": category,
                "classifier_backend": backend,
                "calibration_version": CALIBRATION_VERSION,
                "samples": len(group),
                "observed_success_rate": sum(x.feedback.success for x in group) / len(group),
                "mean_quality_score": mean(quality) if quality else None,
                "mean_absolute_cost_error_by_unit": {
                    unit: mean(errors) for unit, errors in sorted(cost_errors.items())
                },
                "mean_absolute_latency_error_ms": mean(latency_errors) if latency_errors else None,
            }
        )
    return report
