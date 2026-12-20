"""Provider-independent routing with no model execution."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from time import perf_counter
from uuid import uuid4

from pydantic import TypeAdapter

from .calibration import estimate_success, feedback_report, profile_key, task_category
from .capabilities import capability_rejections, suitability
from .classifiers import Classifier, RuleClassifier
from .classifiers.base import merge_requirements
from .escalation import Direction, EscalationPolicy, ReassessmentSignals
from .exceptions import NoEligibleModelError, ReassessmentError, InferenceSelectorError
from .features import complexity_score
from .feedback import DecisionRecord, ExecutionFeedback, FeedbackStore, MemoryFeedbackStore
from .optimizer import COST_STRATEGIES, BuiltinOptimizer, Optimizer
from .policies import BUILTIN_STRATEGIES, RoutingPolicy
from .pricing import (
    HeuristicTokenEstimator,
    TokenEstimator,
    Usage,
    estimate_cost,
    estimate_usage,
    priced_units,
)
from .registry import validate_models
from .schemas import (
    Candidate,
    ClassificationResult,
    DecisionBasis,
    ExecutionContext,
    ModelProfile,
    RejectedCandidate,
    RoutingDecision,
    Text,
)
from .telemetry import RoutingEvent, TelemetrySink

_PROMPT = TypeAdapter(Text)


@dataclass(frozen=True)
class _Prepared:
    model: ModelProfile
    usage: Usage
    units: frozenset[str]
    score: float
    key: str


@dataclass(frozen=True)
class _Reassessment:
    previous: RoutingDecision
    direction: Direction
    min_change: float


def _cost_unit(
    prepared: Sequence[_Prepared], policy: RoutingPolicy, *, require_comparable: bool
) -> str | None:
    if policy.cost_unit is not None:
        return policy.cost_unit
    available = [item.units for item in prepared if item.units]
    if not available:
        return None
    common = frozenset.intersection(*available)
    if common:
        return min(common, key=lambda unit: (unit == "index", unit))
    if require_comparable:
        raise InferenceSelectorError(
            "Eligible profiles have incompatible cost units. Set RoutingPolicy(cost_unit=...) "
            "to choose the comparison unit or supply comparable prices."
        )
    return None


class Router:
    def __init__(
        self,
        policy: RoutingPolicy | None = None,
        *,
        classifier: Classifier | None = None,
        optimizer: Optimizer | None = None,
        token_estimator: TokenEstimator | None = None,
        provider_tokenizers: Mapping[str, TokenEstimator] | None = None,
        feedback_store: FeedbackStore | None = None,
        telemetry: TelemetrySink | None = None,
        escalation_policy: EscalationPolicy | None = None,
    ) -> None:
        self.policy = policy if policy is not None else RoutingPolicy()
        if optimizer is None and self.policy.strategy not in BUILTIN_STRATEGIES:
            raise InferenceSelectorError(f"Unknown strategy: {self.policy.strategy}")
        self.classifier = classifier if classifier is not None else RuleClassifier()
        self.optimizer = optimizer if optimizer is not None else BuiltinOptimizer()
        self.token_estimator = (
            token_estimator if token_estimator is not None else HeuristicTokenEstimator()
        )
        self.provider_tokenizers = dict(provider_tokenizers or {})
        self.feedback_store = (
            feedback_store if feedback_store is not None else MemoryFeedbackStore()
        )
        self.telemetry = telemetry
        self.escalation_policy = (
            escalation_policy if escalation_policy is not None else EscalationPolicy()
        )

    def classify(
        self, prompt: str, context: ExecutionContext | None = None
    ) -> ClassificationResult:
        prompt = _PROMPT.validate_python(prompt)
        context = context or ExecutionContext()
        result = ClassificationResult.model_validate(self.classifier.classify(prompt, context))
        return result.model_copy(update={"task": merge_requirements(result.task, context)})

    def select(
        self, prompt: str, models: Iterable[ModelProfile], context: ExecutionContext | None = None
    ) -> RoutingDecision:
        return self._select(prompt, models, context or ExecutionContext(), self._budget_policy(0))

    def _budget_policy(self, spent: float) -> RoutingPolicy:
        settings = self.escalation_policy
        policy = self.policy
        if settings.max_total_budget is None:
            return policy
        if policy.cost_unit is not None and policy.cost_unit != settings.cost_unit:
            raise ReassessmentError("Routing and escalation budget units differ")
        available = float(Decimal(str(settings.max_total_budget)) - Decimal(str(spent)))
        if available < 0:
            raise ReassessmentError("Escalation budget is exhausted")
        budget = min(available, policy.max_budget) if policy.max_budget is not None else available
        return policy.model_copy(update={"max_budget": budget, "cost_unit": settings.cost_unit})

    def _select(
        self,
        prompt: str,
        models: Iterable[ModelProfile],
        context: ExecutionContext,
        policy: RoutingPolicy,
        reassessment: _Reassessment | None = None,
    ) -> RoutingDecision:
        start = perf_counter()
        profiles = validate_models(models)
        if not profiles:
            raise NoEligibleModelError(())
        classification_start = perf_counter()
        classified = self.classify(prompt, context)
        classification_ms = (perf_counter() - classification_start) * 1_000
        task = classified.task
        complexity = complexity_score(task, policy.complexity_weights)
        category = task_category(task, complexity)
        minimum_fit = min(
            1.0,
            policy.minimum_suitability + policy.risk_suitability_increase * task.operational_risk,
        )
        minimum_probability = min(
            1.0,
            policy.minimum_success_probability
            + policy.risk_probability_increase * task.operational_risk,
        )
        reference = None
        history: tuple[str, ...] = ()
        if reassessment is not None:
            previous = reassessment.previous
            history = (*previous.prior_model_ids, previous.model_id)
            current = next((model for model in profiles if model.id == previous.model_id), None)
            if current is None or current.provider != previous.provider:
                raise ReassessmentError("Supply the previous model profile to compare capabilities")
            reference = suitability(current, task, complexity, policy)
            if reference is None:
                raise ReassessmentError("The previous profile lacks capability metadata")

        rejected: list[RejectedCandidate] = []
        prepared: list[_Prepared] = []
        for model in profiles:
            estimator = self.provider_tokenizers.get(model.provider, self.token_estimator)
            try:
                usage = estimate_usage(
                    prompt, context, task.estimated_output_tokens, model, estimator
                )
            except InferenceSelectorError as exc:
                rejected.append(
                    RejectedCandidate(
                        model_id=model.id, provider=model.provider, reasons=(str(exc),)
                    )
                )
                continue
            reasons = capability_rejections(model, task, context, policy, usage.input_tokens)
            score = suitability(model, task, complexity, policy)
            if model.id in history:
                reasons += ("Model already used in this reassessment chain",)
            if score is None:
                reasons += ("Insufficient capability metadata to estimate suitability",)
            elif score < minimum_fit:
                reasons += (f"Heuristic suitability {score:.3f} is below {minimum_fit:.3f}",)
            elif reassessment is not None and reference is not None:
                change = (
                    score - reference if reassessment.direction == "escalate" else reference - score
                )
                if change <= 0 or change < reassessment.min_change:
                    reasons += ("Insufficient capability change in the requested direction",)
            if reasons or score is None:
                rejected.append(
                    RejectedCandidate(model_id=model.id, provider=model.provider, reasons=reasons)
                )
            else:
                prepared.append(
                    _Prepared(model, usage, priced_units(model, usage), score, profile_key(model))
                )

        # Remove calibrated failures before deciding which surviving costs can be compared.
        eligible = []
        for item in prepared:
            calibration = estimate_success(
                self.feedback_store,
                item.key,
                category,
                classified.backend,
                policy.calibration_min_samples,
            )
            if (
                calibration.lower_bound is not None
                and calibration.lower_bound < minimum_probability
            ):
                rejected.append(
                    RejectedCandidate(
                        model_id=item.model.id,
                        provider=item.model.provider,
                        reasons=(
                            f"Calibrated success lower bound {calibration.lower_bound:.3f} "
                            f"is below {minimum_probability:.3f}",
                        ),
                    )
                )
            else:
                eligible.append((item, calibration))

        cost_sensitive = policy.strategy in COST_STRATEGIES and not (
            policy.strategy == "adaptive"
            and task.operational_risk >= policy.adaptive_risk_threshold
        )
        unit = _cost_unit([item for item, _ in eligible], policy, require_comparable=cost_sensitive)
        candidates: list[Candidate] = []
        keys: dict[str, str] = {}
        for item, calibration in eligible:
            model = item.model
            quote_unit = unit
            if quote_unit is None and item.units and not cost_sensitive:
                quote_unit = min(item.units, key=lambda value: (value == "index", value))
            cost = estimate_cost(
                model,
                item.usage,
                quote_unit,
                classified.overhead,
                classified.overhead_unknown,
                calibration.probability,
                policy,
            )
            if policy.max_budget is not None:
                execution, routing = cost.execution_cost, cost.routing_cost
                if execution is None or routing is None:
                    reasons = ("Insufficient cost metadata to verify the budget",)
                elif sum(
                    Decimal(str(value)) for value in (execution, routing, policy.recovery_cost or 0)
                ) > Decimal(str(policy.max_budget)):
                    reasons = (
                        f"Estimated spend with recovery reserve exceeds the "
                        f"{policy.max_budget:g} {policy.cost_unit} budget",
                    )
                else:
                    reasons = ()
                if reasons:
                    rejected.append(
                        RejectedCandidate(
                            model_id=model.id, provider=model.provider, reasons=reasons
                        )
                    )
                    continue
            keys[model.id] = item.key
            candidates.append(
                Candidate(
                    model_id=model.id,
                    provider=model.provider,
                    reasoning_level=model.reasoning_level,
                    suitability_score=item.score,
                    success_probability=calibration.probability,
                    calibration_samples=calibration.samples,
                    calibration_version=calibration.version,
                    success_probability_lower_bound=calibration.lower_bound,
                    estimated_latency_ms=model.estimated_latency_ms,
                    cost=cost,
                )
            )

        rejections = tuple(sorted(rejected, key=lambda item: (item.provider, item.model_id)))
        if not candidates:
            raise NoEligibleModelError(rejections)
        ranked = tuple(self.optimizer.rank(tuple(candidates), policy, task))
        originals = {item.model_id: item for item in candidates}
        if (
            len(ranked) != len(candidates)
            or {item.model_id for item in ranked if originals.get(item.model_id) == item}
            != originals.keys()
        ):
            raise InferenceSelectorError(
                "Optimizer must return each eligible candidate unchanged exactly once"
            )

        selected = ranked[0]
        profile = next(model for model in profiles if model.id == selected.model_id)
        calibrated = selected.success_probability is not None
        warnings = list(classified.warnings + selected.cost.warnings)
        if profile.context_window is None or profile.max_output_tokens is None:
            warnings.append("The selected profile has unverified context or output limits")
        if not calibrated:
            warnings.append(
                "Selected cohort has insufficient execution feedback for a success probability"
            )
        if (
            policy.recovery_cost is not None
            and any(candidate.success_probability is None for candidate in ranked)
            and any(candidate.success_probability is not None for candidate in ranked)
        ):
            warnings.append(
                "Built-in cost ranking uses base costs across mixed calibration cohorts"
            )
        if calibrated:
            confidence = selected.success_probability
        else:
            confidence = classified.confidence
            if confidence is None:
                warnings.append("Classification confidence is unavailable")
        if selected.cost.token_estimation == "unicode-heuristic":
            warnings.append("Input tokens use the Unicode token-count heuristic")
        basis: DecisionBasis = "calibrated" if calibrated else "heuristic"
        if reassessment is None:
            action = "Selected"
        else:
            action = (
                "Escalation recommends"
                if reassessment.direction == "escalate"
                else "De-escalation recommends"
            )
        explanation = (
            f"{action} {selected.model_id} using {policy.strategy} from {len(ranked)} eligible "
            f"profile(s). Suitability {selected.suitability_score:.3f} meets {minimum_fit:.3f}. "
            f"Outcome evidence: {basis}."
        )
        if selected.cost.total_cost is not None:
            explanation += f" Estimated total: {selected.cost.total_cost:.6g} {selected.cost.unit}."
        if selected.success_probability_lower_bound is not None:
            explanation += (
                f" Success lower bound {selected.success_probability_lower_bound:.3f} "
                f"meets {minimum_probability:.3f}."
            )
        decision = RoutingDecision(
            decision_id=uuid4().hex,
            model_id=selected.model_id,
            provider=selected.provider,
            reasoning_level=selected.reasoning_level,
            strategy=policy.strategy,
            task_classification=task,
            complexity_score=complexity,
            suitability_score=selected.suitability_score,
            estimated_cost=selected.cost.total_cost,
            cost_unit=selected.cost.unit,
            estimated_latency_ms=selected.estimated_latency_ms,
            confidence=confidence,
            confidence_type=(
                "empirical_success_rate" if calibrated else classified.confidence_type
            ),
            decision_basis=basis,
            reason=explanation,
            fallback_model_id=ranked[1].model_id if len(ranked) > 1 else None,
            ranked_candidates=ranked,
            rejected_candidates=rejections,
            warnings=tuple(warnings),
            classifier_backend=classified.backend,
            routing_latency_ms=(perf_counter() - start) * 1_000,
            classification_latency_ms=classification_ms,
            classification_cost=classified.overhead,
            classification_overhead_unknown=classified.overhead_unknown,
            execution_context=context,
            attempt=reassessment.previous.attempt + 1 if reassessment else 1,
            prior_model_ids=history,
        )
        self.feedback_store.record_decision(
            DecisionRecord(
                decision_id=decision.decision_id,
                profile_key=keys[selected.model_id],
                model_id=selected.model_id,
                provider=selected.provider,
                category=category,
                classifier_backend=classified.backend,
                estimated_execution_cost=selected.cost.execution_cost,
                cost_unit=selected.cost.unit,
                estimated_latency_ms=selected.estimated_latency_ms,
            )
        )
        if self.telemetry is not None:
            try:
                self.telemetry.emit(
                    RoutingEvent(
                        decision_id=decision.decision_id,
                        model_id=selected.model_id,
                        provider=selected.provider,
                        strategy=decision.strategy,
                        classifier_backend=decision.classifier_backend,
                        routing_latency_ms=decision.routing_latency_ms,
                    )
                )
            except Exception:
                decision = decision.model_copy(
                    update={
                        "warnings": (*decision.warnings, "Opt-in telemetry sink failed"),
                    }
                )
        return decision

    def feedback(
        self,
        decision_id: str,
        *,
        success: bool,
        actual_cost: float | None = None,
        cost_unit: str | None = None,
        latency_ms: float | None = None,
        quality_score: float | None = None,
    ) -> None:
        self.feedback_store.record_feedback(
            decision_id,
            ExecutionFeedback(
                success=success,
                actual_cost=actual_cost,
                cost_unit=cost_unit,
                latency_ms=latency_ms,
                quality_score=quality_score,
            ),
        )

    def feedback_report(self) -> list[dict[str, object]]:
        return feedback_report(self.feedback_store.outcomes())

    def reassess(
        self,
        decision: RoutingDecision,
        *,
        prompt: str,
        models: Iterable[ModelProfile],
        signals: ReassessmentSignals,
        context: ExecutionContext | None = None,
    ) -> RoutingDecision:
        direction = signals.recommended_direction()
        if direction is None:
            raise ReassessmentError("Provide reassessment signals or a direction")
        settings = self.escalation_policy
        if decision.attempt >= settings.max_attempts:
            raise ReassessmentError("Maximum routing attempts reached")
        if settings.max_total_budget is not None and signals.spent is None:
            raise ReassessmentError("Provide cumulative spend in the escalation cost unit")
        policy = self._budget_policy(signals.spent or 0)
        context = context or decision.execution_context
        if signals.operational_risk is not None:
            risk = max(context.operational_risk or 0, signals.operational_risk)
            context = context.model_copy(update={"operational_risk": risk})
        return self._select(
            prompt,
            models,
            context,
            policy,
            _Reassessment(
                previous=decision,
                direction=direction,
                min_change=settings.minimum_suitability_change,
            ),
        )
