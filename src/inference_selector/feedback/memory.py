from threading import RLock

from ..exceptions import UnknownDecisionError
from .base import DecisionRecord, ExecutionFeedback, Outcome, validated_feedback


class MemoryFeedbackStore:
    def __init__(self) -> None:
        self._decisions: dict[str, DecisionRecord] = {}
        self._feedback: dict[str, Outcome] = {}
        self._lock = RLock()

    def record_decision(self, decision: DecisionRecord) -> None:
        with self._lock:
            previous = self._decisions.setdefault(decision.decision_id, decision)
            if previous != decision:
                raise ValueError("Decision ID already registered with different data")

    def record_feedback(self, decision_id: str, feedback: ExecutionFeedback) -> None:
        with self._lock:
            decision = self._decisions.get(decision_id)
            if decision is None:
                raise UnknownDecisionError("Decision ID was not recorded in this feedback store")
            outcome = Outcome(decision=decision, feedback=validated_feedback(decision, feedback))
            if self._feedback.setdefault(decision_id, outcome) != outcome:
                raise ValueError("Decision already has different feedback")

    def outcomes(
        self,
        *,
        profile_key: str | None = None,
        category: tuple[str, ...] | None = None,
        classifier_backend: str | None = None,
    ) -> tuple[Outcome, ...]:
        with self._lock:
            return tuple(
                item
                for item in self._feedback.values()
                if (profile_key is None or item.decision.profile_key == profile_key)
                and (category is None or item.decision.category == category)
                and (
                    classifier_backend is None
                    or item.decision.classifier_backend == classifier_backend
                )
            )
