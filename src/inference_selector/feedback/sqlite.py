import json
import sqlite3
from contextlib import closing
from pathlib import Path

from ..exceptions import UnknownDecisionError
from .base import DecisionRecord, ExecutionFeedback, Outcome, validated_feedback

_CREATE = """
CREATE TABLE IF NOT EXISTS routing_decisions_v1 (
    decision_id TEXT PRIMARY KEY,
    profile_key TEXT NOT NULL,
    category TEXT NOT NULL,
    backend TEXT NOT NULL,
    decision TEXT NOT NULL,
    feedback TEXT
)
"""


class SQLiteFeedbackStore:
    """File-backed feedback with atomic, idempotent writes across processes."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path).resolve()
        with closing(self._connect()) as connection, connection:
            connection.execute(_CREATE)
            connection.execute(
                "CREATE INDEX IF NOT EXISTS decision_cohort_v1 "
                "ON routing_decisions_v1 (profile_key, category, backend)"
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self._path)

    def record_decision(self, decision: DecisionRecord) -> None:
        with closing(self._connect()) as connection, connection:
            inserted = connection.execute(
                "INSERT INTO routing_decisions_v1 (decision_id, profile_key, category, backend, "
                "decision) VALUES (?, ?, ?, ?, ?) ON CONFLICT(decision_id) DO NOTHING",
                (
                    decision.decision_id,
                    decision.profile_key,
                    json.dumps(decision.category),
                    decision.classifier_backend,
                    decision.model_dump_json(),
                ),
            ).rowcount
            if not inserted:
                existing = connection.execute(
                    "SELECT decision FROM routing_decisions_v1 WHERE decision_id = ?",
                    (decision.decision_id,),
                ).fetchone()
                if DecisionRecord.model_validate_json(existing[0]) != decision:
                    raise ValueError("Decision ID already registered with different data")

    def record_feedback(self, decision_id: str, feedback: ExecutionFeedback) -> None:
        with closing(self._connect()) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT decision, feedback FROM routing_decisions_v1 WHERE decision_id = ?",
                (decision_id,),
            ).fetchone()
            if row is None:
                raise UnknownDecisionError("Decision ID was not recorded in this feedback store")
            decision = DecisionRecord.model_validate_json(row[0])
            normalized = validated_feedback(decision, feedback)
            if row[1] is not None:
                if ExecutionFeedback.model_validate_json(row[1]) != normalized:
                    raise ValueError("Decision already has different feedback")
                return
            connection.execute(
                "UPDATE routing_decisions_v1 SET feedback = ? WHERE decision_id = ?",
                (normalized.model_dump_json(), decision_id),
            )

    def outcomes(
        self,
        *,
        profile_key: str | None = None,
        category: tuple[str, ...] | None = None,
        classifier_backend: str | None = None,
    ) -> tuple[Outcome, ...]:
        clauses = ["feedback IS NOT NULL"]
        values = []
        for column, value in (
            ("profile_key", profile_key),
            ("category", json.dumps(category) if category is not None else None),
            ("backend", classifier_backend),
        ):
            if value is not None:
                clauses.append(f"{column} = ?")
                values.append(value)
        query = (
            "SELECT decision, feedback FROM routing_decisions_v1 WHERE "
            + " AND ".join(clauses)
            + " ORDER BY decision_id"
        )
        with closing(self._connect()) as connection:
            return tuple(
                Outcome(
                    decision=DecisionRecord.model_validate_json(decision),
                    feedback=ExecutionFeedback.model_validate_json(feedback),
                )
                for decision, feedback in connection.execute(query, values)
            )
