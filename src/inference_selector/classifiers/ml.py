"""Optional multi-label text classification with safe, versioned JSON persistence."""

import hashlib
from collections import Counter
from collections.abc import Sequence
from math import exp, isfinite, sqrt
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, FiniteFloat, model_validator

from ..features import normalize
from ..schemas import (
    ClassificationResult,
    Count,
    ExecutionContext,
    PositiveCount,
    Schema,
    Score,
    Text,
)
from .rules import RuleClassifier

_FEATURES = 2_048
_MARGIN_THRESHOLD = 0.75
_CONFIDENCE_MIN_SAMPLES = 30


class TrainingExample(Schema):
    text: Text
    domains: frozenset[Text]
    task_types: frozenset[Text]

    @model_validator(mode="after")
    def validate_labels(self) -> Self:
        if not self.domains or not self.task_types:
            raise ValueError("Training examples require domain and task type labels")
        return self


class Evaluation(Schema):
    samples: PositiveCount
    exact_match: Score
    micro_f1: Score


class _Head(Schema):
    group: Literal["domain", "type"]
    label: Text
    weights: tuple[FiniteFloat, ...] = ()
    bias: FiniteFloat = 0
    constant: bool = False

    @model_validator(mode="after")
    def validate_weights(self) -> Self:
        if len(self.weights) != (0 if self.constant else _FEATURES):
            raise ValueError("Invalid ML feature dimensions")
        return self


class _Bin(Schema):
    samples: PositiveCount
    correct: Count

    @model_validator(mode="after")
    def validate_count(self) -> Self:
        if self.correct > self.samples:
            raise ValueError("More correct predictions than samples")
        return self


class _Model(Schema):
    version: Literal[1] = 1
    heads: tuple[_Head, ...]
    validation: dict[Literal["high", "low"], _Bin] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_heads(self) -> Self:
        labels = {(head.group, head.label) for head in self.heads}
        if len(labels) != len(self.heads) or {group for group, _ in labels} != {"domain", "type"}:
            raise ValueError("ML models need unique domain and task type labels")
        return self


def _vectorize(text: str) -> dict[int, float]:
    # Keep inference and snapshot loading independent from optional native libraries.
    counts: Counter[int] = Counter()
    text = normalize(text)
    for size in (2, 3, 4):
        for start in range(len(text) - size + 1):
            chunk = text[start : start + size].encode("utf-8", errors="replace")
            digest = hashlib.blake2b(chunk, digest_size=2).digest()
            counts[int.from_bytes(digest, "big") % _FEATURES] += 1
    norm = sqrt(sum(count * count for count in counts.values()))
    return {index: count / norm for index, count in counts.items()}


def _sigmoid(value: float) -> float:
    if value >= 0:
        return 1 / (1 + exp(-value))
    partial = exp(value)
    return partial / (1 + partial)


class MLClassifier:
    def __init__(self, model: _Model) -> None:
        self._model = model
        self._rules = RuleClassifier()
        identifier = hashlib.sha256(model.model_dump_json().encode("utf-8")).hexdigest()[:16]
        self._backend = f"ml:{identifier}"

    @classmethod
    def train(
        cls,
        examples: Sequence[TrainingExample],
        *,
        validation: Sequence[TrainingExample] = (),
    ) -> Self:
        training_text = {normalize(item.text) for item in examples}
        if len(training_text) < 2:
            raise ValueError("At least two distinct labeled training prompts are required")
        held_out = {normalize(item.text) for item in validation}
        if training_text & held_out:
            raise ValueError("Validation prompts must be held out of training")
        if len(held_out) != len(validation):
            raise ValueError("Validation prompts must be distinct")
        try:
            from scipy.sparse import csr_matrix
            from sklearn.linear_model import LogisticRegression
        except ModuleNotFoundError as exc:
            if exc.name not in {"scipy", "sklearn"}:
                raise
            raise ImportError("Install inference-selector[ml] to train the ML classifier") from exc

        data: list[float] = []
        indices: list[int] = []
        row_offsets = [0]
        for example in examples:
            for index, weight in sorted(_vectorize(example.text).items()):
                data.append(weight)
                indices.append(index)
            row_offsets.append(len(data))
        matrix = csr_matrix((data, indices, row_offsets), shape=(len(examples), _FEATURES))

        heads = []
        targets_by_group: tuple[tuple[Literal["domain", "type"], str], ...] = (
            ("domain", "domains"),
            ("type", "task_types"),
        )
        for group, field in targets_by_group:
            observations = [getattr(item, field) for item in examples]
            for label in sorted(frozenset.union(*observations)):
                targets = [int(label in labels) for labels in observations]
                if all(targets):
                    heads.append(_Head(group=group, label=label, constant=True))
                else:
                    estimator = LogisticRegression(solver="liblinear", random_state=0)
                    estimator.fit(matrix, targets)
                    heads.append(
                        _Head(
                            group=group,
                            label=label,
                            weights=tuple(estimator.coef_[0]),
                            bias=float(estimator.intercept_[0]),
                        )
                    )
        model = _Model(heads=tuple(heads))
        classifier = cls(model)
        if validation:
            bins: dict[Literal["high", "low"], list[bool]] = {"high": [], "low": []}
            for item in validation:
                domains, types, bucket = classifier._predict(item.text)
                bins[bucket].append(domains == item.domains and types == item.task_types)
            model = model.model_copy(
                update={
                    "validation": {
                        bucket: _Bin(samples=len(results), correct=sum(results))
                        for bucket, results in bins.items()
                        if results
                    }
                }
            )
            classifier = cls(model)
        return classifier

    def _predict(self, text: str) -> tuple[frozenset[str], frozenset[str], Literal["high", "low"]]:
        row = _vectorize(text)
        predictions: dict[str, list[tuple[str, float]]] = {"domain": [], "type": []}
        for head in self._model.heads:
            if head.constant:
                value = 1.0
            else:
                logit = head.bias + sum(
                    head.weights[index] * weight for index, weight in row.items()
                )
                value = _sigmoid(logit) if isfinite(logit) else 0.5
            predictions[head.group].append((head.label, value))
        minimum_margin = min(
            max(value, 1 - value) for group in predictions.values() for _, value in group
        )
        selected = {}
        for group_name, group in predictions.items():
            positive = frozenset(label for label, value in group if value >= 0.5)
            if not positive:
                positive = frozenset({min(group, key=lambda pair: (-pair[1], pair[0]))[0]})
                minimum_margin = 0.5
            selected[group_name] = positive
        return (
            selected["domain"],
            selected["type"],
            "high" if minimum_margin >= _MARGIN_THRESHOLD else "low",
        )

    def classify(self, prompt: str, context: ExecutionContext) -> ClassificationResult:
        heuristics = self._rules.classify(prompt, context).task
        domains, types, bucket = self._predict(prompt)
        validation = self._model.validation.get(bucket)
        confidence = None
        if validation is not None and validation.samples >= _CONFIDENCE_MIN_SAMPLES:
            confidence = validation.correct / validation.samples
        task = heuristics.model_copy(
            update={
                "domains": tuple(sorted(domains)),
                "task_types": tuple(sorted(types)),
                "signals": ("ml-labels", *heuristics.signals),
            }
        )
        return ClassificationResult(
            backend=self._backend,
            task=task,
            confidence=confidence,
            confidence_type="classification_validation_rate" if confidence is not None else None,
        )

    def evaluate(self, examples: Sequence[TrainingExample]) -> Evaluation:
        if not examples:
            raise ValueError("At least one evaluation example is required")
        exact = matched = predicted = expected = 0
        for item in examples:
            domains, types, _ = self._predict(item.text)
            exact += domains == item.domains and types == item.task_types
            matched += len(domains & item.domains) + len(types & item.task_types)
            predicted += len(domains) + len(types)
            expected += len(item.domains) + len(item.task_types)
        return Evaluation(
            samples=len(examples),
            exact_match=exact / len(examples),
            micro_f1=2 * matched / (predicted + expected),
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self._model.model_dump_json(), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> Self:
        return cls(_Model.model_validate_json(Path(path).read_bytes()))
