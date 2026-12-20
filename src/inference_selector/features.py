"""Unicode-aware text matching and task complexity aggregation."""

import unicodedata
from math import fsum

from .policies import ComplexityWeights
from .schemas import TaskClassification


def normalize(text: str) -> str:
    folded = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(folded.split())


def complexity_score(task: TaskClassification, weights: ComplexityWeights) -> float:
    configured = weights.model_dump()
    scale = max(configured.values())
    normalized = {name: weight / scale for name, weight in configured.items()}
    return fsum(getattr(task, name) * weight for name, weight in normalized.items()) / fsum(
        normalized.values()
    )
