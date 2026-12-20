"""Inference Selector public API."""

from .escalation import EscalationPolicy, ReassessmentSignals
from .exceptions import (
    ModelRegistryError,
    NoEligibleModelError,
    ReassessmentError,
    InferenceSelectorError,
    UnknownDecisionError,
)
from .policies import RoutingPolicy
from .registry import load_models
from .router import Router
from .schemas import ExecutionContext, ModelProfile, RoutingDecision

__version__ = "0.1.0"
__all__ = [
    "EscalationPolicy",
    "ExecutionContext",
    "ModelProfile",
    "ModelRegistryError",
    "NoEligibleModelError",
    "ReassessmentError",
    "ReassessmentSignals",
    "Router",
    "RoutingDecision",
    "RoutingPolicy",
    "InferenceSelectorError",
    "UnknownDecisionError",
    "load_models",
]
