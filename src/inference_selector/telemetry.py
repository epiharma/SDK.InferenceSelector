from typing import Protocol

from .schemas import Amount, Schema, Text


class RoutingEvent(Schema):
    decision_id: Text
    model_id: Text
    provider: Text
    strategy: Text
    classifier_backend: Text
    routing_latency_ms: Amount


class TelemetrySink(Protocol):
    def emit(self, event: RoutingEvent) -> None: ...
