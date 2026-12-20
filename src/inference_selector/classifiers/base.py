from typing import Protocol

from ..schemas import ClassificationResult, ExecutionContext, TaskClassification


class Classifier(Protocol):
    def classify(self, prompt: str, context: ExecutionContext) -> ClassificationResult: ...


def merge_requirements(task: TaskClassification, context: ExecutionContext) -> TaskClassification:
    return task.model_copy(
        update={
            "required_modalities": task.required_modalities
            | context.required_modalities
            | {"text"},
            "required_tools": task.required_tools | context.required_tools,
            "operational_risk": max(task.operational_risk, context.operational_risk or 0),
            "estimated_output_tokens": context.output_tokens or task.estimated_output_tokens,
        }
    )
