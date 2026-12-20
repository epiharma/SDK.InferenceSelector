from .schemas import RejectedCandidate


class InferenceSelectorError(ValueError):
    """User-facing routing or configuration error."""


class ModelRegistryError(InferenceSelectorError):
    pass


class NoEligibleModelError(InferenceSelectorError):
    def __init__(self, rejections: tuple[RejectedCandidate, ...]) -> None:
        self.rejections = rejections
        summary = "; ".join(f"{item.model_id}: {', '.join(item.reasons)}" for item in rejections)
        super().__init__(f"No eligible model. {summary}" if summary else "No models supplied.")


class UnknownDecisionError(InferenceSelectorError):
    pass


class ReassessmentError(InferenceSelectorError):
    pass
