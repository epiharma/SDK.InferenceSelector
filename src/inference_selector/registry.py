"""Load dynamic profiles without implicit provider metadata or network access."""

from collections.abc import Iterable
from pathlib import Path

from pydantic import TypeAdapter, ValidationError

from .exceptions import ModelRegistryError
from .schemas import ModelProfile

_PROFILES = TypeAdapter(list[ModelProfile])


def validate_models(models: Iterable[ModelProfile]) -> tuple[ModelProfile, ...]:
    profiles = tuple(models)
    ids: set[str] = set()
    for model in profiles:
        if not isinstance(model, ModelProfile):
            raise ModelRegistryError("Each model must be a ModelProfile")
        if model.id in ids:
            raise ModelRegistryError(f"Duplicate model ID: {model.id}")
        ids.add(model.id)
    return profiles


def load_models(path: str | Path) -> tuple[ModelProfile, ...]:
    source = Path(path)
    try:
        if source.suffix.lower() == ".json":
            models = _PROFILES.validate_json(source.read_bytes())
        elif source.suffix.lower() in {".yaml", ".yml"}:
            try:
                import yaml
            except ImportError as exc:
                raise ModelRegistryError(
                    "Install inference-selector[yaml] to load YAML profiles"
                ) from exc
            try:
                models = _PROFILES.validate_python(
                    yaml.safe_load(source.read_text(encoding="utf-8"))
                )
            except yaml.YAMLError:
                raise ModelRegistryError("Invalid YAML model profile file") from None
        else:
            raise ModelRegistryError("Model profiles must use .json, .yaml or .yml")
    except ValidationError as exc:
        details = exc.errors(include_input=False, include_context=False, include_url=False)
        raise ModelRegistryError(f"Invalid model profiles: {details}") from None
    except (OSError, UnicodeError) as exc:
        raise ModelRegistryError(f"Unable to read model profiles: {source}") from exc
    return validate_models(models)
