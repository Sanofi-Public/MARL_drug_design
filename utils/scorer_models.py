import json
import os
from collections.abc import Iterable, Sequence
from pathlib import Path


def load_scorer_model_map() -> dict[str, str]:
    """Load private service identifiers only when a local mapping is configured."""
    location = os.environ.get("SCORER_MODEL_MAP_FILE")
    if not location:
        return {}
    try:
        content = Path(location).expanduser().read_text()
    except OSError:
        raise RuntimeError(
            "Cannot read the local scorer mapping. Check SCORER_MODEL_MAP_FILE."
        ) from None
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        raise ValueError("The local scorer mapping must be valid JSON.") from None
    if not isinstance(data, dict) or not data:
        raise ValueError("The local scorer mapping must be a nonempty JSON object.")
    mapping: dict[str, str] = {}
    for alias, model in data.items():
        if not isinstance(alias, str) or not alias.strip():
            raise ValueError("Scorer aliases must be nonempty strings.")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("Scorer model identifiers must be nonempty strings.")
        mapping[alias] = model
    if len(set(mapping.values())) != len(mapping):
        raise ValueError("Each scorer alias must map to a distinct model identifier.")
    return mapping


def resolve_scorer_models(model_names: Sequence[str]) -> list[str]:
    """Translate public property names at the service boundary, preserving order."""
    mapping = load_scorer_model_map()
    if not mapping:
        return list(model_names)
    if any(name not in mapping for name in model_names):
        raise ValueError(
            "The local scorer mapping is missing one or more requested public property names."
        )
    return [mapping[name] for name in model_names]


def public_scorer_columns(columns: Iterable[str]) -> dict[str, str]:
    """Translate legacy local result headers back to public property names."""
    reverse = {model: alias for alias, model in load_scorer_model_map().items()}
    columns = list(columns)
    renamed = [reverse.get(name, name) for name in columns]
    if len(set(renamed)) != len(renamed):
        raise ValueError("Result columns collide after applying public scorer aliases.")
    return {name: reverse[name] for name in columns if name in reverse}
