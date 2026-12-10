
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[2]

REGISTRY_PATH = ROOT_DIR / "models" / "model_registry.json"


def calculate_model_hash(model_path):
    """Calculate the SHA-256 fingerprint of a model artifact."""

    model_path = Path(model_path)

    if not model_path.exists():
        raise FileNotFoundError(f"Model artifact not found: {model_path}")

    sha256 = hashlib.sha256()

    with model_path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def register_model(
    model_path,
    model_bundle,
    registry_path=REGISTRY_PATH
):
    """Register a model artifact without creating duplicate entries."""

    required_keys = {"model", "scaler", "features", "threshold"}
    missing = required_keys - set(model_bundle)

    if missing:
        raise ValueError(f"Invalid model bundle. Missing: {missing}")

    model_path = Path(model_path)
    registry_path = Path(registry_path)

    if not model_path.exists():
        raise FileNotFoundError(f"Model artifact not found: {model_path}")

    model_hash = calculate_model_hash(model_path)
    version = f"model-{model_hash[:12]}"

    registry_path.parent.mkdir(parents=True, exist_ok=True)

    if registry_path.exists():
        with registry_path.open("r", encoding="utf-8") as file:
            registry = json.load(file)
    else:
        registry = []

    if not isinstance(registry, list):
        raise ValueError("Model registry must contain a JSON list.")

    for entry in registry:
        if entry.get("sha256") == model_hash:
            return entry

    metadata = {
        "version": version,
        "sha256": model_hash,
        "artifact": model_path.name,
        "algorithm": type(model_bundle["model"]).__name__,
        "threshold": float(model_bundle["threshold"]),
        "features": list(model_bundle["features"]),
        "feature_count": len(model_bundle["features"]),
        "registered_at": datetime.now(timezone.utc).isoformat()
    }

    registry.append(metadata)

    temporary_path = registry_path.with_suffix(".tmp")

    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(registry, file, indent=4)

    temporary_path.replace(registry_path)

    return metadata


def load_model_registry(registry_path=REGISTRY_PATH):
    """Load registered model versions."""

    registry_path = Path(registry_path)

    if not registry_path.exists():
        return []

    with registry_path.open("r", encoding="utf-8") as file:
        registry = json.load(file)

    if not isinstance(registry, list):
        raise ValueError("Model registry must contain a JSON list.")

    return registry
