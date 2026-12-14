"""Validated reader for the registry stored outside immutable model assets."""
import hashlib
import hmac
import json
import re
from pathlib import Path
from typing import Any

REGISTRY_RELATIVE_PATH = Path("config") / "model_registry.json"
_SHA256_RE = re.compile(r"^[0-9A-Fa-f]{64}$")


def resolve_model_path(root: Path, model: dict[str, Any], *, allowed_subdir: str = "models") -> Path:
    """Resolve a model path strictly inside `<root>/<allowed_subdir>`, blocking traversal and escapes."""
    raw = model.get("path") if isinstance(model, dict) else None
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("Model path must be a non-empty relative path.")
    relative = Path(raw.strip())
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Model path must stay inside the approved models directory.")
    root_resolved = Path(root).resolve()
    approved_dir = (root_resolved / allowed_subdir).resolve()
    target = (root_resolved / relative).resolve()
    try:
        inside = target.is_relative_to(approved_dir)
    except AttributeError:
        inside = approved_dir == target or approved_dir in target.parents
    if not inside:
        raise ValueError("Model path must resolve inside the approved models directory.")
    return target


def compute_file_sha256(path: Path) -> str:
    """Stream-hash a model artifact to uppercase hexadecimal SHA-256 without loading it into RAM."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def verify_model_checksum(
    path: Path,
    expected_sha256: str | None,
    *,
    label: str = "model",
) -> str:
    """Verify a model artifact exists and matches its trusted registry SHA-256 before loading."""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"Required {label} file is missing: {target.name}")
    expected_clean = str(expected_sha256 or "").strip().upper()
    if not _SHA256_RE.fullmatch(expected_clean):
        raise RuntimeError(f"Trusted SHA-256 checksum is missing or invalid for {label}.")
    actual = compute_file_sha256(target)
    if not hmac.compare_digest(actual, expected_clean):
        raise RuntimeError(f"{label} checksum verification failed (unexpected file contents).")
    return actual


def load_registry(root: Path) -> dict[str, Any]:
    root_resolved = Path(root).resolve()
    path = root_resolved / REGISTRY_RELATIVE_PATH
    with path.open("r", encoding="utf-8") as handle:
        registry = json.load(handle)
    models = registry.get("models")
    if not isinstance(models, dict) or not models:
        raise ValueError("Model registry must define at least one model.")
    for model_id, model in models.items():
        if not isinstance(model, dict) or not model.get("display_name"):
            raise ValueError(f"Model registry entry {model_id!r} is incomplete.")
        resolve_model_path(root_resolved, model)
    return registry


def age_gender_model_id(backend: str) -> str:
    return "agevision_onnx" if backend == "clientscan" else "gra_net_compact"


def short_hash(model: dict[str, Any], length: int = 12) -> str:
    return str(model.get("sha256", "Not available"))[:length]
