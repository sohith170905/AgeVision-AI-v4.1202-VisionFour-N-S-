"""Runtime environment and local model diagnostics for AgeVision AI."""

from __future__ import annotations

import importlib
import importlib.util
import logging
import os
import platform
import re
import sys
import time
import traceback
from pathlib import Path
from typing import Any

from core.model_registry import age_gender_model_id, resolve_model_path

_SENSITIVE_TOKEN_RE = re.compile(
    r"(?:Bearer\s+[A-Za-z0-9\-._~+/]+=*|AVLIVE1\.[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+|CLAIM-V1\.[A-Za-z0-9_\-\.]+)",
    re.IGNORECASE,
)
_WINDOWS_USER_PATH_RE = re.compile(r"[A-Za-z]:\\Users\\[^\\\s\"']+\\[^\s\"']+", re.IGNORECASE)
_POSIX_HOME_PATH_RE = re.compile(r"/(?:home|Users)/[^/\s\"']+/[^\s\"']+")


def is_developer_diagnostics_enabled() -> bool:
    """Return True only when host developer diagnostics feature flag is explicitly enabled."""
    return os.getenv("AGEVISION_DEV_DIAGNOSTICS", "").strip().lower() in {"1", "true", "yes"}


def is_developer_diagnostics_authorized(
    *,
    user_id: str | None,
    user_email: str | None,
    is_guest: bool,
) -> bool:
    """Enforce server-side admin allowlist gating on top of AGEVISION_DEV_DIAGNOSTICS."""
    if not is_developer_diagnostics_enabled() or bool(is_guest):
        return False
    uid = str(user_id or "").strip()
    email = str(user_email or "").strip().casefold()
    if not uid and not email:
        return False
    admin_emails = {
        e.strip().casefold()
        for e in os.getenv("AGEVISION_ADMIN_EMAILS", "").split(",")
        if e.strip()
    }
    admin_ids = {
        i.strip()
        for i in os.getenv("AGEVISION_ADMIN_USER_IDS", "").split(",")
        if i.strip()
    }
    return bool((email and email in admin_emails) or (uid and uid in admin_ids))


def redact_sensitive_text(text: str, *, root: Path | None = None) -> str:
    """Redact host filesystem paths and credentials from logs or diagnostic strings."""
    cleaned = str(text or "")
    if root is not None:
        cleaned = cleaned.replace(str(Path(root).resolve()), "<app>")
    cleaned = _SENSITIVE_TOKEN_RE.sub("<redacted-token>", cleaned)
    cleaned = _WINDOWS_USER_PATH_RE.sub(lambda m: f"<host>/{Path(m.group(0)).name}", cleaned)
    cleaned = _POSIX_HOME_PATH_RE.sub(lambda m: f"<host>/{Path(m.group(0)).name}", cleaned)
    return cleaned

STATUS_READY = "Ready"
STATUS_NOT_TESTED = "Not tested"
STATUS_MISSING_DEP = "Missing dependency"
STATUS_MISSING_FILE = "Missing model file"
STATUS_INIT_FAILED = "Initialization failed"
STATUS_INCOMPATIBLE_ENV = "Incompatible environment"


def _pkg_version(module_name: str) -> tuple[bool, str | None]:
    """Return (available, version_str) without triggering heavy imports when avoidable."""
    if module_name in sys.modules:
        mod = sys.modules[module_name]
        return True, getattr(mod, "__version__", "installed")
    spec = importlib.util.find_spec(module_name)
    if spec is None:
        return False, None
    try:
        mod = importlib.import_module(module_name)
        return True, getattr(mod, "__version__", "installed")
    except Exception as exc:
        return False, f"import error: {type(exc).__name__}"


def inspect_runtime_environment() -> dict[str, Any]:
    """Collect lightweight interpreter, OS, and key ML package details."""
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    py_ok = sys.version_info[:2] == (3, 11)
    pkg_names = (
        "streamlit",
        "onnxruntime",
        "tensorflow",
        "keras",
        "cv2",
        "numpy",
        "PIL",
        "pandas",
        "sqlalchemy",
        "streamlit_webrtc",
        "av",
        "aiortc",
    )
    packages: dict[str, str | None] = {}
    missing_core: list[str] = []
    for name in pkg_names:
        ok, ver = _pkg_version(name)
        packages[name] = ver if ok else None
        if not ok and name in ("streamlit", "onnxruntime", "tensorflow", "cv2", "numpy", "PIL", "sqlalchemy"):
            missing_core.append(name)

    return {
        "python_version": py_ver,
        "python_compatible": py_ok,
        "executable": sys.executable,
        "platform": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "packages": packages,
        "missing_core": missing_core,
        "recommended_launch": r".\venv\Scripts\python.exe run_streamlit.py",
    }


def classify_exception(exc: BaseException, *, expected_file: Path | None = None) -> tuple[str, str]:
    """Classify an exception into user-facing Settings status without leaking host paths."""
    if isinstance(exc, ModuleNotFoundError):
        pkg = getattr(exc, "name", None) or "required module"
        return STATUS_MISSING_DEP, f"Missing Python dependency '{pkg}'. Run the app inside the configured Python 3.11 environment."
    if isinstance(exc, ImportError):
        return STATUS_MISSING_DEP, "Dependency import failed. Verify required packages are installed."
    if isinstance(exc, FileNotFoundError):
        raw_missing = getattr(exc, "filename", None) or (str(expected_file) if expected_file else None) or str(exc)
        raw_str = str(raw_missing or "").strip()
        if raw_str:
            normalized = raw_str.replace("\\", "/")
            missing_name = normalized.rsplit("/", 1)[-1] or "required weight file"
        else:
            missing_name = "required weight file"
        return STATUS_MISSING_FILE, f"Missing model weights file: {redact_sensitive_text(missing_name)}"
    msg = redact_sensitive_text(str(exc).strip() or type(exc).__name__)
    lower = msg.lower()
    if "no module named" in lower or "cannot import name" in lower:
        return STATUS_MISSING_DEP, msg
    if "missing" in lower or "not found" in lower or "no such file" in lower:
        return STATUS_MISSING_FILE, msg
    return STATUS_INIT_FAILED, f"{type(exc).__name__}: {msg}"


def _resolve_model_targets(root: Path, registry: dict[str, Any]) -> dict[str, dict[str, Any]]:
    models = registry.get("models", {})
    targets: dict[str, dict[str, Any]] = {}
    for mid, required_pkgs in (
        ("agevision_onnx", ("onnxruntime", "numpy", "PIL")),
        ("expression_v1", ("tensorflow", "cv2", "numpy", "PIL")),
        ("yunet", ("cv2", "numpy")),
        ("gra_net_compact", ("tensorflow", "numpy", "PIL")),
    ):
        meta = models.get(mid, {})
        try:
            resolved = resolve_model_path(root, meta)
        except Exception:
            resolved = root / str(meta.get("path", ""))
        exists = resolved.is_file()
        size_mb = round(resolved.stat().st_size / (1024 * 1024), 2) if exists else 0.0
        extra_files_ok = True
        if mid == "expression_v1":
            labels_path = root / "models" / "emotion" / "expression_classes.json"
            extra_files_ok = labels_path.is_file()
        targets[mid] = {
            "id": mid,
            "display_name": meta.get("display_name", mid),
            "version": meta.get("version", ""),
            "input_size": str(meta.get("input_size", "")).replace("—", "×"),
            "path": str(resolved),
            "file_exists": exists and extra_files_ok,
            "size_mb": size_mb,
            "required_packages": required_pkgs,
            "expected_sha256": meta.get("sha256", ""),
        }
    return targets


def _already_cached_status(root: Path, registry: dict[str, Any]) -> dict[str, bool]:
    """Check without blocking whether pipeline singletons have already initialized."""
    from services import face_pipeline as fp

    def _lru_warm(fn_name: str) -> bool:
        fn = getattr(fp, fn_name, None)
        cache_info = getattr(fn, "cache_info", None)
        if not callable(cache_info):
            return False
        try:
            return cache_info().currsize > 0
        except Exception:
            return False

    return {
        "agevision_onnx": _lru_warm("_cached_agevision_session"),
        "gra_net_compact": _lru_warm("_cached_gra_net_model"),
        "expression_v1": _lru_warm("_cached_emotion_assets"),
        "yunet": _lru_warm("_cached_yunet_detector"),
    }


def _baseline_status_for_model(
    target: dict[str, Any],
    env_info: dict[str, Any],
    *,
    is_cached: bool,
    recorded_error: dict[str, str] | None,
) -> tuple[str, str]:
    pkgs = env_info.get("packages", {})
    missing_pkgs = [p for p in target["required_packages"] if not pkgs.get(p)]
    if missing_pkgs:
        return STATUS_MISSING_DEP, f"Missing dependency: {', '.join(missing_pkgs)}"
    if not target["file_exists"]:
        return STATUS_MISSING_FILE, f"Missing weights: {Path(str(target['path'])).name}"
    if not env_info.get("python_compatible", True):
        return STATUS_INCOMPATIBLE_ENV, (
            f"Running Python {env_info['python_version']} instead of project venv Python 3.11."
        )
    if recorded_error:
        return recorded_error.get("status", STATUS_INIT_FAILED), recorded_error.get("detail", "Initialization failed.")
    if is_cached:
        return STATUS_READY, "Loaded in memory and active."
    return STATUS_NOT_TESTED, "Weights present; run diagnostics or first analysis to verify runtime initialization."


def evaluate_models_nonblocking(
    root: Path,
    registry: dict[str, Any],
    recorded_errors: dict[str, dict[str, str]] | None = None,
    previous_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build non-blocking Settings -> Model status report from env + files + recorded runtime state."""
    env_info = inspect_runtime_environment()
    targets = _resolve_model_targets(root, registry)
    cached_flags = _already_cached_status(root, registry)
    recorded_errors = recorded_errors or {}
    prev_models = (previous_report or {}).get("models", {})

    rows: dict[str, dict[str, Any]] = {}
    for mid, target in targets.items():
        status, detail = _baseline_status_for_model(
            target,
            env_info,
            is_cached=cached_flags.get(mid, False),
            recorded_error=recorded_errors.get(mid),
        )
        # Preserve a verified deep-test pass when nothing invalidated it
        prev = prev_models.get(mid)
        if status == STATUS_NOT_TESTED and prev and prev.get("status") == STATUS_READY and prev.get("tested"):
            status = STATUS_READY
            detail = prev.get("detail", "Verified ready.")
        rows[mid] = {
            **target,
            "status": status,
            "detail": detail,
            "tested": bool(prev and prev.get("tested")) or cached_flags.get(mid, False),
            "latency_ms": prev.get("latency_ms") if prev else None,
        }

    overall_status = _aggregate_overall_status(rows, env_info)
    return {
        "overall_status": overall_status,
        "environment": env_info,
        "models": rows,
        "checked_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def _aggregate_overall_status(rows: dict[str, dict[str, Any]], env_info: dict[str, Any]) -> str:
    statuses = [r["status"] for r in rows.values()]
    for critical in (STATUS_MISSING_DEP, STATUS_MISSING_FILE, STATUS_INIT_FAILED, STATUS_INCOMPATIBLE_ENV):
        if critical in statuses:
            return critical
    if not env_info.get("python_compatible", True):
        return STATUS_INCOMPATIBLE_ENV
    primary = rows.get("agevision_onnx", {}).get("status")
    detector = rows.get("yunet", {}).get("status")
    if primary == STATUS_READY and detector == STATUS_READY:
        return STATUS_READY
    return STATUS_NOT_TESTED


def run_full_model_diagnostics(
    root: Path,
    registry: dict[str, Any],
    selected_backend: str = "clientscan",
) -> tuple[dict[str, Any], dict[str, dict[str, str]]]:
    """Actively verify local weights and run lightweight synthetic forward checks on each engine."""
    import numpy as np
    from PIL import Image
    from services import face_pipeline as fp

    env_info = inspect_runtime_environment()
    targets = _resolve_model_targets(root, registry)
    recorded_errors: dict[str, dict[str, str]] = {}
    rows: dict[str, dict[str, Any]] = {}

    def _fail(mid: str, exc: BaseException, target_path: Path) -> None:
        status, detail = classify_exception(exc, expected_file=target_path)
        if mid == "expression_v1":
            logging.getLogger("age_gender_ai.expression").error("expression_diagnostics_failed", exc_info=exc)
            detail, tb = "Facial expression estimation is temporarily unavailable.", ""
        else:
            raw_tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__, limit=4))
            tb = redact_sensitive_text(raw_tb, root=root)
        recorded_errors[mid] = {"status": status, "detail": detail, "traceback": tb}
        rows[mid] = {
            **targets[mid],
            "status": status,
            "detail": detail,
            "tested": True,
            "latency_ms": None,
            "traceback": tb,
        }

    # 1. YuNet (+ Haar fallback availability)
    yunet_t0 = time.perf_counter()
    try:
        det = fp.get_cached_detector(root, registry)
        if det is None:
            raise FileNotFoundError("YuNet face detector returned None.")
        synth_bgr = np.zeros((160, 160, 3), dtype=np.uint8)
        fp.detect_faces_bgr_with_meta(synth_bgr, detector=det, root=root, registry=registry)
        rows["yunet"] = {
            **targets["yunet"],
            "status": STATUS_READY,
            "detail": "YuNet detector loaded & test frame check passed.",
            "tested": True,
            "latency_ms": round((time.perf_counter() - yunet_t0) * 1000.0, 1),
        }
    except Exception as exc:
        _fail("yunet", exc, Path(targets["yunet"]["path"]))

    # 2. AgeVision AI (ONNX 224x224 RGB)
    ag_t0 = time.perf_counter()
    try:
        sess, input_name = fp.get_cached_agevision_engine(root, registry)
        synth_face = Image.new("RGB", (224, 224), (128, 128, 128))
        chw = fp.preprocess_clientscan_face(synth_face)
        age_logits, gender_logits = sess.run(None, {input_name: chw[None, ...]})
        pred = fp.decode_clientscan_logits(age_logits[0], gender_logits[0])
        rows["agevision_onnx"] = {
            **targets["agevision_onnx"],
            "status": STATUS_READY,
            "detail": f"224×224 RGB ONNX initialized & test inference passed ({pred['gender']}, est. {pred['age']}).",
            "tested": True,
            "latency_ms": round((time.perf_counter() - ag_t0) * 1000.0, 1),
        }
    except Exception as exc:
        _fail("agevision_onnx", exc, Path(targets["agevision_onnx"]["path"]))

    # 3. Expression Model v1 (48x48 grayscale)
    em_t0 = time.perf_counter()
    try:
        emo_pred, emo_hash = fp.get_cached_emotion_predictor(root, registry)
        synth_emo = Image.new("RGB", (96, 96), (128, 128, 128))
        out = emo_pred.predict(synth_emo, mode="standard", boxes=[(16, 16, 64, 64)])
        if not out:
            raise RuntimeError("Expression predictor returned empty output on test crop.")
        rows["expression_v1"] = {
            **targets["expression_v1"],
            "status": STATUS_READY,
            "detail": f"48×48 grayscale Keras model loaded (sha256:{emo_hash[:10]}…) & test inference passed.",
            "tested": True,
            "latency_ms": round((time.perf_counter() - em_t0) * 1000.0, 1),
        }
    except Exception as exc:
        _fail("expression_v1", exc, Path(targets["expression_v1"]["path"]))

    # 4. GRA_Net Compact (active only when selected or always verified lightly)
    gra_t0 = time.perf_counter()
    try:
        if selected_backend == "gra_net":
            gra_model = fp.get_cached_gra_net_engine(root, registry)
            arr = np.zeros((1, 32, 32, 3), dtype=np.float32)
            _ = fp._invoke_keras_model(gra_model, arr)
            rows["gra_net_compact"] = {
                **targets["gra_net_compact"],
                "status": STATUS_READY,
                "detail": "32×32 RGB Keras model loaded & test inference passed.",
                "tested": True,
                "latency_ms": round((time.perf_counter() - gra_t0) * 1000.0, 1),
            }
        else:
            # Verify file presence & loadability cleanly on explicit diagnostic run
            gra_model = fp.get_cached_gra_net_engine(root, registry)
            if gra_model is None:
                raise RuntimeError("GRA_Net Compact returned None.")
            rows["gra_net_compact"] = {
                **targets["gra_net_compact"],
                "status": STATUS_READY,
                "detail": "32×32 RGB fallback weights verified.",
                "tested": True,
                "latency_ms": round((time.perf_counter() - gra_t0) * 1000.0, 1),
            }
    except Exception as exc:
        _fail("gra_net_compact", exc, Path(targets["gra_net_compact"]["path"]))

    report = {
        "overall_status": _aggregate_overall_status(rows, env_info),
        "environment": env_info,
        "models": rows,
        "checked_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    return report, recorded_errors


def clear_all_runtime_model_caches() -> None:
    """Clear service-level model/detector caches cleanly without touching weights on disk."""
    from services import face_pipeline as fp

    fp.clear_emotion_assets_cache()
    for fn_name in (
        "_cached_yunet_detector",
        "_cached_agevision_session",
        "_cached_gra_net_model",
    ):
        fn = getattr(fp, fn_name, None)
        cache_clear = getattr(fn, "cache_clear", None)
        if callable(cache_clear):
            try:
                cache_clear()
            except Exception:
                pass

    try:
        from services import live_pipeline as lp

        lp._cached_runtime_agevision_session.cache_clear()
        with lp._WARMUP_LOCK:
            lp._WARMED_KEYS.clear()
        with lp._TF_RUNNERS_LOCK:
            lp._GRA_TF_RUNNERS.clear()
            lp._EMO_TF_RUNNERS.clear()
    except Exception:
        pass
