"""Local model adapter for the FastAPI endpoint, backed by the shared face pipeline."""
from __future__ import annotations

from functools import lru_cache
import gc
import logging
from pathlib import Path
import threading
import time

import numpy as np

from core.config import BATCH_SIZE, JOB_TIME_BUDGET_S, MAX_DETECT_SIDE, load_config
from core.model_registry import load_registry, resolve_model_path
from emotion.tta import STANDARD, TTA5
from services.analysis import inference_slot
from services.face_pipeline import (
    _cached_emotion_assets,
    crop_with_padding,
    decode_clientscan_logits,
    decode_gra_net_outputs,
    detect_faces_shared,
    detect_faces_with_meta,
    downscale_image_for_oom,
    get_cached_agevision_engine,
    get_cached_detector,
    get_cached_emotion_predictor,
    get_cached_gra_net_engine,
    is_oom_error,
    predict_faces_chunked,
    preprocess_clientscan_face,
    preprocess_gra_net_face,
)
from services.uploads import decode_image

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config(ROOT)
REGISTRY = load_registry(ROOT)
LOGGER = logging.getLogger("agevision.api_engine")
MAX_DETECT_DIMENSION = MAX_DETECT_SIDE
_ENGINE_LOAD_LOCK = threading.Lock()
_EMOTION_LOAD_LOCK = threading.Lock()


def active_model_id() -> str:
    requested = CONFIG.default_age_gender_model or REGISTRY.get("default_age_gender_model", "agevision_onnx")
    if requested not in ("agevision_onnx", "gra_net_compact"):
        requested = "agevision_onnx"
    if requested == "agevision_onnx" and not resolve_model_path(ROOT, REGISTRY["models"][requested]).is_file():
        requested = "gra_net_compact"
    return requested


@lru_cache(maxsize=2)
def _load_engine_cached(model_id: str):
    if model_id not in REGISTRY.get("models", {}):
        raise RuntimeError("The selected local model is unavailable.")
    path = resolve_model_path(ROOT, REGISTRY["models"][model_id])
    if not path.is_file():
        raise RuntimeError("The selected local model is unavailable.")
    if model_id == "agevision_onnx":
        session, input_name = get_cached_agevision_engine(ROOT, REGISTRY)
        return model_id, session, input_name
    loaded = get_cached_gra_net_engine(ROOT, REGISTRY)
    return model_id, loaded, None


def load_engine(model_id: str):
    with _ENGINE_LOAD_LOCK:
        return _load_engine_cached(model_id)


def load_detector():
    return get_cached_detector(ROOT, REGISTRY)


def load_cached_emotion_assets():
    try:
        with _EMOTION_LOAD_LOCK:
            return _cached_emotion_assets()
    except Exception as exc:
        LOGGER.error("api_emotion_init_failed error_type=%s", type(exc).__name__)
        raise RuntimeError("The local expression model could not be initialized.") from exc


def detect(image):
    return detect_faces_shared(image, max_detect_side=MAX_DETECT_DIMENSION, root=ROOT, registry=REGISTRY)


def crop(image, box, padding=0.20):
    return crop_with_padding(image, box, padding=padding)


def predict(face, *, backend, source_image, bbox):
    model_id, model, input_name = load_engine(backend)
    if model_id == "agevision_onnx":
        target_face = crop(source_image, bbox, padding=0.10)
        tensor = preprocess_clientscan_face(target_face)[None, ...]
        try:
            age_logits, gender_logits = model.run(None, {input_name: tensor})
        except Exception as exc:
            LOGGER.error("api_onnx_infer_failed error_type=%s", type(exc).__name__)
            raise RuntimeError("AgeVision ONNX inference failed.") from exc
        return decode_clientscan_logits(
            np.asarray(age_logits).reshape(1, -1)[0],
            np.asarray(gender_logits).reshape(1, -1)[0],
        )

    input_shape = getattr(model, "input_shape", (None, 32, 32, 3))
    if isinstance(input_shape, list):
        input_shape = input_shape[0]
    size = tuple(int(value) for value in input_shape[1:3])
    arr = preprocess_gra_net_face(face, size=size)[None, ...]
    try:
        outputs = model(arr, training=False) if callable(model) else model.predict(arr, verbose=0)
    except Exception as exc:
        LOGGER.error("api_gra_net_infer_failed error_type=%s", type(exc).__name__)
        raise RuntimeError("GRA_Net inference failed.") from exc
    return decode_gra_net_outputs(
        outputs[0][0],
        outputs[1][0],
        float(np.asarray(outputs[2]).reshape(-1)[0]),
        paper_age_head="age_remainder" in getattr(model, "output_names", []),
        research_age_head=getattr(model, "name", "") == "ResearchAgeGenderMobileNetV3",
    )


def _format_api_prediction(pred: dict) -> dict:
    return {
        "gender": pred["gender"],
        "gender_confidence": pred["gender_confidence"],
        "age": pred["age"],
        "age_raw": pred["age_raw"],
        "age_group": pred["age_group"],
        "age_confidence": pred["age_confidence"],
        "age_consistent": pred.get("age_consistent"),
    }


def analyze(image_bytes: bytes, include_emotion: bool = False):
    model_id = active_model_id()
    backend_key = "clientscan" if model_id == "agevision_onnx" else "gra_net"
    t_dec = time.perf_counter()
    image = decode_image(image_bytes, max_bytes=CONFIG.max_upload_bytes, max_pixels=CONFIG.max_image_pixels)
    decode_ms = (time.perf_counter() - t_dec) * 1000.0
    deadline = time.monotonic() + float(JOB_TIME_BUDGET_S)

    work_image = image
    for attempt in range(2):
        try:
            with inference_slot(timeout_s=max(5.0, deadline - time.monotonic())):
                t_det = time.perf_counter()
                boxes, _total, truncated = detect_faces_with_meta(
                    work_image,
                    max_detect_side=MAX_DETECT_DIMENSION,
                    max_faces=CONFIG.max_faces,
                    root=ROOT,
                    registry=REGISTRY,
                )
                detection_ms = (time.perf_counter() - t_det) * 1000.0
                chunked = predict_faces_chunked(
                    work_image,
                    boxes,
                    backend_key,
                    decode_ms=decode_ms,
                    detection_ms=detection_ms,
                    batch_size=BATCH_SIZE,
                    deadline_monotonic=deadline,
                    root=ROOT,
                    registry=REGISTRY,
                )
                faces = [
                    {
                        "bbox": {"x": box[0], "y": box[1], "width": box[2], "height": box[3]},
                        **_format_api_prediction(pred),
                        "timing_ms": pred.get("timing_ms", {}),
                    }
                    for box, pred in chunked["results"]
                ]
                if include_emotion and faces and time.monotonic() < deadline:
                    predictor, digest = get_cached_emotion_predictor(ROOT, REGISTRY)
                    mode = STANDARD if len(faces) > 1 else TTA5
                    emotions = predictor.predict(
                        work_image,
                        mode=mode,
                        boxes=tuple(tuple(f["bbox"][k] for k in ("x", "y", "width", "height")) for f in faces),
                        batch_size=BATCH_SIZE,
                        deadline_monotonic=deadline,
                    )
                    for face, emotion in zip(faces, emotions):
                        top3 = sorted(emotion["probabilities"].items(), key=lambda item: item[1], reverse=True)[:3]
                        face["expression"] = {
                            "label": emotion["emotion"],
                            "confidence": emotion["confidence"],
                            "top3": [{"label": label, "confidence": round(float(probability) * 100, 2)} for label, probability in top3],
                        }
                    expression_digest = digest
                else:
                    expression_digest = None
                return {
                    "model": REGISTRY["models"][model_id]["display_name"],
                    "model_version": REGISTRY["models"][model_id]["version"],
                    "face_count": len(faces),
                    "truncated": truncated,
                    "partial_timed_out": bool(chunked["partial_timed_out"]),
                    "faces": faces,
                    "expression_model": "Expression Model v1" if include_emotion else None,
                    "expression_sha256": expression_digest,
                }
        except Exception as exc:
            if attempt == 0 and is_oom_error(exc):
                LOGGER.warning("api_oom_auto_downscale size=%s", work_image.size)
                gc.collect()
                work_image = downscale_image_for_oom(work_image, factor=0.5, max_side=min(1200, MAX_DETECT_DIMENSION))
                continue
            raise
