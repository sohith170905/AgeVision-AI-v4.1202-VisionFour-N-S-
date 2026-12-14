"""Shared detection, preprocessing, chunked/batched CPU inference, and group pipeline."""
from __future__ import annotations

from functools import lru_cache
import gc
import io
import logging
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from core.config import (
    BATCH_SIZE,
    JOB_TIME_BUDGET_S,
    MAX_DETECT_SIDE,
    MAX_FACES,
    THUMB_SIZE,
    load_config,
)
from core.model_registry import age_gender_model_id, load_registry, resolve_model_path, verify_model_checksum
from emotion.model_loader import load_emotion_assets
from emotion.predictor import EmotionPredictor
from emotion.tta import STANDARD, TTA5
from services.analysis import configure_onnx_session_options, configure_tf_threads, inference_slot
from services.exports import csv_bytes, json_bytes, pdf_report, result_rows
from services.quality import face_quality, image_quality, prediction_uncertain
from services.uploads import ImageValidationError, decode_image

LOGGER = logging.getLogger("agevision.face_pipeline")
DEFAULT_ROOT = Path(__file__).resolve().parents[1]
GENDER_FEMALE_THRESHOLD = 0.32

_YUNET_LOCK = threading.Lock()
_DETECTOR_LOAD_LOCK = threading.Lock()
_ONNX_LOAD_LOCK = threading.Lock()
_GRA_LOAD_LOCK = threading.Lock()
_GRA_INFER_LOCK = threading.Lock()
_EMOTION_LOAD_LOCK = threading.Lock()
_WARMUP_LOCK = threading.Lock()
_WARMUP_STARTED = False

_IMAGENET_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)


class GroupCancelledError(RuntimeError):
    """Raised internally when a caller cancels an in-flight group analysis."""


def _root_path(root: Path | None) -> Path:
    return Path(root or DEFAULT_ROOT).resolve()


def _registry(root: Path | None, registry: dict[str, Any] | None) -> dict[str, Any]:
    return registry if registry is not None else load_registry(_root_path(root))


def get_age_group(age: float | int) -> str:
    """Map an estimated age integer to a decade bucket string."""
    val = int(round(age))
    if val < 10:
        return "0-9"
    if val < 20:
        return "10-19"
    if val < 30:
        return "20-29"
    if val < 40:
        return "30-39"
    if val < 50:
        return "40-49"
    if val < 60:
        return "50-59"
    if val < 70:
        return "60-69"
    if val < 80:
        return "70-79"
    if val < 90:
        return "80-89"
    if val < 100:
        return "90-99"
    if val < 110:
        return "100-109"
    return "110-116"


def classify_gender_probabilities(probabilities, female_threshold: float = GENDER_FEMALE_THRESHOLD) -> int:
    """Use the validation-selected threshold for the female output class."""
    values = np.asarray(probabilities, dtype=np.float32).reshape(-1)
    if values.size == 0:
        return 0
    if values.size < 2 or not np.all(np.isfinite(values[:2])):
        return int(np.argmax(np.nan_to_num(values)))
    return 1 if float(values[1]) >= female_threshold else 0


def crop_with_padding(image: Image.Image, box, padding: float = 0.20) -> Image.Image:
    """Crop a padded box safely clamped inside image dimensions."""
    x, y, w, h = (int(v) for v in box)
    image_width, image_height = image.size
    pad_x = int(w * padding)
    pad_y = int(h * padding)
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(image_width, x + w + pad_x)
    y2 = min(image_height, y + h + pad_y)
    return image.crop((x1, y1, x2, y2))


@lru_cache(maxsize=2)
def _cached_yunet_detector(model_path_str: str, expected_sha256: str):
    path = Path(model_path_str)
    if path.is_file():
        verify_model_checksum(path, expected_sha256, label="YuNet detector")
        if hasattr(cv2, "FaceDetectorYN_create"):
            try:
                return cv2.FaceDetectorYN_create(str(path), "", (320, 320), 0.60, 0.30, 5000)
            except cv2.error as exc:
                LOGGER.warning("yunet_init_fallback error_type=%s", type(exc).__name__)
    from face_detector import FaceDetector

    return FaceDetector()


def get_cached_detector(root: Path | None = None, registry: dict[str, Any] | None = None):
    """Return the process-wide cached YuNet detector (with Haar fallback)."""
    resolved_root = _root_path(root)
    reg = _registry(resolved_root, registry)
    yunet_meta = reg["models"]["yunet"]
    model_path = resolve_model_path(resolved_root, yunet_meta)
    expected_sha = str(yunet_meta.get("sha256", ""))
    with _DETECTOR_LOAD_LOCK:
        return _cached_yunet_detector(str(model_path), expected_sha)


@lru_cache(maxsize=2)
def _cached_agevision_session(model_path_str: str, expected_sha256: str):
    verify_model_checksum(Path(model_path_str), expected_sha256, label="AgeVision ONNX")
    import onnxruntime as ort

    options = configure_onnx_session_options(ort)
    providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if "CUDAExecutionProvider" in ort.get_available_providers()
        else ["CPUExecutionProvider"]
    )
    session = ort.InferenceSession(model_path_str, sess_options=options, providers=providers)
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if len(inputs) != 1 or len(outputs) != 2:
        raise RuntimeError("AgeVision AI ONNX has an unexpected input/output layout.")
    return session, inputs[0].name


def get_cached_agevision_engine(root: Path | None = None, registry: dict[str, Any] | None = None):
    """Return the process-wide cached ONNX InferenceSession and input tensor name."""
    resolved_root = _root_path(root)
    reg = _registry(resolved_root, registry)
    meta = reg["models"]["agevision_onnx"]
    local_path = resolve_model_path(resolved_root, meta)
    if not local_path.is_file():
        raise RuntimeError(
            "AgeVision AI model weights are not installed locally. This app does not "
            "download gated model files; select GRA_Net or install the configured local checkpoint."
        )
    expected_sha = str(meta.get("sha256", ""))
    with _ONNX_LOAD_LOCK:
        return _cached_agevision_session(str(local_path), expected_sha)


@lru_cache(maxsize=2)
def _cached_gra_net_model(model_path_str: str, expected_sha256: str):
    verify_model_checksum(Path(model_path_str), expected_sha256, label="GRA_Net Compact")
    import tensorflow as tf

    configure_tf_threads(tf)
    custom_objects = {}
    try:
        from gra_net import _GatedBlend

        custom_objects["_GatedBlend"] = _GatedBlend
    except Exception:
        pass
    return tf.keras.models.load_model(model_path_str, compile=False, custom_objects=custom_objects)


def get_cached_gra_net_engine(root: Path | None = None, registry: dict[str, Any] | None = None):
    """Return the process-wide cached GRA_Net Keras model."""
    resolved_root = _root_path(root)
    reg = _registry(resolved_root, registry)
    meta = reg["models"]["gra_net_compact"]
    local_path = resolve_model_path(resolved_root, meta)
    if not local_path.is_file():
        raise RuntimeError("The local GRA_Net model could not be found. Check the Model section in Settings.")
    expected_sha = str(meta.get("sha256", ""))
    with _GRA_LOAD_LOCK:
        return _cached_gra_net_model(str(local_path), expected_sha)


@lru_cache(maxsize=1)
def _cached_emotion_assets():
    model, classes, digest = load_emotion_assets()
    return model, classes, digest, threading.RLock()


def clear_emotion_assets_cache() -> None:
    with _EMOTION_LOAD_LOCK:
        _cached_emotion_assets.cache_clear()


def get_cached_emotion_predictor(root: Path | None = None, registry: dict[str, Any] | None = None, *, face_detector=None):
    """Return cached (EmotionPredictor, sha256_digest) sharing the unified face detector."""
    with _EMOTION_LOAD_LOCK:
        model, classes, digest, model_lock = _cached_emotion_assets()
    if face_detector is None:
        def face_detector(image):
            return detect_faces_shared(image, root=root, registry=registry)
    return EmotionPredictor(
        model,
        classes,
        face_detector,
        model_lock=model_lock,
    ), digest


def start_background_warmup(root: Path | None = None, registry: dict[str, Any] | None = None) -> None:
    """Warm detector and configured default model in a background daemon thread."""
    global _WARMUP_STARTED
    if os.getenv("PYTEST_CURRENT_TEST"):
        return
    with _WARMUP_LOCK:
        if _WARMUP_STARTED:
            return
        _WARMUP_STARTED = True

    def _warmup_worker():
        try:
            resolved_root = _root_path(root)
            cfg = load_config(resolved_root)
            reg = _registry(resolved_root, registry)
            get_cached_detector(resolved_root, reg)
            default_id = cfg.default_age_gender_model or reg.get("default_age_gender_model", "agevision_onnx")
            if default_id == "agevision_onnx":
                try:
                    sess, in_name = get_cached_agevision_engine(resolved_root, reg)
                    sess.run(None, {in_name: np.zeros((1, 3, 224, 224), dtype=np.float32)})
                except Exception:
                    pass
        except Exception as exc:
            LOGGER.debug("background_warmup_skipped error_type=%s", type(exc).__name__)

    threading.Thread(target=_warmup_worker, name="agevision-warmup", daemon=True).start()


def _haar_fallback_boxes(image: Image.Image) -> list[tuple[int, int, int, int]]:
    from face_detector import FaceDetector

    raw = FaceDetector().detect(image)
    return [tuple(int(v) for v in b) for b in raw]


def _filter_yunet_detections(
    detections,
    det_width: int,
    det_height: int,
    orig_width: int,
    orig_height: int,
    max_faces: int | None = None,
    *,
    sort_by_x: bool = False,
) -> tuple[list[tuple[int, int, int, int]], int, bool]:
    """Filter raw YuNet rows with identical thresholds, landmark geometry checks, and NMS."""
    if detections is None or det_width <= 0 or det_height <= 0 or orig_width <= 0 or orig_height <= 0:
        return [], 0, False

    inv_x = orig_width / float(det_width)
    inv_y = orig_height / float(det_height)

    candidates: list[tuple[float, tuple[int, int, int, int]]] = []
    min_side = max(24, int(round(min(orig_width, orig_height) * 0.012)))
    for row in detections:
        x = int(round(float(row[0]) * inv_x))
        y = int(round(float(row[1]) * inv_y))
        w = int(round(float(row[2]) * inv_x))
        h = int(round(float(row[3]) * inv_y))
        score = float(row[14])
        if score < 0.60 or w < min_side or h < min_side:
            continue
        if min(w, h) < 32 and score < 0.65:
            continue

        landmarks = np.asarray(row[4:14], dtype=np.float32).reshape(5, 2)
        if inv_x != 1.0 or inv_y != 1.0:
            landmarks = landmarks * np.asarray([inv_x, inv_y], dtype=np.float32)
        eye_right, eye_left, nose, mouth_right, mouth_left = landmarks
        eye_distance = float(np.linalg.norm(eye_left - eye_right))
        eye_mid_y = float((eye_right[1] + eye_left[1]) * 0.5)
        mouth_y = float((mouth_right[1] + mouth_left[1]) * 0.5)
        if eye_distance < 0.12 * w or eye_distance > 1.05 * w:
            continue
        if abs(float(eye_right[1] - eye_left[1])) > 0.45 * h:
            continue
        if nose[1] < eye_mid_y - 0.15 * h or nose[1] > eye_mid_y + 0.95 * h:
            continue
        if mouth_y < nose[1] - 0.25 * h or mouth_y > nose[1] + 0.95 * h:
            continue
        if w / float(h) < 0.55 or w / float(h) > 1.80:
            continue

        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(orig_width, x + w), min(orig_height, y + h)
        w, h = x2 - x1, y2 - y1
        if w < min_side or h < min_side:
            continue
        candidates.append((score, (x1, y1, w, h)))

    candidates.sort(key=lambda item: item[0], reverse=True)
    kept: list[tuple[float, tuple[int, int, int, int]]] = []
    for score, box in candidates:
        x, y, w, h = box
        duplicate = False
        for _, prior in kept:
            px, py, pw, ph = prior
            ix = max(0, min(x + w, px + pw) - max(x, px))
            iy = max(0, min(y + h, py + ph) - max(y, py))
            intersection = ix * iy
            if not intersection:
                continue
            cx, cy = x + 0.5 * w, y + 0.5 * h
            pcx, pcy = px + 0.5 * pw, py + 0.5 * ph
            center_inside = (px <= cx <= px + pw and py <= cy <= py + ph) or (
                x <= pcx <= x + w and y <= pcy <= y + h
            )
            union = w * h + pw * ph - intersection
            smaller = min(w * h, pw * ph)
            if (
                intersection / float(union) > 0.28
                or intersection / float(smaller) > 0.45
                or (center_inside and intersection / float(smaller) > 0.25)
            ):
                duplicate = True
                break
        if not duplicate:
            kept.append((score, box))

    total_detected = len(kept)
    truncated = max_faces is not None and total_detected > max_faces
    if truncated:
        # Prioritize largest / highest-confidence faces when exceeding cap.
        kept.sort(key=lambda item: (item[1][2] * item[1][3], item[0]), reverse=True)
        kept = kept[:max_faces]

    faces = [box for _, box in kept]
    faces.sort(key=(lambda box: (box[0], box[1])) if sort_by_x else (lambda box: (box[1], box[0])))
    return faces, total_detected, truncated


def detect_faces_with_meta(
    image: Image.Image,
    *,
    detector=None,
    lock: threading.Lock | None = None,
    max_detect_side: int = MAX_DETECT_SIDE,
    max_faces: int | None = None,
    root: Path | None = None,
    registry: dict[str, Any] | None = None,
) -> tuple[list[tuple[int, int, int, int]], int, bool]:
    """Unified YuNet face detection returning (selected_boxes, total_detected, truncated)."""
    det = detector if detector is not None else get_cached_detector(root, registry)
    det_lock = lock if lock is not None else _YUNET_LOCK
    if det is None:
        all_boxes = _haar_fallback_boxes(image)
        total = len(all_boxes)
        if max_faces is not None and total > max_faces:
            prioritized = sorted(all_boxes, key=lambda b: b[2] * b[3], reverse=True)[:max_faces]
            prioritized.sort(key=lambda b: (b[1], b[0]))
            return prioritized, total, True
        return sorted(all_boxes, key=lambda b: (b[1], b[0])), total, False

    if not hasattr(det, "setInputSize"):
        all_boxes = [tuple(int(v) for v in b) for b in det.detect(image)]
        total = len(all_boxes)
        if max_faces is not None and total > max_faces:
            prioritized = sorted(all_boxes, key=lambda b: b[2] * b[3], reverse=True)[:max_faces]
            prioritized.sort(key=lambda b: (b[1], b[0]))
            return prioritized, total, True
        return sorted(all_boxes, key=lambda b: (b[1], b[0])), total, False

    orig_width, orig_height = image.size
    if orig_height <= 0 or orig_width <= 0:
        return [], 0, False

    max_dim = max(orig_width, orig_height)
    if max_dim > max_detect_side:
        scale = float(max_detect_side) / float(max_dim)
        det_width = max(2, int(round(orig_width * scale)))
        det_height = max(2, int(round(orig_height * scale)))
        det_image = image.resize((det_width, det_height), Image.Resampling.BILINEAR)
    else:
        det_width, det_height = orig_width, orig_height
        det_image = image

    rgb_img = det_image if det_image.mode == "RGB" else det_image.convert("RGB")
    bgr = cv2.cvtColor(np.asarray(rgb_img, dtype=np.uint8), cv2.COLOR_RGB2BGR)
    try:
        with det_lock:
            det.setInputSize((det_width, det_height))
            _, detections = det.detect(bgr)
    except cv2.error:
        return [], 0, False

    return _filter_yunet_detections(detections, det_width, det_height, orig_width, orig_height, max_faces=max_faces)


def detect_faces_bgr_with_meta(
    bgr: np.ndarray,
    *,
    detector=None,
    lock: threading.Lock | None = None,
    max_detect_side: int = MAX_DETECT_SIDE,
    max_faces: int | None = None,
    root: Path | None = None,
    registry: dict[str, Any] | None = None,
) -> tuple[list[tuple[int, int, int, int]], int, bool]:
    """Zero-PIL-copy YuNet detection on a BGR ndarray using canonical thresholds and NMS."""
    if bgr is None or bgr.size == 0:
        return [], 0, False
    det = detector if detector is not None else get_cached_detector(root, registry)
    det_lock = lock if lock is not None else _YUNET_LOCK
    if det is None or not hasattr(det, "setInputSize"):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return detect_faces_with_meta(
            Image.fromarray(rgb, mode="RGB"),
            detector=det,
            lock=det_lock,
            max_detect_side=max_detect_side,
            max_faces=max_faces,
            root=root,
            registry=registry,
        )

    orig_height, orig_width = int(bgr.shape[0]), int(bgr.shape[1])
    if orig_height <= 0 or orig_width <= 0:
        return [], 0, False

    max_dim = max(orig_width, orig_height)
    if max_dim > max_detect_side:
        scale = float(max_detect_side) / float(max_dim)
        det_width = max(2, int(round(orig_width * scale)))
        det_height = max(2, int(round(orig_height * scale)))
        det_bgr = cv2.resize(bgr, (det_width, det_height), interpolation=cv2.INTER_LINEAR)
    else:
        det_width, det_height = orig_width, orig_height
        det_bgr = bgr

    try:
        with det_lock:
            det.setInputSize((det_width, det_height))
            _, detections = det.detect(det_bgr)
    except cv2.error:
        return [], 0, False

    return _filter_yunet_detections(
        detections,
        det_width,
        det_height,
        orig_width,
        orig_height,
        max_faces=max_faces,
        sort_by_x=True,
    )


def detect_faces_shared(
    image: Image.Image,
    *,
    detector=None,
    lock: threading.Lock | None = None,
    max_detect_side: int = MAX_DETECT_SIDE,
    root: Path | None = None,
    registry: dict[str, Any] | None = None,
) -> list[tuple[int, int, int, int]]:
    """Return sorted face bounding boxes using the canonical shared detector."""
    boxes, _, _ = detect_faces_with_meta(
        image,
        detector=detector,
        lock=lock,
        max_detect_side=max_detect_side,
        max_faces=None,
        root=root,
        registry=registry,
    )
    return boxes


def preprocess_clientscan_face(face_image: Image.Image) -> np.ndarray:
    """Convert face crop to (3, 224, 224) ImageNet-normalized float32 CHW array."""
    rgb_img = face_image if face_image.mode == "RGB" else face_image.convert("RGB")
    if rgb_img.width <= 0 or rgb_img.height <= 0:
        raise ValueError("The detected face crop is empty.")
    resized = rgb_img.resize((224, 224), Image.Resampling.BICUBIC)
    pixels = np.asarray(resized, dtype=np.float32) / 255.0
    return np.ascontiguousarray(((pixels - _IMAGENET_MEAN) / _IMAGENET_STD).transpose(2, 0, 1))


def decode_clientscan_logits(age_logits_row, gender_logits_row) -> dict[str, Any]:
    """Decode one face's AgeVision ONNX logits identically to predict_clientscan_face."""
    age_vec = np.asarray(age_logits_row, dtype=np.float32).reshape(-1)
    gender_vec = np.asarray(gender_logits_row, dtype=np.float32).reshape(-1)
    if age_vec.size != 100 or gender_vec.size != 2:
        raise ValueError("AgeVision AI returned unexpected prediction dimensions.")

    age_probabilities = 1.0 / (1.0 + np.exp(-np.clip(age_vec, -88.0, 88.0)))
    estimated_age = float(np.clip(age_probabilities.sum(), 0.0, 100.0))

    cumulative_age = np.minimum.accumulate(np.clip(age_probabilities, 0.0, 1.0))
    age_distribution = np.concatenate((
        [1.0 - cumulative_age[0]],
        cumulative_age[:-1] - cumulative_age[1:],
        [cumulative_age[-1]],
    ))
    age_distribution = np.clip(age_distribution, 0.0, 1.0)
    distribution_total = float(age_distribution.sum())
    if distribution_total > 0.0:
        age_distribution /= distribution_total

    age = int(round(estimated_age))
    lower_age, upper_age = max(0, age - 5), min(100, age + 5)
    age_confidence = float(age_distribution[lower_age:upper_age + 1].sum() * 100.0)

    shifted = gender_vec - float(np.max(gender_vec))
    gender_probabilities = np.exp(shifted)
    gender_probabilities /= max(float(gender_probabilities.sum()), 1e-12)
    gender_index = int(np.argmax(gender_probabilities))
    gender = "Male" if gender_index == 1 else "Female"
    confidence = float(gender_probabilities[gender_index] * 100.0)

    return {
        "gender": gender,
        "gender_confidence": round(confidence, 1),
        "age": age,
        "age_raw": round(estimated_age, 2),
        "age_group": get_age_group(age),
        "age_confidence": round(age_confidence, 1),
        "age_consistent": None,
        "model_backend": "AgeVision AI",
    }


def preprocess_gra_net_face(face_image: Image.Image, size: tuple[int, int] = (32, 32)) -> np.ndarray:
    """Convert face crop to (H, W, 3) float32 [0, 1] array matching preprocess_face()."""
    if face_image.mode != "RGB":
        face_image = face_image.convert("RGB")
    resized = face_image.resize(size)
    return np.asarray(resized, dtype=np.float32) / 255.0


def decode_gra_net_outputs(
    gender_probs_row,
    age_class_probs_row,
    regression_val,
    *,
    paper_age_head: bool = False,
    research_age_head: bool = False,
) -> dict[str, Any]:
    """Decode one face's GRA_Net outputs identically to predict_face()."""
    gender_probs = np.nan_to_num(
        np.asarray(gender_probs_row, dtype=np.float32).flatten(),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    gender_index = classify_gender_probabilities(gender_probs)
    gender_confidence = float(gender_probs[gender_index]) * 100.0
    gender = "Male" if gender_index == 0 else "Female"
    gender_status = "Uncertain" if gender_confidence < 55 else gender

    age_class_probs = np.nan_to_num(
        np.asarray(age_class_probs_row, dtype=np.float32).flatten(),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    age_class_index = int(np.argmax(age_class_probs))
    age_confidence = float(age_class_probs[age_class_index]) * 100.0
    class_low = age_class_index * 10
    class_high = class_low + 9

    regression_value = float(np.nan_to_num(float(regression_val), nan=25.0, posinf=116.0, neginf=0.0))
    if paper_age_head:
        remainder = float(np.clip(regression_value * 9.0, 0.0, 9.0))
        estimated_age = float(np.clip(class_low + remainder, 0.0, 116.0))
        regression_inside_class = True
    elif research_age_head:
        estimated_age = float(np.clip(regression_value * 116.0, 0.0, 116.0))
        regression_inside_class = class_low <= estimated_age <= class_high
    else:
        regression_value = float(np.clip(regression_value, 0, 116))
        estimated_age = regression_value
        regression_inside_class = class_low <= estimated_age <= class_high

    final_age_confidence = age_confidence if regression_inside_class else min(age_confidence, 50.0)
    final_age = int(np.clip(int(round(estimated_age)), 0, 116))
    return {
        "gender": gender,
        "gender_display": gender_status,
        "gender_confidence": round(gender_confidence, 1),
        "age": final_age,
        "age_raw": round(estimated_age, 2),
        "age_group": get_age_group(final_age),
        "age_class": age_class_index,
        "age_class_range": f"{class_low}-{class_high}",
        "age_confidence": round(final_age_confidence, 1),
        "age_consistent": regression_inside_class,
    }


def _invoke_keras_model(model, batch_arr: np.ndarray):
    """Run direct Keras forward pass when callable without retracing; fall back to .predict()."""
    if callable(model):
        try:
            return model(batch_arr, training=False)
        except TypeError:
            pass
    return model.predict(batch_arr, batch_size=len(batch_arr), verbose=0)


def predict_faces_chunked(
    image: Image.Image,
    boxes: list[tuple[int, int, int, int]],
    backend: str,
    *,
    decode_ms: float = 0.0,
    detection_ms: float = 0.0,
    batch_size: int = BATCH_SIZE,
    deadline_monotonic: float | None = None,
    cancel_check: Callable[[], bool] | None = None,
    progress_cb: Callable[[int, int], None] | None = None,
    root: Path | None = None,
    registry: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run chunked/batched age & gender inference with cancel & inter-chunk budget checks."""
    total = len(boxes)
    results: list[tuple[tuple[int, int, int, int], dict[str, Any]]] = []
    partial_timed_out = False
    cancelled = False

    if total == 0:
        return {"results": results, "partial_timed_out": False, "cancelled": False}

    if backend == "clientscan":
        session, input_name = get_cached_agevision_engine(root, registry)
        # Process ONNX in L3-cache-optimal single-face passes inside progress/budget chunks.
        chunk_len = max(1, min(int(batch_size), 8))
        for start in range(0, total, chunk_len):
            if cancel_check is not None and cancel_check():
                cancelled = True
                break
            if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
                partial_timed_out = True
                break

            chunk_boxes = boxes[start:start + chunk_len]
            for box in chunk_boxes:
                if cancel_check is not None and cancel_check():
                    cancelled = True
                    break
                face_started = time.perf_counter()
                face_crop = crop_with_padding(image, box, padding=0.10)
                chw = preprocess_clientscan_face(face_crop)
                tensor = np.ascontiguousarray(chw[None, ...], dtype=np.float32)
                age_logits, gender_logits = session.run(None, {input_name: tensor})
                age_arr = np.asarray(age_logits, dtype=np.float32).reshape(1, -1)
                gender_arr = np.asarray(gender_logits, dtype=np.float32).reshape(1, -1)
                pred = decode_clientscan_logits(age_arr[0], gender_arr[0])
                pred["timing_ms"] = {
                    "decode": round(decode_ms, 2),
                    "detection": round(detection_ms, 2),
                    "face_crop_and_prediction": round((time.perf_counter() - face_started) * 1000.0, 2),
                }
                results.append((tuple(box), pred))
            if cancelled:
                break
            if progress_cb is not None:
                progress_cb(len(results), total)
        return {"results": results, "partial_timed_out": partial_timed_out, "cancelled": cancelled}

    model = get_cached_gra_net_engine(root, registry)
    input_shape = getattr(model, "input_shape", (None, 32, 32, 3))
    if isinstance(input_shape, list):
        input_shape = input_shape[0]
    model_size = tuple(int(value) for value in input_shape[1:3])
    paper_head = "age_remainder" in getattr(model, "output_names", [])
    research_head = getattr(model, "name", "") == "ResearchAgeGenderMobileNetV3"

    chunk_len = max(1, int(batch_size))
    for start in range(0, total, chunk_len):
        if cancel_check is not None and cancel_check():
            cancelled = True
            break
        if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
            partial_timed_out = True
            break

        chunk_boxes = boxes[start:start + chunk_len]
        batch_started = time.perf_counter()
        batch_imgs = [
            preprocess_gra_net_face(crop_with_padding(image, box, padding=0.20), size=model_size)
            for box in chunk_boxes
        ]
        x_batch = np.ascontiguousarray(np.stack(batch_imgs, axis=0), dtype=np.float32)

        with _GRA_INFER_LOCK:
            outputs = _invoke_keras_model(model, x_batch)
        if len(outputs) < 3:
            raise RuntimeError("The local GRA_Net model returned incomplete outputs.")

        gender_out = np.asarray(outputs[0], dtype=np.float32)
        age_class_out = np.asarray(outputs[1], dtype=np.float32)
        reg_out = np.asarray(outputs[2], dtype=np.float32).reshape(len(chunk_boxes), -1)
        per_face_ms = ((time.perf_counter() - batch_started) * 1000.0) / float(len(chunk_boxes))

        for idx, box in enumerate(chunk_boxes):
            pred = decode_gra_net_outputs(
                gender_out[idx],
                age_class_out[idx],
                reg_out[idx][0],
                paper_age_head=paper_head,
                research_age_head=research_head,
            )
            pred["timing_ms"] = {
                "decode": round(decode_ms, 2),
                "detection": round(detection_ms, 2),
                "face_crop_and_prediction": round(per_face_ms, 2),
            }
            results.append((tuple(box), pred))

        if progress_cb is not None:
            progress_cb(len(results), total)

    return {"results": results, "partial_timed_out": partial_timed_out, "cancelled": cancelled}


def is_oom_error(exc: Exception) -> bool:
    """Return True when an exception represents CPU/GPU allocation exhaustion."""
    if isinstance(exc, MemoryError):
        return True
    name = type(exc).__name__.lower()
    if "resourceexhausted" in name or "memory" in name:
        return True
    msg = str(exc).lower()
    return any(
        token in msg
        for token in (
            "out of memory",
            "insufficient memory",
            "failed to allocate",
            "not enough memory",
            "memory allocation",
            "oom",
        )
    )


def downscale_image_for_oom(image: Image.Image, *, factor: float = 0.5, max_side: int = 1200) -> Image.Image:
    """Release memory pressure by downscaling an oversized image in-memory."""
    w, h = image.size
    target_max = max(320, min(max_side, int(round(max(w, h) * factor))))
    scale = min(1.0, float(target_max) / float(max(1, max(w, h))))
    if scale >= 1.0:
        return image.copy()
    nw = max(64, int(round(w * scale)))
    nh = max(64, int(round(h * scale)))
    return image.resize((nw, nh), Image.Resampling.BILINEAR)


def classify_error_message(exc: Exception) -> tuple[str, str]:
    """Return (error_code, clear actionable user message) without generic masking."""
    if isinstance(exc, GroupCancelledError):
        return "cancelled", "Analysis cancelled by user."
    if isinstance(exc, ImageValidationError):
        msg = str(exc)
        low = msg.lower()
        if "exceeds" in low or "large" in low:
            return "oversized_image", msg
        if "supported image" in low or "format" in low:
            return "corrupt_image", msg
        return "invalid_image", msg
    if isinstance(exc, TimeoutError):
        return "timeout", str(exc)
    if is_oom_error(exc):
        return (
            "out_of_memory",
            "Out of memory while processing this image even after automatic downscaling. Try a smaller photo or close other heavy apps.",
        )
    msg = str(exc).strip()
    low = msg.lower()
    if "not installed locally" in low or "could not be found" in low or "not available" in low or "could not be loaded" in low:
        from services.model_diagnostics import redact_sensitive_text
        return "model_unavailable", redact_sensitive_text(msg)
    return "inference_error", "Group inference could not complete due to a processing error."


def _default_draw_detections(
    image: Image.Image,
    faces: list[tuple[int, int, int, int]],
    predictions: list[dict[str, Any]] | None = None,
) -> Image.Image:
    output = image.copy()
    draw = ImageDraw.Draw(output)
    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except Exception:
        font = ImageFont.load_default()
    for i, box in enumerate(faces, start=1):
        x, y, w, h = box
        draw.rectangle([x, y, x + w, y + h], outline=(0, 255, 120), width=4)
        if predictions and i - 1 < len(predictions):
            pred = predictions[i - 1]
            label = (
                f"Face {i} | {pred['gender']} | {pred['age']} yrs"
                + (f" | {pred['emotion']}" if pred.get("emotion") else "")
            )
        else:
            label = f"Face {i}"
        bbox = draw.textbbox((0, 0), label, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        label_y = max(0, y - th - 10)
        draw.rectangle([x, label_y, x + tw + 12, label_y + th + 8], fill=(0, 255, 120))
        draw.text((x + 6, label_y + 3), label, fill=(0, 0, 0), font=font)
    return output


def build_group_annotated_media(
    image: Image.Image,
    predicted_boxes: list[tuple[int, int, int, int]],
    predictions: list[dict[str, Any]],
    draw_fn: Callable | None = None,
    *,
    max_side: int = MAX_DETECT_SIDE,
    jpeg_quality: int = 85,
    thumb_size: int = THUMB_SIZE,
) -> tuple[Image.Image, bytes, list[str]]:
    """Build capped-resolution annotated JPEG bytes, preview image, and compact crop data URIs."""
    from ui.face_select import image_to_base64_data_uri

    painter = draw_fn or _default_draw_detections
    ow, oh = image.size
    ann_scale = min(1.0, float(max_side) / float(max(1, max(ow, oh))))
    if ann_scale < 1.0:
        ann_base = image.resize(
            (max(1, int(round(ow * ann_scale))), max(1, int(round(oh * ann_scale)))),
            Image.Resampling.BILINEAR,
        )
        ann_boxes = [
            (
                int(round(bx * ann_scale)),
                int(round(by * ann_scale)),
                max(1, int(round(bw * ann_scale))),
                max(1, int(round(bh * ann_scale))),
            )
            for (bx, by, bw, bh) in predicted_boxes
        ]
    else:
        ann_base = image
        ann_boxes = predicted_boxes

    annotated = painter(ann_base, ann_boxes, predictions)
    if annotated.mode != "RGB":
        annotated = annotated.convert("RGB")

    preview_scale = min(1.0, 850.0 / float(max(1, annotated.width)), 600.0 / float(max(1, annotated.height)))
    if preview_scale < 1.0:
        preview_image = annotated.resize(
            (max(1, int(round(annotated.width * preview_scale))), max(1, int(round(annotated.height * preview_scale)))),
            Image.Resampling.LANCZOS,
        )
    else:
        preview_image = annotated.copy()

    jpeg_buffer = io.BytesIO()
    annotated.save(jpeg_buffer, format="JPEG", quality=int(jpeg_quality))
    annotated_jpeg = jpeg_buffer.getvalue()
    del annotated
    if ann_base is not image:
        del ann_base

    crop_uris: list[str] = []
    target_dim = float(max(32, int(thumb_size)))
    for face in predicted_boxes:
        face_crop = crop_with_padding(image, face, padding=0.20)
        c_scale = min(1.0, target_dim / float(max(1, face_crop.width)), target_dim / float(max(1, face_crop.height)))
        if c_scale < 1.0:
            face_crop = face_crop.resize(
                (max(1, int(round(face_crop.width * c_scale))), max(1, int(round(face_crop.height * c_scale)))),
                Image.Resampling.BILINEAR,
            )
        crop_uris.append(image_to_base64_data_uri(face_crop, "JPEG"))

    return preview_image, annotated_jpeg, crop_uris


def run_group_analysis_job(
    image_bytes: bytes,
    selected_backend: str,
    *,
    include_emotion: bool = False,
    emotion_mode: str = STANDARD,
    time_budget_s: float = JOB_TIME_BUDGET_S,
    max_faces: int = MAX_FACES,
    batch_size: int = BATCH_SIZE,
    max_detect_side: int = MAX_DETECT_SIDE,
    thumb_size: int = THUMB_SIZE,
    cancel_check: Callable[[], bool] | None = None,
    progress_cb: Callable[[str, int, int, str], None] | None = None,
    draw_fn: Callable | None = None,
    root: Path | None = None,
    registry: dict[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, str, str | None]:
    """Execute full resilient Group Analysis with chunked progress, cancel, 180s partial budget & OOM retry."""
    resolved_root = _root_path(root)
    cfg = load_config(resolved_root)
    reg = _registry(resolved_root, registry)
    deadline = time.monotonic() + float(time_budget_s)
    warnings_list: list[str] = []

    def _emit(stage_key: str, done: int, total: int, message: str) -> None:
        if progress_cb is not None:
            progress_cb(stage_key, done, total, message)

    def _check_cancel() -> None:
        if cancel_check is not None and cancel_check():
            raise GroupCancelledError("Analysis cancelled.")

    _emit("detecting", 0, 1, "Detecting faces…")
    try:
        t_dec = time.perf_counter()
        image = decode_image(image_bytes, max_bytes=cfg.max_upload_bytes, max_pixels=cfg.max_image_pixels)
        decode_ms = (time.perf_counter() - t_dec) * 1000.0
    except Exception as exc:
        code, msg = classify_error_message(exc)
        return None, ("cancelled" if code == "cancelled" else "error"), msg

    oom_downscaled = False
    work_image = image

    for attempt in range(2):
        try:
            _check_cancel()
            _emit("detecting", 0, 1, "Detecting faces…")
            t_det = time.perf_counter()
            faces, total_detected, truncated = detect_faces_with_meta(
                work_image,
                max_detect_side=max_detect_side,
                max_faces=max_faces,
                root=resolved_root,
                registry=reg,
            )
            detection_ms = (time.perf_counter() - t_det) * 1000.0
            if len(faces) == 0:
                return None, "no_face", "0 faces detected. Try a clearer group photo with visible faces."

            total_to_analyze = len(faces)
            _emit("analyzing", 0, total_to_analyze, f"Analyzing faces 0/{total_to_analyze}…")

            def _face_progress(done: int, tot: int) -> None:
                _emit("analyzing", done, tot, f"Analyzing faces {done}/{tot}…")

            with inference_slot(timeout_s=max(5.0, deadline - time.monotonic())):
                age_out = predict_faces_chunked(
                    work_image,
                    faces,
                    selected_backend,
                    decode_ms=decode_ms,
                    detection_ms=detection_ms,
                    batch_size=batch_size,
                    deadline_monotonic=deadline,
                    cancel_check=cancel_check,
                    progress_cb=_face_progress,
                    root=resolved_root,
                    registry=reg,
                )

            if age_out["cancelled"]:
                return None, "cancelled", "Analysis cancelled."

            analysis_results = age_out["results"]
            partial_timed_out = bool(age_out["partial_timed_out"])
            if not analysis_results and partial_timed_out:
                raise TimeoutError(
                    f"Processing timed out after {int(round(time_budget_s))} seconds before finishing a face batch."
                )

            predicted_boxes = [box for box, _ in analysis_results]
            predictions = [pred for _, pred in analysis_results]
            if partial_timed_out:
                warnings_list.append(
                    f"Time budget ({int(round(time_budget_s))}s) reached — returning partial results for {len(predictions)} of {total_to_analyze} faces."
                )

            emotion_results: list[dict[str, Any]] = []
            emotion_hash = None
            emotion_error = None
            if include_emotion and predicted_boxes and not partial_timed_out and time.monotonic() < deadline:
                _emit("emotion", 0, len(predicted_boxes), f"Estimating expressions 0/{len(predicted_boxes)}…")
                try:
                    predictor, emotion_hash = get_cached_emotion_predictor(resolved_root, reg)
                    norm_boxes = tuple(tuple(int(v) for v in b) for b in predicted_boxes)
                    with inference_slot(timeout_s=max(2.0, deadline - time.monotonic())):
                        emotion_results = predictor.predict(
                            work_image,
                            mode=emotion_mode,
                            boxes=norm_boxes,
                            batch_size=max(1, int(batch_size)),
                            progress_cb=lambda d, t: _emit("emotion", d, t, f"Estimating expressions {d}/{t}…"),
                            cancel_check=cancel_check,
                            deadline_monotonic=deadline,
                        )
                    if cancel_check is not None and cancel_check():
                        return None, "cancelled", "Analysis cancelled."
                    if len(emotion_results) != len(predicted_boxes):
                        if time.monotonic() >= deadline:
                            emotion_error = "Time budget reached while estimating facial expressions; showing age/gender results."
                        else:
                            emotion_error = "Emotion results did not match all detected face boxes."
                except Exception:
                    logging.getLogger("age_gender_ai.expression").exception("group_expression_failed")
                    emotion_error = "Facial expression estimation is temporarily unavailable. Please try again."
            elif include_emotion and (partial_timed_out or time.monotonic() >= deadline):
                emotion_error = "Skipped expression analysis because the job time budget was reached."

            _check_cancel()
            _emit("building", 1, 1, "Building results…")

            _, image_flags, _ = image_quality(
                work_image,
                dark_threshold=cfg.dark_luminance_threshold,
                bright_threshold=cfg.bright_luminance_threshold,
            )
            for idx, box in enumerate(predicted_boxes):
                fq = face_quality(work_image, box, min_blur_variance=cfg.blur_variance_threshold)
                pred = predictions[idx]
                pred["quality_score"] = fq.score
                pred["quality_flags"] = fq.flags
                pred["uncertain"] = prediction_uncertain(
                    pred,
                    fq,
                    gender_threshold=cfg.gender_uncertain_below,
                    age_threshold=cfg.age_confidence_uncertain_below,
                )

            preview_image, annotated_jpeg, crop_uris = build_group_annotated_media(
                work_image,
                predicted_boxes,
                predictions,
                draw_fn=draw_fn,
                max_side=max_detect_side,
                jpeg_quality=85,
                thumb_size=thumb_size,
            )
            export_rows = result_rows(
                predicted_boxes,
                predictions,
                emotion_results if include_emotion and not emotion_error else None,
            )
            bundle = {
                "preview_image": preview_image,
                "annotated_jpeg": annotated_jpeg,
                "annotated_png": annotated_jpeg,  # backwards-compatible alias if read by older callers
                "predicted_boxes": predicted_boxes,
                "predictions": predictions,
                "crop_previews": [],
                "crop_uris": crop_uris,
                "export_rows": export_rows,
                "export_csv": csv_bytes(export_rows),
                "export_json": json_bytes(export_rows),
                "export_pdf": pdf_report(export_rows),
                "image_flags": image_flags,
                "emotion_results": emotion_results,
                "emotion_hash": emotion_hash,
                "emotion_error": emotion_error,
                "truncated": truncated,
                "total_detected": total_detected,
                "max_faces": max_faces,
                "partial_timed_out": partial_timed_out,
                "oom_downscaled": oom_downscaled,
                "warnings": warnings_list,
            }
            return bundle, "results", None
        except GroupCancelledError:
            return None, "cancelled", "Analysis cancelled."
        except Exception as exc:
            if attempt == 0 and is_oom_error(exc):
                LOGGER.warning("group_oom_auto_downscale size=%s", work_image.size)
                gc.collect()
                work_image = downscale_image_for_oom(work_image, factor=0.5, max_side=min(1200, max_detect_side))
                oom_downscaled = True
                warnings_list.append("High memory usage detected — image was automatically downscaled once and re-analyzed.")
                continue
            code, msg = classify_error_message(exc)
            LOGGER.error("group_pipeline_failed code=%s error_type=%s", code, type(exc).__name__)
            return None, "error", msg

    return None, "error", "Out of memory while analyzing this image. Try a smaller image."
