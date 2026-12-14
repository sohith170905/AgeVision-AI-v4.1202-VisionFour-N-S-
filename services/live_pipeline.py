"""Fast, single-latest-frame CPU live pipeline shared by Streamlit and FastAPI."""
from __future__ import annotations

from collections import deque, OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache
import gc
import logging
import os
from pathlib import Path
import threading
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image

from core.config import MAX_FACES, load_config
from core.model_registry import load_registry
from services.analysis import get_inference_semaphore
from services.face_pipeline import (
    crop_with_padding,
    decode_clientscan_logits,
    decode_gra_net_outputs,
    detect_faces_bgr_with_meta,
    detect_faces_with_meta,
    get_cached_agevision_engine,
    get_cached_detector,
    get_cached_emotion_predictor,
    get_cached_gra_net_engine,
    preprocess_clientscan_face,
    preprocess_gra_net_face,
)
from services.live_timing import get_live_timing_tracker
from services.tracking import TemporalFaceTracker, iou
from services.uploads import ImageValidationError, decode_live_frame_bgr

LOGGER = logging.getLogger("agevision.live_pipeline")
ROOT = Path(__file__).resolve().parents[1]

# Tunable Live Stream constants
LIVE_MIN_SHORT_SIDE = int(os.getenv("AGEVISION_LIVE_MIN_SHORT_SIDE", "480"))
LIVE_MAX_SEND_SIDE = LIVE_MIN_SHORT_SIDE
LIVE_DETECT_MAX_SIDE = int(os.getenv("AGEVISION_LIVE_DETECT_MAX_SIDE", "512"))
LIVE_MAX_FACES = int(os.getenv("AGEVISION_LIVE_MAX_FACES", "15"))
LIVE_JPEG_QUALITY = float(os.getenv("AGEVISION_LIVE_JPEG_QUALITY", "0.65"))
LIVE_REQUEST_TIMEOUT_MS = int(os.getenv("AGEVISION_LIVE_REQUEST_TIMEOUT_MS", "2500"))
LIVE_BOX_HIDE_STALE_MS = int(os.getenv("AGEVISION_LIVE_BOX_HIDE_MS", "1200"))
LIVE_TRACK_TTL_S = float(os.getenv("AGEVISION_LIVE_TRACK_TTL_S", "4.0"))
LIVE_ATTR_FRAME_INTERVAL = int(os.getenv("AGEVISION_LIVE_ATTR_FRAME_INTERVAL", "5"))
LIVE_ATTR_INTERVAL_S = float(os.getenv("AGEVISION_LIVE_ATTR_INTERVAL_S", "3.0"))
LIVE_EMOTION_INTERVAL_S = float(os.getenv("AGEVISION_LIVE_EMOTION_INTERVAL_S", "3.0"))
NATIVE_EXPRESSION_INTERVAL_S = 0.12
NATIVE_EXPRESSION_MAX_AGE_S = 0.85
NATIVE_DETECT_INTERVAL_S = 0.10
LIVE_PROFILE = os.getenv("AGEVISION_LIVE_PROFILE") == "1"
LIVE_ADAPTIVE_DETECT_MS = float(os.getenv("AGEVISION_LIVE_ADAPTIVE_DETECT_MS", "35.0"))
LIVE_BOX_CHANGE_RATIO = float(os.getenv("AGEVISION_LIVE_BOX_CHANGE_RATIO", "0.20"))
LIVE_ATTR_BUDGET_S = float(os.getenv("AGEVISION_LIVE_ATTR_BUDGET_S", "5.0"))
LIVE_RUNTIME_ACCEL_ENV = "AGEVISION_LIVE_USE_RUNTIME_ONNX"
LIVE_RUNTIME_ONNX_REL = Path("models") / "runtime" / "faceage_live_runtime.onnx"
LIVE_RUNTIME_MAX_BODY_BYTES = 4 * 1024 * 1024

_TF_RUNNERS_LOCK = threading.Lock()
_GRA_TF_RUNNERS: dict[int, Any] = {}
_EMO_TF_RUNNERS: dict[int, Any] = {}
_WARMUP_LOCK = threading.Lock()
_WARMED_KEYS: set[str] = set()
_RUNTIME_SESSION_LOCK = threading.Lock()


def _runtime_accel_enabled() -> bool:
    raw = os.getenv(LIVE_RUNTIME_ACCEL_ENV, "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


@lru_cache(maxsize=2)
def _cached_runtime_agevision_session(model_path_str: str, expected_sha256: str):
    from core.model_registry import verify_model_checksum

    verify_model_checksum(Path(model_path_str), expected_sha256, label="AgeVision Runtime ONNX")
    import onnxruntime as ort
    from services.analysis import configure_onnx_session_options

    opts = configure_onnx_session_options(ort)
    providers = ["CPUExecutionProvider"]
    session = ort.InferenceSession(model_path_str, sess_options=opts, providers=providers)
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if len(inputs) != 1 or len(outputs) != 2:
        raise RuntimeError("Runtime ONNX copy has unexpected I/O layout.")
    return session, inputs[0].name


def get_live_agevision_engine(root: Path | None = None, registry: dict[str, Any] | None = None):
    """Return optional verified runtime ONNX copy if enabled & present, else protected original."""
    resolved_root = Path(root or ROOT).resolve()
    if _runtime_accel_enabled():
        from core.model_registry import load_registry, resolve_model_path

        candidate = resolve_model_path(resolved_root, {"path": LIVE_RUNTIME_ONNX_REL.as_posix()})
        if candidate.is_file():
            reg = registry if registry is not None else load_registry(resolved_root)
            models = reg.get("models", {})
            expected_sha = (
                models.get("agevision_live_runtime", {}).get("sha256")
                or models.get("agevision_onnx", {}).get("sha256")
                or ""
            )
            with _RUNTIME_SESSION_LOCK:
                return _cached_runtime_agevision_session(str(candidate), str(expected_sha))
    return get_cached_agevision_engine(resolved_root, registry)


def _get_gra_net_tf_runner(model):
    """Compile once with @tf.function(reduce_retracing=True) for ~8x faster single-face TF CPU inference."""
    key = id(model)
    with _TF_RUNNERS_LOCK:
        cached = _GRA_TF_RUNNERS.get(key)
        if cached is not None:
            return cached
        if not callable(model):
            return None
        try:
            import tensorflow as tf

            @tf.function(reduce_retracing=True)
            def _run(x):
                return model(x, training=False)

            _GRA_TF_RUNNERS[key] = _run
            return _run
        except Exception:
            return None


def _get_emotion_tf_runner(model):
    """Compile single-crop emotion model forward pass with @tf.function(reduce_retracing=True)."""
    key = id(model)
    with _TF_RUNNERS_LOCK:
        cached = _EMO_TF_RUNNERS.get(key)
        if cached is not None:
            return cached
        if not callable(model):
            return None
        try:
            import tensorflow as tf

            @tf.function(input_signature=[tf.TensorSpec((None, 48, 48, 1), tf.float32)])
            def _run(x):
                return model(x, training=False)

            _EMO_TF_RUNNERS[key] = _run
            return _run
        except Exception:
            return None


def predict_live_gra_net_faces(image: Image.Image, boxes: list[tuple[int, int, int, int]], root: Path | None = None, registry: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Fast batched TF inference for GRA_Net in live mode without model.predict() overhead."""
    if not boxes:
        return []
    resolved_root = Path(root or ROOT).resolve()
    model = get_cached_gra_net_engine(resolved_root, registry)
    input_shape = getattr(model, "input_shape", (None, 32, 32, 3))
    if isinstance(input_shape, list):
        input_shape = input_shape[0]
    size = tuple(int(v) for v in input_shape[1:3])
    paper_head = "age_remainder" in getattr(model, "output_names", [])
    research_head = getattr(model, "name", "") == "ResearchAgeGenderMobileNetV3"

    batch = np.ascontiguousarray(
        np.stack([preprocess_gra_net_face(crop_with_padding(image, box, padding=0.20), size=size) for box in boxes], axis=0),
        dtype=np.float32,
    )
    runner = _get_gra_net_tf_runner(model)
    if runner is not None:
        outputs = runner(batch)
    elif callable(model):
        outputs = model(batch, training=False)
    else:
        outputs = model.predict(batch, batch_size=len(batch), verbose=0)

    gender_out = np.asarray(outputs[0], dtype=np.float32)
    age_cls_out = np.asarray(outputs[1], dtype=np.float32)
    reg_out = np.asarray(outputs[2], dtype=np.float32).reshape(len(boxes), -1)
    return [
        decode_gra_net_outputs(
            gender_out[i],
            age_cls_out[i],
            reg_out[i][0],
            paper_age_head=paper_head,
            research_age_head=research_head,
        )
        for i in range(len(boxes))
    ]


def predict_live_agevision_faces(
    image: Image.Image,
    boxes: list[tuple[int, int, int, int]],
    root: Path | None = None,
    registry: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Batched AgeVision ONNX inference running all due faces in a single session.run() call."""
    if not boxes:
        return []
    session, input_name = get_live_agevision_engine(root, registry)
    tensors = [
        preprocess_clientscan_face(crop_with_padding(image, box, padding=0.10))
        for box in boxes
    ]
    batch = np.ascontiguousarray(np.stack(tensors, axis=0), dtype=np.float32)
    age_logits, gender_logits = session.run(None, {input_name: batch})
    age_arr = np.asarray(age_logits, dtype=np.float32).reshape(len(boxes), -1)
    gender_arr = np.asarray(gender_logits, dtype=np.float32).reshape(len(boxes), -1)
    return [decode_clientscan_logits(age_arr[i], gender_arr[i]) for i in range(len(boxes))]


def predict_live_agevision_face(image: Image.Image, box: tuple[int, int, int, int], root: Path | None = None, registry: dict[str, Any] | None = None) -> dict[str, Any]:
    """Single-face wrapper delegating to batched live AgeVision ONNX inference."""
    return predict_live_agevision_faces(image, [box], root=root, registry=registry)[0]


def predict_live_emotions(image: Image.Image, boxes: list[tuple[int, int, int, int]], root: Path | None = None, registry: dict[str, Any] | None = None, *, report_quality: bool = False) -> list[dict[str, Any]]:
    """Single-crop (NO TTA) batched live emotion prediction with compiled @tf.function runner."""
    if not boxes:
        return []
    from emotion.preprocessing import preprocess_face as preprocess_emo_face

    resolved_root = Path(root or ROOT).resolve()
    predictor, _ = get_cached_emotion_predictor(resolved_root, registry)
    tensors, low_quality = [], []
    for bbox in boxes:
        gray, tensor = preprocess_emo_face(image, bbox)
        tensors.append(tensor)
        if report_quality:
            low_quality.append(
                min(bbox[2:]) < 48
                or not 38 <= gray.mean() <= 225
                or cv2.Laplacian(gray, cv2.CV_32F).var() < 18
            )
    flat_batch = np.stack(tensors, axis=0)
    runner = _get_emotion_tf_runner(predictor.model)
    with predictor.model_lock:
        if runner is not None:
            raw = runner(flat_batch)
        elif callable(predictor.model):
            raw = predictor.model(flat_batch, training=False)
        else:
            raw = predictor.model.predict(flat_batch, batch_size=len(flat_batch), verbose=0)

    probs = np.asarray(raw, dtype=np.float32)
    if probs.ndim == 1:
        probs = probs[None, :]
    if probs.shape != (len(boxes), len(predictor.classes)) or not np.all(np.isfinite(probs)):
        raise RuntimeError("Unexpected live expression model output.")
    results = []
    for i in range(len(boxes)):
        vec = probs[i]
        idx = int(np.argmax(vec))
        prob_map = {name.lower(): float(vec[j]) for j, name in enumerate(predictor.classes)}
        results.append({
            "emotion": predictor.classes[idx],
            "confidence": float(vec[idx]),
            "probabilities": prob_map,
            **({"low_quality": low_quality[i]} if report_quality else {}),
        })
    return results


def warmup_live_models(
    *,
    backend: str = "clientscan",
    include_emotion: bool = False,
    root: Path | None = None,
    registry: dict[str, Any] | None = None,
) -> None:
    """Eagerly load and run one dummy frame through detector and active models."""
    resolved_root = Path(root or ROOT).resolve()
    reg = registry if registry is not None else load_registry(resolved_root)
    warm_key = f"{backend}:{int(bool(include_emotion))}:{int(_runtime_accel_enabled())}"
    with _WARMUP_LOCK:
        if warm_key in _WARMED_KEYS:
            return
        try:
            det = get_cached_detector(resolved_root, reg)
            dummy_rgb = Image.new("RGB", (320, 240), (96, 96, 96))
            detect_faces_with_meta(dummy_rgb, detector=det, max_detect_side=LIVE_DETECT_MAX_SIDE, root=resolved_root, registry=reg)
        except Exception as exc:
            LOGGER.debug("live_warmup_detector_err error_type=%s", type(exc).__name__)

        try:
            if backend == "clientscan":
                sess, in_name = get_live_agevision_engine(resolved_root, reg)
                sess.run(None, {in_name: np.zeros((1, 3, 224, 224), dtype=np.float32)})
            else:
                model = get_cached_gra_net_engine(resolved_root, reg)
                input_shape = getattr(model, "input_shape", (None, 32, 32, 3))
                if isinstance(input_shape, list):
                    input_shape = input_shape[0]
                size = tuple(int(v) for v in input_shape[1:3])
                runner = _get_gra_net_tf_runner(model)
                dummy_batch = np.zeros((1, size[0], size[1], 3), dtype=np.float32)
                if runner is not None:
                    runner(dummy_batch)
                elif callable(model):
                    model(dummy_batch, training=False)
        except Exception as exc:
            LOGGER.debug("live_warmup_ag_err error_type=%s", type(exc).__name__)

        if include_emotion:
            try:
                predictor, _ = get_cached_emotion_predictor(resolved_root, reg)
                runner = _get_emotion_tf_runner(predictor.model)
                dummy_emo = np.zeros((1, 48, 48, 1), dtype=np.float32)
                with predictor.model_lock:
                    if runner is not None:
                        runner(dummy_emo)
                    elif callable(predictor.model):
                        predictor.model(dummy_emo, training=False)
            except Exception as exc:
                LOGGER.debug("live_warmup_emo_err error_type=%s", type(exc).__name__)
        _WARMED_KEYS.add(warm_key)


def _make_crop_thumb_uri_bgr(bgr: np.ndarray, px_box: tuple[int, int, int, int]) -> str | None:
    """Encode a 64x64 JPEG face thumbnail directly in RAM from BGR array."""
    try:
        import base64

        ih, iw = int(bgr.shape[0]), int(bgr.shape[1])
        x, y, w, h = (int(v) for v in px_box)
        pad_x = int(w * 0.20)
        pad_y = int(h * 0.20)
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(iw, x + w + pad_x)
        y2 = min(ih, y + h + pad_y)
        if x2 <= x1 or y2 <= y1:
            return None
        patch = bgr[y1:y2, x1:x2]
        thumb = cv2.resize(patch, (64, 64), interpolation=cv2.INTER_LINEAR)
        ok, enc = cv2.imencode(".jpg", thumb, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
        if not ok:
            return None
        return "data:image/jpeg;base64," + base64.b64encode(enc.tobytes()).decode("ascii")
    except Exception:
        return None


@dataclass
class _LiveExpression:
    samples: deque[str] = field(default_factory=lambda: deque(maxlen=3))
    label: str | None = None
    confidence: float | None = None
    captured_at: float = 0.0

    def update(self, result: dict[str, Any], captured_at: float) -> None:
        label = str(result["emotion"])
        score = float(result["confidence"])
        other = max((v for k, v in result.get("probabilities", {}).items() if k.lower() != label.lower()), default=0.0)
        if result.get("low_quality") or score < 0.45 or score - other < 0.08:
            self.samples.clear()
            self.label, self.confidence = "Uncertain", None
        else:
            self.samples.append(label)
            if (
                self.label in (None, "Uncertain", label)
                or (score >= 0.72 and score - other >= 0.18)
                or self.samples.count(label) >= 2
            ):
                if label != self.label:
                    self.samples.clear()
                    self.samples.append(label)
                self.label, self.confidence = label, score
            else:
                # Keep the current label briefly, with the score for that label.
                self.confidence = result.get("probabilities", {}).get(self.label.lower())
        self.captured_at = captured_at


class LiveClientSession:
    """Per-client state owning temporal tracker, box-change/N-frame cache, and async attr guard."""

    def __init__(self):
        self.lock = threading.Lock()
        self.tracker = TemporalFaceTracker(
            threshold=0.25,
            window=7,
            age_alpha=0.35,
            max_missing=1,
            max_stale_s=LIVE_TRACK_TTL_S,
        )
        self._last_attr_boxes: dict[int, tuple[float, float, float, float]] = {}
        self._last_attr_frame: dict[int, int] = {}
        self._last_thumb_at: dict[int, float] = {}
        self._frame_count: int = 0
        self._generation: int = 0
        self._attr_inflight: bool = False
        self._age_gender_updates = 0
        self._expression_updates = 0
        self._last_age_gender_ms: float | None = None
        self._last_expression_ms: float | None = None
        self._expression_enabled: bool | None = None
        self._expression_changed_at = 0.0
        self._expression_epoch: int | None = None
        self._live_expressions: dict[int, _LiveExpression] = {}
        self._last_expression_seq: int | None = None
        self._expression_dropped = 0
        self._last_detect_ms: float = 0.0
        self._last_detect_mono: float = 0.0
        self._detect_skipped_prev: bool = False
        self._empty_streak: int = 0
        self.last_seen_mono = time.monotonic()

    def should_run_detection(self, now_mono: float, *, native: bool = False) -> tuple[bool, list[dict[str, Any]], int]:
        """Run detection every frame normally, stepping down to every 2nd frame under heavy CPU load."""
        with self.lock:
            self.last_seen_mono = now_mono
            tracks = self.tracker._tracks
            has_stable_tracks = bool(tracks) and all(
                tr.missing == 0 and (now_mono - tr.last_seen_ts) <= LIVE_TRACK_TTL_S
                for tr in tracks
            )
            confirmed_empty = (not tracks) and self._empty_streak >= 2
            if native and (has_stable_tracks or confirmed_empty) and self._last_detect_mono:
                interval = max(NATIVE_DETECT_INTERVAL_S, self._last_detect_ms / 500.0)
                if now_mono - self._last_detect_mono < min(0.25, interval):
                    return False, self.tracker.snapshot_state(now=now_mono, sort_left_to_right=True)[:LIVE_MAX_FACES], self._generation
            if (
                (has_stable_tracks or confirmed_empty)
                and not self._detect_skipped_prev
                and self._last_detect_ms > LIVE_ADAPTIVE_DETECT_MS
                and (now_mono - self._last_detect_mono) < 0.75
            ):
                self._detect_skipped_prev = True
                for tr in tracks:
                    tr.last_seen_ts = now_mono
                snap = self.tracker.snapshot_state(now=now_mono, sort_left_to_right=True)[:LIVE_MAX_FACES]
                return False, snap, self._generation
            self._detect_skipped_prev = False
            return True, [], self._generation

    def record_detect_timing(self, detect_ms: float, now_mono: float) -> None:
        with self.lock:
            self._last_detect_ms = float(detect_ms)
            self._last_detect_mono = float(now_mono)

    @property
    def generation(self) -> int:
        with self.lock:
            return self._generation

    def try_begin_attr_job(self) -> bool:
        with self.lock:
            if self._attr_inflight:
                return False
            self._attr_inflight = True
            return True

    def finish_attr_job(self) -> None:
        with self.lock:
            self._attr_inflight = False

    def set_track_crop_uri(self, track_id: int, crop_uri: str, now_mono: float) -> None:
        with self.lock:
            for tr in self.tracker._tracks:
                if tr.track_id == track_id:
                    tr.crop_uri = crop_uri
                    self._last_thumb_at[track_id] = now_mono
                    break

    @staticmethod
    def _box_changed_significantly(prev_box: tuple[float, float, float, float] | None, cur_box: tuple[float, float, float, float]) -> bool:
        if prev_box is None:
            return True
        px, py, pw, ph = prev_box
        cx, cy, cw, ch = cur_box
        ref_w = max(pw, cw, 1e-4)
        ref_h = max(ph, ch, 1e-4)
        dx = abs((cx + cw * 0.5) - (px + pw * 0.5)) / ref_w
        dy = abs((cy + ch * 0.5) - (py + ph * 0.5)) / ref_h
        dw = abs(cw - pw) / ref_w
        dh = abs(ch - ph) / ref_h
        return max(dx, dy, dw, dh) >= LIVE_BOX_CHANGE_RATIO

    def step_boxes(
        self,
        norm_boxes: list[tuple[float, float, float, float]],
        *,
        include_expression: bool,
        now_mono: float,
    ) -> tuple[list[dict[str, Any]], list[tuple[int, tuple[float, float, float, float]]], list[tuple[int, tuple[float, float, float, float]]], int]:
        with self.lock:
            self.last_seen_mono = now_mono
            self._frame_count += 1
            fnum = self._frame_count
            gen = self._generation
            snapshot = self.tracker.update_boxes(norm_boxes, now=now_mono, sort_left_to_right=True)[:LIVE_MAX_FACES]
            self._empty_streak = (self._empty_streak + 1) if (not snapshot and not self.tracker._tracks) else 0
            active_ids = {int(item["track_id"]) for item in snapshot}
            for stale_tid in list(self._last_attr_boxes.keys()):
                if stale_tid not in active_ids:
                    self._last_attr_boxes.pop(stale_tid, None)
                    self._last_attr_frame.pop(stale_tid, None)
                    self._last_thumb_at.pop(stale_tid, None)

            track_by_id = {tr.track_id: tr for tr in self.tracker._tracks}
            self._live_expressions = {
                tid: expression for tid, expression in self._live_expressions.items()
                if tid in track_by_id and track_by_id[tid].missing == 0
            }
            attr_targets: list[tuple[int, tuple[float, float, float, float]]] = []
            for item in snapshot:
                tid = int(item["track_id"])
                tr = track_by_id.get(tid)
                if tr is None or tr.missing > 0:
                    continue
                cur_box = tuple(float(v) for v in item["box"])
                has_pred = tr.last_prediction is not None
                frame_due = (fnum - self._last_attr_frame.get(tid, -LIVE_ATTR_FRAME_INTERVAL)) >= LIVE_ATTR_FRAME_INTERVAL
                time_due = (now_mono - tr.last_infer_ts) >= LIVE_ATTR_INTERVAL_S
                moved = self._box_changed_significantly(self._last_attr_boxes.get(tid), cur_box)
                if (not has_pred) or moved or (frame_due and time_due):
                    attr_targets.append((tid, cur_box))

            pred_map = {int(item["track_id"]): item.get("prediction") is not None for item in snapshot}
            attr_targets.sort(key=lambda pair: (1 if pred_map.get(pair[0], False) else 0, pair[0]))

            expr_targets = (
                self.tracker.pending_emotion_targets(now=now_mono, interval_s=LIVE_EMOTION_INTERVAL_S)
                if include_expression
                else []
            )
            return snapshot, attr_targets[:LIVE_MAX_FACES], expr_targets[:LIVE_MAX_FACES], gen

    def set_expression_enabled(self, enabled: bool, now_mono: float, epoch: int | None = None) -> None:
        with self.lock:
            if self._expression_enabled != enabled or self._expression_epoch != epoch:
                self._expression_enabled = enabled
                self._expression_epoch = epoch
                self._expression_changed_at = now_mono
                self._live_expressions.clear()
                self._last_expression_seq = None
                if not enabled:
                    self.tracker.clear_emotions()

    def expression_targets(self, captured_at: float, generation: int) -> list[tuple[int, tuple[float, float, float, float]]]:
        with self.lock:
            if generation != self._generation or not self._expression_enabled or captured_at < self._expression_changed_at:
                return []
            return [(tr.track_id, tr.box) for tr in self.tracker._tracks if tr.missing == 0][:LIVE_MAX_FACES]

    def record_live_expressions(self, targets, results, *, captured_at: float, generation: int, seq: int, elapsed_ms: float) -> None:
        with self.lock:
            if (
                generation != self._generation or not self._expression_enabled
                or captured_at < self._expression_changed_at
                or time.monotonic() - captured_at > NATIVE_EXPRESSION_MAX_AGE_S
            ):
                self._expression_dropped += 1
                return
            if self._last_expression_seq is not None and seq <= self._last_expression_seq:
                self._expression_dropped += 1
                return
            active = {tr.track_id: tr.box for tr in self.tracker._tracks if tr.missing == 0}
            accepted = False
            for (tid, box), result in zip(targets, results):
                if tid in active and iou(box, active[tid]) >= 0.25:
                    self._live_expressions.setdefault(tid, _LiveExpression()).update(result, captured_at)
                    accepted = True
            if accepted:
                self._last_expression_seq = seq
                self._expression_updates += 1
                self._last_expression_ms = round(elapsed_ms, 2)

    def native_snapshot(self, now: float) -> list[dict[str, Any]]:
        with self.lock:
            items = self.tracker.snapshot_state(now=now, sort_left_to_right=True)[:LIVE_MAX_FACES]
            for item in items:
                expr = self._live_expressions.get(item["track_id"])
                if expr is not None and now - expr.captured_at <= NATIVE_EXPRESSION_MAX_AGE_S:
                    item["expression"] = {
                        "label": expr.label,
                        "confidence": expr.confidence,
                        "age_ms": round((now - expr.captured_at) * 1000, 1),
                    }
            return items

    def drop_expression_frame(self) -> None:
        with self.lock:
            self._expression_dropped += 1

    def commit_predictions(
        self,
        *,
        attr_updates: list[tuple[int, tuple[float, float, float, float], dict[str, Any], str | None]],
        emotion_updates: list[tuple[int, dict[str, Any]]],
        frame_now_mono: float,
        expected_generation: int | None = None,
        age_gender_ms: float = 0.0,
        expression_ms: float = 0.0,
    ) -> list[dict[str, Any]]:
        with self.lock:
            if expected_generation is not None and expected_generation != self._generation:
                return []
            if self._expression_enabled is False or frame_now_mono < self._expression_changed_at:
                emotion_updates = []
            done_mono = time.monotonic()
            self.last_seen_mono = done_mono
            fnum = self._frame_count
            for track in self.tracker._tracks:
                if track.last_seen_ts >= frame_now_mono - 1e-3:
                    track.last_seen_ts = done_mono
            for tid, norm_box, pred, crop_uri in attr_updates:
                self.tracker.record_prediction(tid, pred, now=done_mono, crop_uri=crop_uri)
                self._last_attr_boxes[tid] = norm_box
                self._last_attr_frame[tid] = fnum
            for tid, emo in emotion_updates:
                self.tracker.record_emotion(tid, emo, now=done_mono)
            if attr_updates:
                self._age_gender_updates += 1
                self._last_age_gender_ms = round(age_gender_ms, 2)
            if emotion_updates:
                self._expression_updates += 1
                self._last_expression_ms = round(expression_ms, 2)
            return self.tracker.snapshot_state(now=done_mono, sort_left_to_right=True)[:LIVE_MAX_FACES]

    def inference_metrics(self) -> dict[str, int | float | None]:
        with self.lock:
            return {
                "age_gender_updates": self._age_gender_updates,
                "expression_updates": self._expression_updates,
                "last_age_gender_ms": self._last_age_gender_ms,
                "last_expression_ms": self._last_expression_ms,
            }

    def expression_metrics(self) -> dict[str, int | None]:
        with self.lock:
            return {"expression_seq": self._last_expression_seq, "expression_frames_dropped": self._expression_dropped}

    def should_refresh_thumb(self, track_id: int, now_mono: float) -> bool:
        with self.lock:
            last = self._last_thumb_at.get(track_id, 0.0)
            if (now_mono - last) >= 1.5:
                self._last_thumb_at[track_id] = now_mono
                return True
            return False

    def reset(self) -> None:
        with self.lock:
            self._generation += 1
            self.tracker.reset()
            self._last_attr_boxes.clear()
            self._last_attr_frame.clear()
            self._last_thumb_at.clear()
            self._frame_count = 0
            self._attr_inflight = False
            self._age_gender_updates = 0
            self._expression_updates = 0
            self._last_age_gender_ms = None
            self._last_expression_ms = None
            self._expression_enabled = None
            self._expression_changed_at = 0.0
            self._expression_epoch = None
            self._live_expressions.clear()
            self._last_expression_seq = None
            self._expression_dropped = 0
            self._last_detect_ms = 0.0
            self._last_detect_mono = 0.0
            self._detect_skipped_prev = False
            self._empty_streak = 0


def _denorm_box(norm_box, width: int, height: int) -> tuple[int, int, int, int]:
    nx, ny, nw, nh = norm_box
    x = max(0, min(int(round(nx * width)), max(0, width - 2)))
    y = max(0, min(int(round(ny * height)), max(0, height - 2)))
    bw = max(2, min(int(round(nw * width)), max(2, width - x)))
    bh = max(2, min(int(round(nh * height)), max(2, height - y)))
    return (x, y, bw, bh)


def _run_batched_live_inference(
    *,
    session: LiveClientSession,
    bgr: np.ndarray,
    attr_targets: list[tuple[int, tuple[float, float, float, float]]],
    expr_targets: list[tuple[int, tuple[float, float, float, float]]],
    backend: str,
    include_expression: bool,
    include_crop_uris: bool,
    now_mono: float,
    expected_generation: int,
    root: Path,
    registry: dict[str, Any],
) -> tuple[list[dict[str, Any]], float, float, float]:
    """Run one batched age/gender and optional batched emotion pass across tracked faces."""
    in_h, in_w = int(bgr.shape[0]), int(bgr.shape[1])
    src_img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), mode="RGB")
    attr_updates: list[tuple[int, tuple[float, float, float, float], dict[str, Any], str | None]] = []
    emotion_updates: list[tuple[int, dict[str, Any]]] = []
    age_gender_ms = 0.0
    emotion_ms = 0.0
    serialize_ms = 0.0

    if attr_targets:
        t_ag0 = time.perf_counter()
        target_px_boxes = [_denorm_box(nb, in_w, in_h) for _, nb in attr_targets]
        if backend == "gra_net":
            preds = predict_live_gra_net_faces(src_img, target_px_boxes, root=root, registry=registry)
        else:
            preds = predict_live_agevision_faces(src_img, target_px_boxes, root=root, registry=registry)
        age_gender_ms = (time.perf_counter() - t_ag0) * 1000.0

        t_ser_thumb0 = time.perf_counter()
        for (tid, nb), px_box, pred in zip(attr_targets, target_px_boxes, preds):
            crop_uri = _make_crop_thumb_uri_bgr(bgr, px_box) if (include_crop_uris and session.should_refresh_thumb(tid, now_mono)) else None
            attr_updates.append((tid, nb, pred, crop_uri))
        serialize_ms += (time.perf_counter() - t_ser_thumb0) * 1000.0

    if include_expression and expr_targets:
        t_em0 = time.perf_counter()
        px_expr_boxes = [_denorm_box(nb, in_w, in_h) for _, nb in expr_targets]
        try:
            emos = predict_live_emotions(src_img, px_expr_boxes, root=root, registry=registry)
            for (tid, _), emo in zip(expr_targets, emos):
                emotion_updates.append((tid, emo))
        except Exception:
            logging.getLogger("age_gender_ai.expression").exception("live_expression_skipped")
        emotion_ms = (time.perf_counter() - t_em0) * 1000.0

    snapshot = session.commit_predictions(
        attr_updates=attr_updates,
        emotion_updates=emotion_updates,
        frame_now_mono=now_mono,
        expected_generation=expected_generation,
        age_gender_ms=age_gender_ms,
        expression_ms=emotion_ms,
    )
    return snapshot, age_gender_ms, emotion_ms, serialize_ms


def process_live_frame_bytes(
    image_bytes: bytes,
    *,
    session: LiveClientSession,
    client_id: str = "default",
    seq: int = 0,
    backend: str = "clientscan",
    include_expression: bool = False,
    orig_w: int = 0,
    orig_h: int = 0,
    capture_encode_ms: float = 0.0,
    network_ms: float = 0.0,
    include_timing_summary: bool = False,
    timing_prefix: str | None = None,
    include_crop_uris: bool = True,
    async_attrs: bool = False,
    attr_scheduler=None,
    expression_scheduler=None,
    expression_epoch: int | None = None,
    frame_received_at: float | None = None,
    root: Path | None = None,
    registry: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run one complete live frame pass using direct-BGR YuNet + batched attributes + temporal caching."""
    resolved_root = Path(root or ROOT).resolve()
    reg = registry if registry is not None else load_registry(resolved_root)
    cfg = load_config(resolved_root)
    t_start = time.perf_counter()

    # 1. Validate format/dimensions and decode bytes once directly into BGR ndarray in RAM (zero disk writes)
    t_dec0 = time.perf_counter()
    bgr = decode_live_frame_bgr(
        image_bytes,
        max_bytes=LIVE_RUNTIME_MAX_BODY_BYTES,
        max_pixels=16_000_000,
        max_dimension=4096,
    )
    in_h, in_w = int(bgr.shape[0]), int(bgr.shape[1])
    decode_ms = (time.perf_counter() - t_dec0) * 1000.0

    # 2. Downscale only if frame exceeds LIVE_DETECT_MAX_SIDE (preserving shorter side >= 480 px)
    t_res0 = time.perf_counter()
    max_side = max(in_w, in_h)
    if max_side > LIVE_DETECT_MAX_SIDE:
        scale = float(LIVE_DETECT_MAX_SIDE) / float(max_side)
        det_w = max(2, int(round(in_w * scale)))
        det_h = max(2, int(round(in_h * scale)))
        det_bgr = cv2.resize(bgr, (det_w, det_h), interpolation=cv2.INTER_AREA)
    else:
        det_w, det_h = in_w, in_h
        det_bgr = bgr
    resize_ms = (time.perf_counter() - t_res0) * 1000.0

    # 3. Direct-BGR YuNet face detection (runs every frame, or every 2nd frame under heavy CPU load)
    t_det0 = time.perf_counter()
    now_mono = time.monotonic()
    native = expression_scheduler is not None
    captured_at = now_mono if frame_received_at is None else frame_received_at
    session.set_expression_enabled(include_expression, captured_at, expression_epoch)
    run_det, cached_snap, cached_gen = session.should_run_detection(now_mono, native=native)

    if run_det:
        luminance = float(cv2.cvtColor(det_bgr, cv2.COLOR_BGR2GRAY).mean())
        small_boxes, _, _ = detect_faces_bgr_with_meta(
            det_bgr,
            max_detect_side=LIVE_DETECT_MAX_SIDE,
            max_faces=LIVE_MAX_FACES,
            root=resolved_root,
            registry=reg,
        )
        too_dark = (len(small_boxes) == 0) and (luminance < cfg.dark_luminance_threshold)
        norm_boxes = [
            (bx / float(det_w), by / float(det_h), bw / float(det_w), bh / float(det_h))
            for bx, by, bw, bh in small_boxes
        ]
        snapshot, attr_targets, expr_targets, frame_gen = session.step_boxes(
            norm_boxes,
            include_expression=include_expression and not native,
            now_mono=now_mono,
        )
        detect_ms = (time.perf_counter() - t_det0) * 1000.0
        session.record_detect_timing(detect_ms, now_mono)
    else:
        too_dark = False
        snapshot, attr_targets, expr_targets, frame_gen = cached_snap, [], [], cached_gen
        detect_ms = (time.perf_counter() - t_det0) * 1000.0

    # The native preview refreshes expressions even between detection passes.
    if native and include_expression:
        targets = session.expression_targets(captured_at, frame_gen)
        if targets:
            expression_scheduler(client_id, session, bgr, targets, captured_at, frame_gen, seq, resolved_root, reg)

    # Age and gender keep their existing tracking and refresh cadence.
    age_gender_ms = 0.0
    emotion_ms = 0.0
    serialize_ms = 0.0
    cache_hit = bool(snapshot and not attr_targets)

    if include_crop_uris and snapshot:
        t_th0 = time.perf_counter()
        for item in snapshot:
            if not item.get("crop_uri"):
                px_b = _denorm_box(item["box"], in_w, in_h)
                uri = _make_crop_thumb_uri_bgr(bgr, px_b)
                if uri:
                    item["crop_uri"] = uri
                    session.set_track_crop_uri(int(item["track_id"]), uri, now_mono)
        serialize_ms += (time.perf_counter() - t_th0) * 1000.0

    if attr_targets or expr_targets:
        if async_attrs and attr_scheduler is not None:
            attr_scheduler(
                session=session,
                client_id=client_id,
                bgr=bgr,
                attr_targets=attr_targets,
                expr_targets=expr_targets,
                backend=backend,
                include_expression=include_expression,
                include_crop_uris=include_crop_uris,
                now_mono=now_mono,
                frame_gen=frame_gen,
                root=resolved_root,
                registry=reg,
            )
        else:
            snapshot, age_gender_ms, emotion_ms, thumb_ser_ms = _run_batched_live_inference(
                session=session,
                bgr=bgr,
                attr_targets=attr_targets,
                expr_targets=expr_targets,
                backend=backend,
                include_expression=include_expression,
                include_crop_uris=include_crop_uris,
                now_mono=now_mono,
                expected_generation=frame_gen,
                root=resolved_root,
                registry=reg,
            )
            serialize_ms += thumb_ser_ms

    if too_dark and not snapshot:
        status = "Too dark: face a light source"
    elif len(snapshot) == 1:
        status = "1 face"
    elif snapshot:
        status = f"{len(snapshot)} faces"
    else:
        status = "No face detected"

    # 5. Format payload mapping normalized coords back to orig_w x orig_h cleanly
    t_ser0 = time.perf_counter()
    target_w = int(orig_w) if orig_w > 0 else in_w
    target_h = int(orig_h) if orig_h > 0 else in_h
    faces_payload = []
    if native:
        snapshot = session.native_snapshot(time.monotonic())
    for idx, item in enumerate(snapshot, start=1):
        nx, ny, nw, nh = (float(v) for v in item["box"])
        px, py, pw, ph = _denorm_box((nx, ny, nw, nh), target_w, target_h)
        pred = item.get("prediction")
        pred_out = None
        if pred:
            age_val = int(round(float(pred.get("age", 25))))
            age_low = max(0, age_val - 3)
            age_high = min(116, age_val + 3)
            pred_out = {
                "gender": pred.get("gender", "Unknown"),
                "gender_confidence": round(float(pred.get("gender_confidence", 90.0)), 1),
                "age": age_val,
                "age_raw": pred.get("age_raw", age_val),
                "age_low": age_low,
                "age_high": age_high,
                "age_range": f"{age_low}–{age_high}",
                "age_group": pred.get("age_group", ""),
                "age_confidence": pred.get("age_confidence"),
                "emotion": pred.get("emotion"),
                "emotion_confidence": pred.get("emotion_confidence"),
            }
        faces_payload.append({
            "index": idx,
            "track_id": int(item["track_id"]),
            "norm_box": [round(nx, 5), round(ny, 5), round(nw, 5), round(nh, 5)],
            "bbox": {"x": px, "y": py, "width": pw, "height": ph},
            "prediction": pred_out,
            **({"expression": item.get("expression")} if native else {}),
            "crop_uri": item.get("crop_uri") if include_crop_uris else None,
        })
    serialize_ms += (time.perf_counter() - t_ser0) * 1000.0
    server_total_ms = (time.perf_counter() - t_start) * 1000.0

    timing_tracker = get_live_timing_tracker()
    timing_tracker.record_sample(
        mode="live_http",
        client_id=client_id,
        seq=seq,
        faces_count=len(faces_payload),
        queue_depth=0,
        cache_hit=cache_hit,
        capture_encode_ms=capture_encode_ms,
        network_ms=network_ms,
        decode_ms=decode_ms,
        resize_ms=resize_ms,
        detect_ms=detect_ms,
        age_gender_ms=age_gender_ms,
        emotion_ms=emotion_ms,
        serialize_ms=serialize_ms,
        response_ms=0.0,
        render_ms=0.0,
        end_to_end_ms=capture_encode_ms + network_ms + server_total_ms,
    )

    resp: dict[str, Any] = {
        "ok": True,
        "seq": int(seq),
        "client_id": client_id,
        "status": status,
        "frame_size": {"width": in_w, "height": in_h},
        "orig_size": {"width": target_w, "height": target_h},
        "face_count": len(faces_payload),
        "cache_hit": cache_hit,
        "too_dark": too_dark,
        "faces": faces_payload,
        "server_timings_ms": {
            "decode_ms": round(decode_ms, 2),
            "resize_ms": round(resize_ms, 2),
            "detect_ms": round(detect_ms, 2),
            "age_gender_ms": round(age_gender_ms, 2),
            "emotion_ms": round(emotion_ms, 2),
            "serialize_ms": round(serialize_ms, 2),
            "total_ms": round(server_total_ms, 2),
        },
        **session.inference_metrics(),
        **({**session.expression_metrics(), "detection_ran": run_det} if native else {}),
    }
    if include_timing_summary:
        scope_prefix = timing_prefix if timing_prefix else str(client_id or "")[:80]
        resp["timing_summary"] = timing_tracker.get_summary(window=120, client_prefix=scope_prefix)
    return resp


@dataclass
class _ExpressionFrame:
    session: LiveClientSession
    bgr: np.ndarray
    targets: list[tuple[int, tuple[float, float, float, float]]]
    captured_at: float
    generation: int
    seq: int
    root: Path
    registry: dict[str, Any]


class LiveCoordinatorService:
    """Single-worker off-event-loop coordinator discarding stale queued frames per client."""

    def __init__(self, max_clients: int = 32):
        self._lock = threading.Lock()
        self._sessions: OrderedDict[str, LiveClientSession] = OrderedDict()
        self._latest_seq: dict[str, int] = {}
        self._pending_waiters: dict[str, tuple[int, threading.Event, dict[str, Any]]] = {}
        self._max_clients = max(4, int(max_clients))
        # Keep detection, expensive age/gender inference and expressions independent.
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="AgeVisionLiveExec")
        self._attr_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="AgeVisionLiveAttr")
        self._expression_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="AgeVisionLiveExpr")
        self._expression_pending: OrderedDict[str, _ExpressionFrame] = OrderedDict()
        self._expression_next_at: dict[str, float] = {}
        self._expression_running = False

    def _schedule_expression(self, client_id, session, bgr, targets, captured_at, generation, seq, root, registry) -> None:
        with self._lock:
            if self._sessions.get(client_id) is not session:
                return
            if captured_at < self._expression_next_at.get(client_id, 0.0):
                return
            if client_id in self._expression_pending:
                session.drop_expression_frame()
            self._expression_pending[client_id] = _ExpressionFrame(session, bgr, targets, captured_at, generation, seq, root, registry)
            if not self._expression_running:
                self._expression_running = True
                self._expression_executor.submit(self._drain_expressions)

    def _drain_expressions(self) -> None:
        while True:
            with self._lock:
                if not self._expression_pending:
                    self._expression_running = False
                    return
                client_id, job = self._expression_pending.popitem(last=False)
                started = time.monotonic()
                self._expression_next_at[client_id] = started + NATIVE_EXPRESSION_INTERVAL_S
            if (
                started - job.captured_at > NATIVE_EXPRESSION_MAX_AGE_S
                or not job.session.expression_targets(job.captured_at, job.generation)
            ):
                job.session.drop_expression_frame()
                continue
            try:
                inference_started = time.perf_counter()
                height, width = job.bgr.shape[:2]
                image = Image.fromarray(cv2.cvtColor(job.bgr, cv2.COLOR_BGR2RGB))
                boxes = [_denorm_box(box, width, height) for _, box in job.targets]
                results = predict_live_emotions(image, boxes, root=job.root, registry=job.registry, report_quality=True)
                elapsed = time.perf_counter() - inference_started
                job.session.record_live_expressions(job.targets, results, captured_at=job.captured_at, generation=job.generation, seq=job.seq, elapsed_ms=elapsed * 1000)
                with self._lock:
                    if self._sessions.get(client_id) is job.session:
                        self._expression_next_at[client_id] = started + max(NATIVE_EXPRESSION_INTERVAL_S, 1.5 * elapsed)
                        pending = self._expression_pending.get(client_id)
                        if pending is not None and pending.captured_at < self._expression_next_at[client_id]:
                            self._expression_pending.pop(client_id)
                            job.session.drop_expression_frame()
            except Exception:
                logging.getLogger("age_gender_ai.expression").exception("live_expression_worker_error")

    def _discard_pending_expression(self, client_id: str, session: LiveClientSession) -> None:
        with self._lock:
            if self._sessions.get(client_id) is session:
                self._expression_pending.pop(client_id, None)
                self._expression_next_at.pop(client_id, None)

    def _schedule_attr_job(
        self,
        *,
        session: LiveClientSession,
        client_id: str,
        bgr: np.ndarray,
        attr_targets: list[tuple[int, tuple[float, float, float, float]]],
        expr_targets: list[tuple[int, tuple[float, float, float, float]]],
        backend: str,
        include_expression: bool,
        include_crop_uris: bool,
        now_mono: float,
        frame_gen: int,
        root: Path,
        registry: dict[str, Any],
    ) -> None:
        if not session.try_begin_attr_job():
            return
        bgr_copy = bgr.copy()
        queued_at = time.perf_counter()

        def _bg():
            sem = get_inference_semaphore()
            waiting_at = time.perf_counter()
            acquired = sem.acquire(timeout=10.0)
            started_at = time.perf_counter()
            try:
                if not acquired or session.generation != frame_gen:
                    return
                _, ag_ms, emo_ms, ser_ms = _run_batched_live_inference(
                    session=session,
                    bgr=bgr_copy,
                    attr_targets=attr_targets,
                    expr_targets=expr_targets,
                    backend=backend,
                    include_expression=include_expression,
                    include_crop_uris=include_crop_uris,
                    now_mono=now_mono,
                    expected_generation=frame_gen,
                    root=root,
                    registry=registry,
                )
                if LIVE_PROFILE:
                    LOGGER.warning(
                        "live_profile queue_ms=%.1f semaphore_ms=%.1f age_gender_ms=%.1f expression_ms=%.1f",
                        (waiting_at - queued_at) * 1000, (started_at - waiting_at) * 1000, ag_ms, emo_ms,
                    )
                get_live_timing_tracker().record_sample(
                    mode="live_attr_bg",
                    client_id=client_id,
                    seq=0,
                    faces_count=len(attr_targets),
                    queue_depth=0,
                    cache_hit=False,
                    age_gender_ms=ag_ms,
                    emotion_ms=emo_ms,
                    serialize_ms=ser_ms,
                    end_to_end_ms=ag_ms + emo_ms + ser_ms,
                )
            except Exception as exc:
                LOGGER.warning("live_attr_bg_error error_type=%s", type(exc).__name__)
            finally:
                if acquired:
                    sem.release()
                session.finish_attr_job()

        try:
            self._attr_executor.submit(_bg)
        except Exception:
            session.finish_attr_job()

    def get_or_create_session(self, client_id: str) -> LiveClientSession:
        cid = str(client_id or "default")[:80]
        with self._lock:
            now = time.monotonic()
            # Prune expired idle clients cleanly
            stale_keys = [
                k for k, sess in self._sessions.items()
                if (now - sess.last_seen_mono) > 90.0 and len(self._sessions) > 4
            ]
            for k in stale_keys:
                self._sessions.pop(k, None)
                self._latest_seq.pop(k, None)
                self._expression_pending.pop(k, None)
                self._expression_next_at.pop(k, None)
            if cid in self._sessions:
                self._sessions.move_to_end(cid)
                return self._sessions[cid]
            while len(self._sessions) >= self._max_clients:
                old_k, _ = self._sessions.popitem(last=False)
                self._latest_seq.pop(old_k, None)
                self._expression_pending.pop(old_k, None)
                self._expression_next_at.pop(old_k, None)
            sess = LiveClientSession()
            self._sessions[cid] = sess
            return sess

    def stop_client(self, client_id: str) -> None:
        cid = str(client_id or "default")[:80]
        with self._lock:
            waiter = self._pending_waiters.pop(cid, None)
            if waiter is not None:
                _seq, ev, holder = waiter
                holder["superseded"] = True
                ev.set()
            sess = self._sessions.pop(cid, None)
            self._latest_seq.pop(cid, None)
            self._expression_pending.pop(cid, None)
            self._expression_next_at.pop(cid, None)
        if sess is not None:
            sess.reset()

    def stop_sessions_for_prefix(self, client_prefix: str) -> int:
        """Stop and remove all live coordinator sessions belonging to a session prefix."""
        prefix = str(client_prefix or "")
        if not prefix:
            return 0
        sessions_to_reset: list[LiveClientSession] = []
        with self._lock:
            matching_cids = [k for k in self._sessions if k.startswith(prefix)]
            for cid in matching_cids:
                waiter = self._pending_waiters.pop(cid, None)
                if waiter is not None:
                    _seq, ev, holder = waiter
                    holder["superseded"] = True
                    ev.set()
                sess = self._sessions.pop(cid, None)
                if sess is not None:
                    sessions_to_reset.append(sess)
                self._latest_seq.pop(cid, None)
                self._expression_pending.pop(cid, None)
                self._expression_next_at.pop(cid, None)
        for sess in sessions_to_reset:
            sess.reset()
        return len(sessions_to_reset)

    def submit_and_wait(
        self,
        *,
        image_bytes: bytes,
        client_id: str,
        seq: int,
        backend: str,
        include_expression: bool,
        orig_w: int,
        orig_h: int,
        capture_encode_ms: float = 0.0,
        network_ms: float = 0.0,
        include_timing_summary: bool = False,
        timing_prefix: str | None = None,
        include_crop_uris: bool = True,
        async_attrs: bool = False,
        expression_epoch: int | None = None,
        timeout_s: float = 2.0,
    ) -> dict[str, Any]:
        """Keep at most 1 queued frame per client; discard any older queued request immediately."""
        frame_received_at = time.monotonic()
        cid = str(client_id or "default")[:80]
        session = self.get_or_create_session(cid)
        my_event = threading.Event()
        holder: dict[str, Any] = {}

        with self._lock:
            if int(seq) < self._latest_seq.get(cid, -1):
                return {"ok": False, "superseded": True, "reason": "superseded", "seq": int(seq)}
            prev = self._pending_waiters.get(cid)
            if prev is not None:
                _prev_seq, prev_ev, prev_holder = prev
                prev_holder["superseded"] = True
                prev_ev.set()
            self._latest_seq[cid] = max(int(seq), self._latest_seq.get(cid, -1))
            self._pending_waiters[cid] = (int(seq), my_event, holder)

        def _worker():
            # Skip immediately if a newer frame from the same client superseded us while waiting
            with self._lock:
                if self._sessions.get(cid) is not session:
                    holder["superseded"] = True
                    my_event.set()
                    return
                cur_latest = self._latest_seq.get(cid, int(seq))
                if int(seq) < cur_latest:
                    holder["superseded"] = True
                    my_event.set()
                    return
                if self._pending_waiters.get(cid, (None,))[0] == int(seq):
                    self._pending_waiters.pop(cid, None)

            sem = None if async_attrs else get_inference_semaphore()
            acquired = True if sem is None else sem.acquire(timeout=max(0.25, timeout_s - 0.1))
            if not acquired:
                holder["error"] = ("busy", "Live processor busy")
                my_event.set()
                return
            try:
                res = process_live_frame_bytes(
                    image_bytes,
                    session=session,
                    client_id=cid,
                    seq=int(seq),
                    backend=backend,
                    include_expression=include_expression,
                    orig_w=orig_w,
                    orig_h=orig_h,
                    capture_encode_ms=capture_encode_ms,
                    network_ms=network_ms,
                    include_timing_summary=include_timing_summary,
                    timing_prefix=timing_prefix,
                    include_crop_uris=include_crop_uris,
                    async_attrs=async_attrs,
                    attr_scheduler=self._schedule_attr_job if async_attrs else None,
                    expression_scheduler=self._schedule_expression if async_attrs else None,
                    expression_epoch=expression_epoch,
                    frame_received_at=frame_received_at if async_attrs else None,
                )
                if async_attrs:
                    if not include_expression:
                        self._discard_pending_expression(cid, session)
                    with self._lock:
                        res["expression_queue_depth"] = int(cid in self._expression_pending)
                holder["result"] = res
            except ImageValidationError as exc:
                LOGGER.warning("live_frame_validation_failed error=%s", str(exc))
                holder["error"] = ("invalid_image", str(exc))
            except Exception as exc:
                LOGGER.warning("live_worker_error error_type=%s", type(exc).__name__)
                holder["error"] = ("inference_error", "Live frame inference failed.")
            finally:
                if sem is not None and acquired:
                    sem.release()
                my_event.set()

        self._executor.submit(_worker)
        finished = my_event.wait(timeout=max(0.1, float(timeout_s)))
        if not finished:
            return {"ok": False, "superseded": True, "reason": "timeout", "seq": int(seq)}
        if holder.get("superseded"):
            return {"ok": False, "superseded": True, "reason": "superseded", "seq": int(seq)}
        if "error" in holder:
            code, msg = holder["error"]
            return {"ok": False, "error": code, "message": msg, "seq": int(seq)}
        return holder.get("result", {"ok": False, "error": "empty", "seq": int(seq)})


_SERVICE_LOCK = threading.Lock()
_GLOBAL_LIVE_SERVICE: LiveCoordinatorService | None = None
_STARLETTE_MOUNT_LOCK = threading.Lock()
_MOUNTED_APP_IDS: set[int] = set()


def get_live_coordinator() -> LiveCoordinatorService:
    global _GLOBAL_LIVE_SERVICE
    with _SERVICE_LOCK:
        if _GLOBAL_LIVE_SERVICE is None:
            _GLOBAL_LIVE_SERVICE = LiveCoordinatorService()
        return _GLOBAL_LIVE_SERVICE


async def _read_body_limited(request, max_bytes: int = LIVE_RUNTIME_MAX_BODY_BYTES) -> bytes:
    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > max_bytes:
            raise ValueError("Live frame payload too large.")
        chunks.append(chunk)
    return b"".join(chunks)


def mount_live_routes_on_streamlit() -> bool:
    """Attach same-origin Starlette live HTTP endpoints onto Streamlit's running ASGI app."""
    try:
        from starlette.applications import Starlette
        from starlette.concurrency import run_in_threadpool
        from starlette.responses import JSONResponse
        from starlette.routing import Route
    except Exception:
        return False

    target_app = None
    for obj in gc.get_objects():
        try:
            if isinstance(obj, Starlette):
                paths = [getattr(r, "path", "") for r in getattr(obj.router, "routes", ())]
                if any("_stcore" in p for p in paths):
                    target_app = obj
                    break
        except Exception:
            continue

    if target_app is None:
        return False

    app_id = id(target_app)
    with _STARLETTE_MOUNT_LOCK:
        if app_id in _MOUNTED_APP_IDS:
            return True

        from services.live_auth import (
            LIVE_TOKEN_HEADER,
            get_live_rate_limiter,
            namespace_client_id,
            parse_bounded_float,
            parse_bounded_int,
            renew_live_session_token,
            session_timing_prefix,
            validate_client_id,
            validate_same_origin_request,
            verify_live_session_token,
        )

        _LIVE_ENDPOINT_HEADERS = {
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
            "X-Frame-Options": "DENY",
            "Referrer-Policy": "no-referrer",
        }

        def _json_error(error_code: str, status_code: int) -> JSONResponse:
            return JSONResponse(
                {"ok": False, "error": error_code},
                status_code=status_code,
                headers=_LIVE_ENDPOINT_HEADERS,
            )

        def _authorize_live_request(request, endpoint_name: str, *, require_dev: bool = False):
            ok_origin, origin_reason = validate_same_origin_request(request)
            if not ok_origin:
                return None, _json_error(origin_reason, 403)

            client_ip = getattr(getattr(request, "client", None), "host", None) or "unknown"
            limiter = get_live_rate_limiter()
            if limiter.is_limited(f"authfail:{client_ip}", max_requests=25, window_seconds=60.0):
                return None, _json_error("rate_limited", 429)

            raw_token = request.headers.get(LIVE_TOKEN_HEADER)
            tok = verify_live_session_token(raw_token)
            if tok is None:
                limiter.check_and_record(f"authfail:{client_ip}", max_requests=25, window_seconds=60.0)
                return None, _json_error("unauthorized", 401)

            if require_dev and not tok.dev:
                return None, _json_error("forbidden", 403)

            if endpoint_name in ("live_frame", "live_ack"):
                allowed_sec = limiter.check_and_record(
                    f"sec:{endpoint_name}:{tok.sid}:{client_ip}", max_requests=30, window_seconds=1.0
                )
                allowed_win = limiter.check_and_record(
                    f"win:{endpoint_name}:{tok.sid}:{client_ip}", max_requests=600, window_seconds=30.0
                )
                if not (allowed_sec and allowed_win):
                    return None, _json_error("rate_limited", 429)
            else:
                if not limiter.check_and_record(
                    f"ctl:{endpoint_name}:{tok.sid}:{client_ip}", max_requests=30, window_seconds=60.0
                ):
                    return None, _json_error("rate_limited", 429)

            return tok, None

        def _check_content_length(request, max_bytes: int):
            raw_len = request.headers.get("content-length")
            if raw_len is not None:
                try:
                    if int(raw_len) > max_bytes:
                        return _json_error("payload_too_large", 413)
                except ValueError:
                    return _json_error("invalid_content_length", 400)
            return None

        async def _live_frame_endpoint(request):
            tok, auth_err = _authorize_live_request(request, "live_frame")
            if auth_err is not None:
                return auth_err
            len_err = _check_content_length(request, LIVE_RUNTIME_MAX_BODY_BYTES)
            if len_err is not None:
                return len_err
            try:
                body = await _read_body_limited(request)
                if not body:
                    return _json_error("empty_frame", 400)
                qp = request.query_params
                raw_cid = validate_client_id(qp.get("client_id"))
                client_id = namespace_client_id(tok.sid, raw_cid)
                timing_prefix = session_timing_prefix(tok.sid)
                seq = parse_bounded_int(qp.get("seq"), default=0, min_val=0, max_val=2_000_000_000)
                backend = qp.get("backend", "clientscan")
                if backend not in ("clientscan", "gra_net"):
                    backend = "clientscan"
                include_expr = qp.get("expr", "0").strip().lower() in {"1", "true", "yes"}
                orig_w = parse_bounded_int(qp.get("orig_w"), default=0, min_val=0, max_val=16384)
                orig_h = parse_bounded_int(qp.get("orig_h"), default=0, min_val=0, max_val=16384)
                cap_ms = parse_bounded_float(qp.get("cap_ms"), default=0.0)
                net_ms = parse_bounded_float(qp.get("net_ms"), default=0.0)
                dev_timing_req = qp.get("dev_timing", "0").strip().lower() in {"1", "true", "yes"}
                dev_timing = bool(dev_timing_req and tok.dev)
                expr_epoch = parse_bounded_int(qp.get("expr_epoch"), default=0, min_val=0, max_val=1_000_000)
                prev_seq = qp.get("prev_seq")
                if prev_seq is not None:
                    try:
                        p_seq_val = parse_bounded_int(prev_seq, default=0, min_val=0, max_val=2_000_000_000)
                        p_net_ms = parse_bounded_float(qp.get("prev_net_ms"), default=0.0)
                        p_render_ms = parse_bounded_float(qp.get("prev_render_ms"), default=0.0)
                        p_e2e_ms = parse_bounded_float(qp.get("prev_e2e_ms"), default=0.0)
                        p_disp_fps = (
                            parse_bounded_float(qp["prev_disp_fps"], default=0.0, max_val=240.0)
                            if "prev_disp_fps" in qp
                            else None
                        )
                        get_live_timing_tracker().update_latest_client_timings(
                            client_id=client_id,
                            seq=p_seq_val,
                            network_ms=p_net_ms,
                            render_ms=p_render_ms,
                            end_to_end_ms=p_e2e_ms,
                            display_fps=p_disp_fps,
                        )
                    except Exception:
                        pass

                svc = get_live_coordinator()
                res = await run_in_threadpool(
                    svc.submit_and_wait,
                    image_bytes=body,
                    client_id=client_id,
                    seq=seq,
                    backend=backend,
                    include_expression=include_expr,
                    orig_w=orig_w,
                    orig_h=orig_h,
                    capture_encode_ms=cap_ms,
                    network_ms=net_ms,
                    include_timing_summary=dev_timing,
                    timing_prefix=timing_prefix,
                    include_crop_uris=True,
                    async_attrs=True,
                    expression_epoch=expr_epoch,
                    timeout_s=float(LIVE_REQUEST_TIMEOUT_MS) / 1000.0,
                )
                status_code = (
                    200
                    if res.get("ok") or res.get("superseded")
                    else (422 if res.get("error") == "invalid_image" else 503)
                )
                return JSONResponse(res, status_code=status_code, headers=_LIVE_ENDPOINT_HEADERS)
            except ValueError as exc:
                msg = str(exc)
                status_code = 413 if "too large" in msg.lower() else 400
                return _json_error("invalid_request" if status_code == 400 else "payload_too_large", status_code)
            except Exception as exc:
                LOGGER.warning("starlette_live_frame_error error_type=%s", type(exc).__name__)
                return _json_error("live_inference_failed", 500)

        async def _live_ack_endpoint(request):
            tok, auth_err = _authorize_live_request(request, "live_ack")
            if auth_err is not None:
                return auth_err
            len_err = _check_content_length(request, 16 * 1024)
            if len_err is not None:
                return len_err
            try:
                raw = await _read_body_limited(request, max_bytes=16 * 1024)
                import json

                data = json.loads(raw.decode("utf-8")) if raw else {}
                if not isinstance(data, dict):
                    return _json_error("invalid_request", 400)
                raw_cid = validate_client_id(data.get("client_id"))
                client_id = namespace_client_id(tok.sid, raw_cid)
                seq_val = parse_bounded_int(data.get("seq"), default=0, min_val=0, max_val=2_000_000_000)
                updated = get_live_timing_tracker().update_latest_client_timings(
                    client_id=client_id,
                    seq=seq_val,
                    capture_encode_ms=parse_bounded_float(data.get("capture_encode_ms")) if data.get("capture_encode_ms") is not None else None,
                    network_ms=parse_bounded_float(data.get("network_ms")) if data.get("network_ms") is not None else None,
                    response_ms=parse_bounded_float(data.get("response_ms")) if data.get("response_ms") is not None else None,
                    render_ms=parse_bounded_float(data.get("render_ms")) if data.get("render_ms") is not None else None,
                    end_to_end_ms=parse_bounded_float(data.get("end_to_end_ms")) if data.get("end_to_end_ms") is not None else None,
                    display_fps=parse_bounded_float(data.get("display_fps"), max_val=240.0) if data.get("display_fps") is not None else None,
                )
                return JSONResponse({"ok": True, "updated": bool(updated)}, headers=_LIVE_ENDPOINT_HEADERS)
            except ValueError:
                return _json_error("invalid_request", 400)
            except Exception:
                return _json_error("invalid_request", 400)

        async def _live_stop_endpoint(request):
            tok, auth_err = _authorize_live_request(request, "live_stop")
            if auth_err is not None:
                return auth_err
            try:
                qp = request.query_params
                raw_cid = validate_client_id(qp.get("client_id"))
                client_id = namespace_client_id(tok.sid, raw_cid)
                get_live_coordinator().stop_client(client_id)
                get_live_timing_tracker().flush()
                return JSONResponse({"ok": True}, headers=_LIVE_ENDPOINT_HEADERS)
            except ValueError:
                return _json_error("invalid_request", 400)
            except Exception:
                return _json_error("stop_failed", 500)

        async def _live_timing_endpoint(request):
            tok, auth_err = _authorize_live_request(request, "live_timing", require_dev=True)
            if auth_err is not None:
                return auth_err
            summary = get_live_timing_tracker().get_summary(
                window=120,
                client_prefix=session_timing_prefix(tok.sid),
            )
            return JSONResponse({"ok": True, "summary": summary}, headers=_LIVE_ENDPOINT_HEADERS)

        async def _live_refresh_endpoint(request):
            tok, auth_err = _authorize_live_request(request, "live_refresh")
            if auth_err is not None:
                return auth_err
            client_ip = getattr(getattr(request, "client", None), "host", None) or "unknown"
            limiter = get_live_rate_limiter()
            if not limiter.check_and_record(
                f"refresh:{tok.sid}:{client_ip}", max_requests=12, window_seconds=60.0
            ):
                return _json_error("rate_limited", 429)
            raw_token = request.headers.get(LIVE_TOKEN_HEADER)
            renewed = renew_live_session_token(raw_token)
            if renewed is None:
                return _json_error("unauthorized", 401)
            new_tok, new_claims = renewed
            return JSONResponse(
                {
                    "ok": True,
                    "token": new_tok,
                    "expires_at": new_claims.exp,
                    "ttl_seconds": max(1, new_claims.exp - new_claims.iat),
                },
                headers=_LIVE_ENDPOINT_HEADERS,
            )

        new_routes = [
            Route("/_agevision/live_frame", endpoint=_live_frame_endpoint, methods=["POST"]),
            Route("/_agevision/live_ack", endpoint=_live_ack_endpoint, methods=["POST"]),
            Route("/_agevision/live_stop", endpoint=_live_stop_endpoint, methods=["POST"]),
            Route("/_agevision/live_timing", endpoint=_live_timing_endpoint, methods=["GET"]),
            Route("/_agevision/live_refresh", endpoint=_live_refresh_endpoint, methods=["POST"]),
        ]
        existing_paths = {getattr(r, "path", None) for r in target_app.router.routes}
        for route in reversed(new_routes):
            if route.path not in existing_paths:
                target_app.router.routes.insert(0, route)
        try:
            from services.security_headers import install_starlette_security_headers
            install_starlette_security_headers(target_app)
        except Exception as exc:
            LOGGER.warning("security_headers_install_failed error_type=%s", type(exc).__name__)
        _MOUNTED_APP_IDS.add(app_id)
        return True
