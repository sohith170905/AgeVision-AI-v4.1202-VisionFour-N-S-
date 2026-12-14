"""Synthetic & fixture-based regression checks for the unified Group Analysis pipeline."""
from __future__ import annotations

import io
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image

from core.config import (
    BATCH_SIZE,
    CARDS_PER_PAGE,
    JOB_TIME_BUDGET_S,
    MAX_DETECT_SIDE,
    MAX_FACES,
    THUMB_SIZE,
    load_config,
)
from emotion.predictor import EmotionPredictor
from emotion.tta import STANDARD, TTA5
from services import face_pipeline
from services.face_pipeline import (
    classify_error_message,
    detect_faces_with_meta,
    predict_faces_chunked,
    run_group_analysis_job,
)

ROOT = Path(__file__).resolve().parents[1]


def test_expression_cache_retries_failed_load_and_shares_the_model_lock(monkeypatch):
    model = object()
    classes = ("Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise")
    attempts = iter((AttributeError("runtime initialization failed"), (model, classes, "digest")))

    def load():
        result = next(attempts)
        if isinstance(result, Exception):
            raise result
        return result

    face_pipeline.clear_emotion_assets_cache()
    monkeypatch.setattr(face_pipeline, "load_emotion_assets", load)
    try:
        with pytest.raises(AttributeError):
            face_pipeline.get_cached_emotion_predictor()
        dashboard, digest = face_pipeline.get_cached_emotion_predictor(face_detector=lambda image: [])
        service, service_digest = face_pipeline.get_cached_emotion_predictor()
        assert dashboard.model is service.model is model
        assert dashboard.model_lock is service.model_lock
        assert digest == service_digest == "digest"
    finally:
        face_pipeline.clear_emotion_assets_cache()


def test_group_expression_failure_keeps_age_gender_and_logs_internal_error(monkeypatch, caplog):
    internal_error = "tensorflow.python.trackable failure"

    def fail(*args, **kwargs):
        raise AttributeError(internal_error)

    monkeypatch.setattr(face_pipeline, "get_cached_emotion_predictor", fail)
    jpeg = (ROOT / "test_fixtures" / "multi_face.jpg").read_bytes()
    bundle, status, message = run_group_analysis_job(jpeg, "clientscan", include_emotion=True, root=ROOT)
    assert status == "results" and message is None
    assert bundle["predictions"]
    assert all("age" in prediction and "gender" in prediction for prediction in bundle["predictions"])
    assert bundle["emotion_error"] == "Facial expression estimation is temporarily unavailable. Please try again."
    assert internal_error in caplog.text


def _synthetic_jpeg_bytes(size=(640, 480), color=(140, 150, 160), exif_orientation: int | None = None) -> bytes:
    buf = io.BytesIO()
    img = Image.new("RGB", size, color)
    if exif_orientation is not None:
        exif = Image.Exif()
        exif[274] = exif_orientation
        img.save(buf, format="JPEG", exif=exif.tobytes())
    else:
        img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def test_group_config_constants_centralized():
    cfg = load_config(ROOT)
    assert MAX_DETECT_SIDE == 1600
    assert MAX_FACES == 150
    assert BATCH_SIZE == 16
    assert JOB_TIME_BUDGET_S == 180.0
    assert THUMB_SIZE == 112
    assert CARDS_PER_PAGE == 24
    assert cfg.max_faces == MAX_FACES
    assert cfg.max_image_pixels >= 50_000_000


def test_detect_faces_with_meta_prioritizes_largest_when_exceeding_max_faces():
    class _FakeYuNet:
        def setInputSize(self, _sz):
            return None

        def detect(self, _bgr):
            # Generate 180 well-spaced synthetic YuNet rows with varying sizes
            rows = []
            for idx in range(180):
                row = np.zeros(15, dtype=np.float32)
                row[0] = (idx % 18) * 160 + 10
                row[1] = (idx // 18) * 160 + 10
                side = 35.0 if idx < 30 else 95.0  # Last 150 are clearly larger
                row[2] = side
                row[3] = side
                # Valid landmark geometry inside box
                x, y = row[0], row[1]
                row[4], row[5] = x + 0.30 * side, y + 0.35 * side
                row[6], row[7] = x + 0.70 * side, y + 0.35 * side
                row[8], row[9] = x + 0.50 * side, y + 0.55 * side
                row[10], row[11] = x + 0.35 * side, y + 0.78 * side
                row[12], row[13] = x + 0.65 * side, y + 0.78 * side
                row[14] = 0.90
                rows.append(row)
            return 1, np.asarray(rows, dtype=np.float32)

    img = Image.new("RGB", (3000, 1800), (80, 90, 100))
    boxes, total, truncated = detect_faces_with_meta(
        img,
        detector=_FakeYuNet(),
        max_detect_side=4000,
        max_faces=MAX_FACES,
        root=ROOT,
    )
    assert total == 180
    assert truncated is True
    assert len(boxes) == MAX_FACES
    # Every selected box should be one of the large (95px) faces rather than the 35px faces
    assert all(min(b[2], b[3]) >= 90 for b in boxes)
    # Retained boxes remain ordered top-to-bottom, left-to-right
    assert boxes == sorted(boxes, key=lambda b: (b[1], b[0]))


def test_batched_emotion_predictor_handles_standard_tta5_cancel_and_budget():
    calls = []

    class _FakeEmotionModel:
        def __call__(self, batch, training=False):
            calls.append((batch.shape, training))
            out = np.zeros((batch.shape[0], 7), dtype=np.float32)
            out[:, 3] = 0.85  # Happy
            out[:, 4] = 0.15
            return out

    predictor = EmotionPredictor(
        _FakeEmotionModel(),
        ("Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"),
        lambda _im: [],
    )
    img = Image.new("RGB", (320, 240), (120, 120, 120))
    boxes = [(10, 10, 50, 50), (80, 10, 50, 50), (150, 10, 50, 50)]

    res_std = predictor.predict(img, mode=STANDARD, boxes=boxes, batch_size=16)
    assert len(res_std) == 3
    assert all(r["emotion"] == "Happy" for r in res_std)
    assert calls[0][0] == (3, 48, 48, 1)  # Single batched call for all 3 faces

    calls.clear()
    res_tta = predictor.predict(img, mode=TTA5, boxes=boxes, batch_size=16)
    assert len(res_tta) == 3
    assert calls[0][0] == (15, 48, 48, 1)  # 3 * 5 views in one batch

    # Cancel between chunks
    calls.clear()
    seen = {"n": 0}

    def _cancel_second():
        seen["n"] += 1
        return seen["n"] >= 2

    res_can = predictor.predict(img, mode=STANDARD, boxes=boxes, batch_size=1, cancel_check=_cancel_second)
    assert len(res_can) == 1


def test_group_pipeline_errors_cancel_partial_budget_and_oom_recovery():
    # Corrupt payload gives specific validation message
    b_bad, sk_bad, msg_bad = run_group_analysis_job(b"not an image", "gra_net", root=ROOT)
    assert b_bad is None and sk_bad == "error"
    assert "not a valid supported image" in (msg_bad or "").lower()

    # 0 faces detected gives specific no_face message
    b_zero, sk_zero, msg_zero = run_group_analysis_job(_synthetic_jpeg_bytes((320, 240)), "gra_net", root=ROOT)
    assert b_zero is None and sk_zero == "no_face"
    assert "0 faces detected" in (msg_zero or "")

    multi_bytes = (ROOT / "test_fixtures" / "multi_face.jpg").read_bytes()

    # Cancel cleanly between chunks
    cancel_state = {"ticks": 0}

    def _flip_cancel():
        cancel_state["ticks"] += 1
        return cancel_state["ticks"] >= 3

    b_can, sk_can, _ = run_group_analysis_job(
        multi_bytes, "gra_net", batch_size=2, cancel_check=_flip_cancel, root=ROOT
    )
    assert b_can is None and sk_can == "cancelled"

    # Inter-chunk budget returns partial results + warning rather than losing finished faces
    real_mono = time.monotonic
    t0 = real_mono()
    tick = {"count": 0}

    def _step_clock():
        tick["count"] += 1
        return t0 + (0.0 if tick["count"] <= 5 else 250.0)

    with patch("services.face_pipeline.time.monotonic", side_effect=_step_clock):
        b_part, sk_part, err_part = run_group_analysis_job(
            multi_bytes, "gra_net", batch_size=2, time_budget_s=10.0, root=ROOT
        )
    assert sk_part == "results" and err_part is None
    assert b_part["partial_timed_out"] is True
    assert 2 <= len(b_part["predictions"]) < 8
    assert b_part["warnings"]

    # OOM auto-downscale & retry once cleanly
    orig_chunk = predict_faces_chunked
    attempts = {"n": 0}

    def _oom_first(*args, **kwargs):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise MemoryError("Simulated OOM")
        return orig_chunk(*args, **kwargs)

    with patch("services.face_pipeline.predict_faces_chunked", side_effect=_oom_first):
        b_oom, sk_oom, err_oom = run_group_analysis_job(multi_bytes, "gra_net", root=ROOT)
    assert sk_oom == "results" and err_oom is None
    assert b_oom["oom_downscaled"] is True
    assert b_oom["warnings"]
    assert len(b_oom["predictions"]) >= 2

    # Error classification helper produces actionable messages
    code, msg = classify_error_message(MemoryError("OOM"))
    assert code == "out_of_memory" and "out of memory" in msg.lower()
