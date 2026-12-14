"""Prediction semantics & 12 MP downscaled detection consistency tests."""

from __future__ import annotations

import io
import pathlib
import sys

import numpy as np
import pytest
from PIL import Image

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _box_iou(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    if inter <= 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / float(max(union, 1))


def test_single_and_multi_face_predictions_consistent():
    """Verify AgeVision ONNX + TTA-5 Expression outputs remain deterministic on real fixtures."""
    from inference.api_engine import analyze

    single_bytes = (REPO_ROOT / "test_fixtures" / "single_face.jpg").read_bytes()
    r1 = analyze(single_bytes, include_emotion=True)
    r2 = analyze(single_bytes, include_emotion=True)

    assert r1["face_count"] == r2["face_count"] >= 1
    assert r1["expression_sha256"] == r2["expression_sha256"]
    for f1, f2 in zip(r1["faces"], r2["faces"]):
        assert f1["bbox"] == f2["bbox"]
        assert f1["gender"] == f2["gender"]
        assert f1["age"] == f2["age"]
        assert f1["age_raw"] == pytest.approx(f2["age_raw"], abs=1e-4)
        assert f1["expression"]["label"] == f2["expression"]["label"]
        assert f1["expression"]["confidence"] == pytest.approx(f2["expression"]["confidence"], abs=1e-4)

    multi_bytes = (REPO_ROOT / "test_fixtures" / "multi_face.jpg").read_bytes()
    rm = analyze(multi_bytes, include_emotion=True)
    assert rm["face_count"] >= 2
    assert all("expression" in f and f["age"] >= 0 for f in rm["faces"])


def test_12mp_scaled_detection_preserves_faces_and_predictions(monkeypatch):
    """Detection downscaling (<=1600px) on a 4000x3000 12 MP image must match native 4000x3000 YuNet detections and downstream predictions."""
    from inference import api_engine

    with Image.open(REPO_ROOT / "test_fixtures" / "multi_face.jpg") as src:
        img_12mp = src.convert("RGB").resize((4000, 3000), Image.Resampling.BILINEAR)
    buf_12mp = io.BytesIO()
    img_12mp.save(buf_12mp, format="JPEG", quality=92)
    payload_12mp = buf_12mp.getvalue()

    res_scaled = api_engine.analyze(payload_12mp, include_emotion=True)
    monkeypatch.setattr(api_engine, "MAX_DETECT_DIMENSION", 10000)
    res_native = api_engine.analyze(payload_12mp, include_emotion=True)

    assert res_scaled["face_count"] == res_native["face_count"] == 8
    for f_nat in res_native["faces"]:
        nat_box = (
            f_nat["bbox"]["x"],
            f_nat["bbox"]["y"],
            f_nat["bbox"]["width"],
            f_nat["bbox"]["height"],
        )
        best = max(
            res_scaled["faces"],
            key=lambda cand: _box_iou(
                nat_box,
                (cand["bbox"]["x"], cand["bbox"]["y"], cand["bbox"]["width"], cand["bbox"]["height"]),
            ),
        )
        best_box = (
            best["bbox"]["x"],
            best["bbox"]["y"],
            best["bbox"]["width"],
            best["bbox"]["height"],
        )
        assert _box_iou(nat_box, best_box) >= 0.50
        assert best["gender"] == f_nat["gender"]
        assert abs(best["age"] - f_nat["age"]) <= 3
        assert best["expression"]["label"] == f_nat["expression"]["label"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
