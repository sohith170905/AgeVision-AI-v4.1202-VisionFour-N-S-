"""Image preprocessing, quality, 12 MP memory, and concurrency-gate regression tests."""

from __future__ import annotations

import concurrent.futures
import pathlib
import sys
import threading
import time

import cv2
import numpy as np
import pytest
from PIL import Image

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from deployment_optimization.profiling.memory_profiler import PeakMemorySampler, get_process_memory_mb  # noqa: E402


def _reference_preprocess_face(image: Image.Image, bbox):
    """Exact pre-optimization reference implementation of emotion.preprocessing.preprocess_face."""
    if not isinstance(image, Image.Image):
        image = Image.fromarray(np.asarray(image))
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    x, y, width, height = (int(round(float(value))) for value in bbox)
    h, w = rgb.shape[:2]
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(w, x + width), min(h, y + height)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    crop = bgr[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (48, 48), interpolation=cv2.INTER_AREA)
    tensor = np.expand_dims(resized.astype(np.float32) / 255.0, axis=-1)
    return resized, tensor


def test_emotion_preprocess_face_bitwise_identical():
    """Crop-first preprocess_face must produce bitwise-identical arrays across RGB, RGBA, L, and ndarray inputs."""
    from emotion.preprocessing import preprocess_face

    src_path = REPO_ROOT / "test_fixtures" / "multi_face.jpg"
    with Image.open(src_path) as raw:
        rgb_img = raw.convert("RGB")
        rgba_img = raw.convert("RGBA")
        gray_img = raw.convert("L")

    boxes = [(50, 40, 120, 120), (-10, 20, 100, 110), (rgb_img.width - 80, rgb_img.height - 90, 120, 120)]
    for variant in (rgb_img, rgba_img, gray_img, np.asarray(rgb_img)):
        for box in boxes:
            ref_gray, ref_tensor = _reference_preprocess_face(variant, box)
            opt_gray, opt_tensor = preprocess_face(variant, box)
            np.testing.assert_array_equal(opt_gray, ref_gray)
            np.testing.assert_array_equal(opt_tensor, ref_tensor)


def test_quality_metrics_match_reference():
    """Optimized image_quality and face_quality must match pre-optimization reference values."""
    from services.quality import face_quality, image_quality

    with Image.open(REPO_ROOT / "test_fixtures" / "single_face.jpg") as src:
        img = src.convert("RGB")
    rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    ref_lum = float(gray.mean())
    ref_blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    opt_lum, opt_flags, opt_blur = image_quality(img)
    assert opt_lum == pytest.approx(ref_lum, rel=1e-12, abs=1e-12)
    assert opt_blur == pytest.approx(ref_blur, rel=1e-9, abs=1e-9)
    assert opt_flags == ()

    box = (30, 25, 120, 120)
    x1, y1, x2, y2 = 30, 25, 150, 145
    ref_face_blur = float(cv2.Laplacian(cv2.cvtColor(rgb[y1:y2, x1:x2], cv2.COLOR_RGB2GRAY), cv2.CV_64F).var())
    fq = face_quality(img, box)
    assert fq.flags == (() if ref_face_blur >= 18.0 else ("Face appears blurry; hold the camera steady or use a sharper image.",))


def test_12mp_preprocessing_and_detection_low_memory():
    """Verify 12 MP (4000x3000) YuNet + quality + emotion prep + crop avoids the +901 MB spike."""
    from emotion.preprocessing import preprocess_face
    from inference.api_engine import detect, load_detector
    from services.quality import face_quality, image_quality
    from ui.face_select import generate_face_crop

    # Warm detector so measurement captures per-image pipeline overhead, not model init
    load_detector()
    with Image.open(REPO_ROOT / "test_fixtures" / "multi_face.jpg") as src:
        img_12mp = src.convert("RGB").resize((4000, 3000), Image.Resampling.BILINEAR)

    rss_before = get_process_memory_mb()["rss_mb"]
    with PeakMemorySampler() as sampler:
        boxes = detect(img_12mp)
        image_quality(img_12mp)
        for box in boxes[:10]:
            face_quality(img_12mp, box)
            preprocess_face(img_12mp, box)
            generate_face_crop(img_12mp, box, size=120, circular=True)

    delta_peak = sampler.max_rss_mb - rss_before
    assert len(boxes) >= 2
    assert delta_peak < 350.0, f"12 MP preprocessing peak delta too high: {delta_peak:.1f} MB"


def test_inference_semaphore_limits_concurrency_and_times_out(monkeypatch):
    """Verify inference_slot bounds parallel CPU-heavy runs cleanly and enforces timeout."""
    import services.analysis as analysis_mod

    monkeypatch.setenv("AGEVISION_MAX_CONCURRENT_INFERENCE", "2")
    monkeypatch.setattr(analysis_mod, "_INFERENCE_SEMAPHORE", None)
    monkeypatch.setattr(analysis_mod, "_SEMAPHORE_LIMIT", None)

    active = {"count": 0, "max": 0}
    lock = threading.Lock()
    barrier = threading.Barrier(5)

    def _work():
        barrier.wait()
        with analysis_mod.inference_slot(timeout_s=5.0):
            with lock:
                active["count"] += 1
                active["max"] = max(active["max"], active["count"])
            time.sleep(0.12)
            with lock:
                active["count"] -= 1
        return True

    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        results = [f.result(timeout=15) for f in [pool.submit(_work) for _ in range(5)]]

    assert all(results)
    assert active["max"] <= 2

    # Verify timeout triggers clean TimeoutError when slots are occupied
    sem = analysis_mod.get_inference_semaphore()
    sem.acquire()
    sem.acquire()
    try:
        with pytest.raises(TimeoutError):
            with analysis_mod.inference_slot(timeout_s=0.05):
                pass
    finally:
        sem.release()
        sem.release()
        monkeypatch.setattr(analysis_mod, "_INFERENCE_SEMAPHORE", None)
        monkeypatch.setattr(analysis_mod, "_SEMAPHORE_LIMIT", None)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
