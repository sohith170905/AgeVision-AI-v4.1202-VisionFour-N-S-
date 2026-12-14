"""Memory profiler for AgeVision AI (zero extra third-party dependencies).

Measures Windows Working Set / Private Bytes / Peak Working Set (or Linux
/proc/self/status VmRSS / VmHWM on POSIX) plus Python tracemalloc across:
  1. Baseline Python & library imports
  2. Individual model loads (YuNet, Haar, AgeVision ONNX, GRA_Net Keras, Expression CNN)
  3. Combined runtime stacks (AgeVision ONNX + Expression CNN, all models)
  4. Single & group image inference (with and without Emotion TTA-5)
  5. Image preprocessing copy overhead (200x200, 1024x768, 4000x3000)
  6. Repeated predictions memory retention (postScriptGC=false vs gc.collect)
  7. LiveInferenceProcessor synthetic frame processing
  8. Live `streamlit run app.py` server process RSS at startup and after GET /health
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import gc
import io
import json
import os
import pathlib
import socket
import subprocess
import sys
import tempfile
import threading
import time
import tracemalloc
import urllib.request
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
LOGS_DIR = pathlib.Path(__file__).resolve().parents[1] / "logs"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# ---------------------------------------------------------------------------
# Cross-platform process memory helpers (stdlib only)
# ---------------------------------------------------------------------------

if os.name == "nt":
    class _PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
        _fields_ = [
            ("cb", wt.DWORD),
            ("PageFaultCount", wt.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
            ("PrivateUsage", ctypes.c_size_t),
        ]

    _K32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _K32.GetCurrentProcess.restype = wt.HANDLE
    _K32.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
    _K32.OpenProcess.restype = wt.HANDLE
    _K32.CloseHandle.argtypes = [wt.HANDLE]
    _K32.CloseHandle.restype = wt.BOOL
    _K32.K32GetProcessMemoryInfo.argtypes = [
        wt.HANDLE,
        ctypes.POINTER(_PROCESS_MEMORY_COUNTERS_EX),
        wt.DWORD,
    ]
    _K32.K32GetProcessMemoryInfo.restype = wt.BOOL
    _PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    _PROCESS_VM_READ = 0x0010

    class _PROCESSENTRY32(ctypes.Structure):
        _fields_ = [
            ("dwSize", wt.DWORD),
            ("cntUsage", wt.DWORD),
            ("th32ProcessID", wt.DWORD),
            ("th32DefaultHeapID", ctypes.POINTER(ctypes.c_ulong)),
            ("th32ModuleID", wt.DWORD),
            ("cntThreads", wt.DWORD),
            ("th32ParentProcessID", wt.DWORD),
            ("pcPriClassBase", wt.LONG),
            ("dwFlags", wt.DWORD),
            ("szExeFile", ctypes.c_char * 260),
        ]

    _K32.CreateToolhelp32Snapshot.argtypes = [wt.DWORD, wt.DWORD]
    _K32.CreateToolhelp32Snapshot.restype = wt.HANDLE
    _K32.Process32First.argtypes = [wt.HANDLE, ctypes.POINTER(_PROCESSENTRY32)]
    _K32.Process32First.restype = wt.BOOL
    _K32.Process32Next.argtypes = [wt.HANDLE, ctypes.POINTER(_PROCESSENTRY32)]
    _K32.Process32Next.restype = wt.BOOL
    _TH32CS_SNAPPROCESS = 0x00000002


def get_process_tree_pids(root_pid: int) -> list[int]:
    """Return root_pid plus all descendant PIDs (handles Windows venv python launcher)."""
    pids = [int(root_pid)]
    if os.name == "nt":
        snap = _K32.CreateToolhelp32Snapshot(_TH32CS_SNAPPROCESS, 0)
        if snap and snap != wt.HANDLE(-1).value:
            try:
                children_by_parent: dict[int, list[int]] = {}
                entry = _PROCESSENTRY32()
                entry.dwSize = ctypes.sizeof(_PROCESSENTRY32)
                ok = _K32.Process32First(snap, ctypes.byref(entry))
                while ok:
                    children_by_parent.setdefault(int(entry.th32ParentProcessID), []).append(int(entry.th32ProcessID))
                    ok = _K32.Process32Next(snap, ctypes.byref(entry))
                queue = [int(root_pid)]
                seen = {int(root_pid)}
                while queue:
                    cur = queue.pop(0)
                    for child in children_by_parent.get(cur, ()):
                        if child not in seen:
                            seen.add(child)
                            pids.append(child)
                            queue.append(child)
            finally:
                _K32.CloseHandle(snap)
    return pids


def get_process_tree_memory_mb(root_pid: int) -> dict[str, Any]:
    """Sum memory across root_pid and any child processes spawned by a launcher stub."""
    pids = get_process_tree_pids(root_pid)
    per_pid = {}
    total_rss = 0.0
    total_peak = 0.0
    total_priv = 0.0
    for pid in pids:
        m = get_pid_memory_mb(pid)
        per_pid[str(pid)] = m
        total_rss += m["rss_mb"]
        total_peak += m["peak_rss_mb"]
        total_priv += m["private_mb"]
    return {
        "rss_mb": round(total_rss, 2),
        "peak_rss_mb": round(total_peak, 2),
        "private_mb": round(total_priv, 2),
        "pids": per_pid,
    }


def terminate_process_tree(proc: subprocess.Popen) -> None:
    """Terminate a Popen process and all descendant processes cleanly."""
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
            capture_output=True,
            check=False,
        )
    else:
        proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()


def get_pid_memory_mb(pid: int | None = None) -> dict[str, float]:
    """Return process RSS/WorkingSet, Peak RSS/WS, and Private MB for pid (or current process)."""
    if os.name == "nt":
        pmc = _PROCESS_MEMORY_COUNTERS_EX()
        pmc.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS_EX)
        close_after = False
        if pid is None or pid == os.getpid():
            handle = _K32.GetCurrentProcess()
        else:
            handle = _K32.OpenProcess(
                _PROCESS_QUERY_LIMITED_INFORMATION | _PROCESS_VM_READ,
                False,
                int(pid),
            )
            if not handle:
                handle = _K32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
            close_after = bool(handle)
        if not handle:
            return {"rss_mb": 0.0, "peak_rss_mb": 0.0, "private_mb": 0.0}
        try:
            ok = _K32.K32GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb)
            if not ok:
                return {"rss_mb": 0.0, "peak_rss_mb": 0.0, "private_mb": 0.0}
            mib = 1024.0 * 1024.0
            return {
                "rss_mb": round(pmc.WorkingSetSize / mib, 2),
                "peak_rss_mb": round(pmc.PeakWorkingSetSize / mib, 2),
                "private_mb": round(pmc.PrivateUsage / mib, 2),
            }
        finally:
            if close_after:
                _K32.CloseHandle(handle)

    # POSIX / Linux fallback
    target_pid = "self" if pid is None or pid == os.getpid() else str(int(pid))
    status_path = pathlib.Path(f"/proc/{target_pid}/status")
    rss_kb = 0.0
    hwm_kb = 0.0
    anon_kb = 0.0
    if status_path.exists():
        for line in status_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("VmRSS:"):
                rss_kb = float(line.split()[1])
            elif line.startswith("VmHWM:"):
                hwm_kb = float(line.split()[1])
            elif line.startswith("RssAnon:"):
                anon_kb = float(line.split()[1])
    return {
        "rss_mb": round(rss_kb / 1024.0, 2),
        "peak_rss_mb": round(hwm_kb / 1024.0, 2),
        "private_mb": round((anon_kb or rss_kb) / 1024.0, 2),
    }


def get_process_memory_mb() -> dict[str, float]:
    return get_pid_memory_mb(None)


class PeakMemorySampler:
    """Background sampler polling current process RSS every interval_s to capture spikes."""

    def __init__(self, interval_s: float = 0.02, pid: int | None = None):
        self.interval_s = interval_s
        self.pid = pid
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.samples: list[dict[str, float]] = []
        self.max_rss_mb = 0.0
        self.max_private_mb = 0.0

    def __enter__(self) -> "PeakMemorySampler":
        self._stop.clear()
        self._sample_once()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self._sample_once()

    def _sample_once(self) -> None:
        m = get_pid_memory_mb(self.pid)
        self.samples.append(m)
        if m["rss_mb"] > self.max_rss_mb:
            self.max_rss_mb = m["rss_mb"]
        if m["private_mb"] > self.max_private_mb:
            self.max_private_mb = m["private_mb"]

    def _run(self) -> None:
        while not self._stop.is_set():
            self._sample_once()
            time.sleep(self.interval_s)


# ---------------------------------------------------------------------------
# Subprocess worker stages (isolated per measurement)
# ---------------------------------------------------------------------------

def _load_registry_paths():
    from core.model_registry import load_registry, resolve_model_path
    reg = load_registry(REPO_ROOT)
    return reg, {k: resolve_model_path(REPO_ROOT, v) for k, v in reg["models"].items()}


def _synthetic_photo_bytes(width: int, height: int, faces_hint: bool = False) -> bytes:
    """Create valid JPEG image bytes in memory."""
    from PIL import Image
    import numpy as np
    if faces_hint:
        # Tile multi_face.jpg into a larger canvas so real faces exist at high resolution
        src = Image.open(REPO_ROOT / "test_fixtures" / "multi_face.jpg").convert("RGB")
        canvas = Image.new("RGB", (width, height), (128, 128, 128))
        for y in range(0, height, src.height):
            for x in range(0, width, src.width):
                canvas.paste(src, (x, y))
        buf = io.BytesIO()
        canvas.save(buf, format="JPEG", quality=85)
        return buf.getvalue()
    arr = np.full((height, width, 3), 128, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _detect_yunet_boxes(detector, lock, pil_image):
    import cv2
    import numpy as np
    rgb = np.asarray(pil_image.convert("RGB"))
    h, w = rgb.shape[:2]
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    with lock:
        detector.setInputSize((w, h))
        _, detections = detector.detect(bgr)
    if detections is None:
        return []
    boxes = []
    for row in detections:
        x, y, bw, bh = (int(round(v)) for v in row[:4])
        if float(row[14]) >= 0.60 and bw >= 24 and bh >= 24:
            boxes.append((max(0, x), max(0, y), min(bw, w - max(0, x)), min(bh, h - max(0, y))))
    boxes.sort(key=lambda b: (b[1], b[0]))
    return boxes


def _run_agevision_onnx(session, input_name, pil_image, box):
    import numpy as np
    from PIL import Image
    x, y, w, h = map(int, box)
    px, py = int(w * 0.10), int(h * 0.10)
    crop = pil_image.crop((max(0, x - px), max(0, y - py), min(pil_image.width, x + w + px), min(pil_image.height, y + h + py)))
    resized = crop.convert("RGB").resize((224, 224), Image.Resampling.BICUBIC)
    pixels = np.asarray(resized, dtype=np.float32) / 255.0
    mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
    tensor = np.ascontiguousarray(((pixels - mean) / std).transpose(2, 0, 1)[None, ...])
    return session.run(None, {input_name: tensor})


def _run_stage(stage: str) -> dict[str, Any]:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    result: dict[str, Any] = {"stage": stage}
    t0 = time.perf_counter()

    if stage == "baseline_python":
        result["memory"] = get_process_memory_mb()
        result["threads"] = threading.active_count()

    elif stage == "dashboard_imports":
        m_before = get_process_memory_mb()
        import streamlit  # noqa: F401
        import altair  # noqa: F401
        import cv2  # noqa: F401
        import numpy  # noqa: F401
        import pandas  # noqa: F401
        import sqlalchemy  # noqa: F401
        from PIL import Image  # noqa: F401
        m_after = get_process_memory_mb()
        result["before"] = m_before
        result["after"] = m_after
        result["delta_rss_mb"] = round(m_after["rss_mb"] - m_before["rss_mb"], 2)
        result["delta_private_mb"] = round(m_after["private_mb"] - m_before["private_mb"], 2)

    elif stage == "yunet":
        import cv2
        _, paths = _load_registry_paths()
        m_before = get_process_memory_mb()
        t_load = time.perf_counter()
        detector = cv2.FaceDetectorYN_create(str(paths["yunet"]), "", (320, 320), 0.60, 0.30, 5000)
        load_ms = (time.perf_counter() - t_load) * 1000.0
        m_after_load = get_process_memory_mb()
        from PIL import Image
        img = Image.open(REPO_ROOT / "test_fixtures" / "multi_face.jpg").convert("RGB")
        with PeakMemorySampler() as sampler:
            boxes = _detect_yunet_boxes(detector, threading.Lock(), img)
        m_after_infer = get_process_memory_mb()
        result.update({
            "before": m_before,
            "after_load": m_after_load,
            "after_infer": m_after_infer,
            "peak_infer": {"rss_mb": sampler.max_rss_mb, "private_mb": sampler.max_private_mb},
            "load_ms": round(load_ms, 2),
            "faces_detected": len(boxes),
        })

    elif stage == "haar":
        import cv2
        import numpy as np
        from PIL import Image
        m_before = get_process_memory_mb()
        t_load = time.perf_counter()
        cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        load_ms = (time.perf_counter() - t_load) * 1000.0
        m_after_load = get_process_memory_mb()
        img = np.array(Image.open(REPO_ROOT / "test_fixtures" / "multi_face.jpg").convert("RGB"))
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        with PeakMemorySampler() as sampler:
            faces = cascade.detectMultiScale(gray, scaleFactor=1.08, minNeighbors=5, minSize=(35, 35))
        m_after_infer = get_process_memory_mb()
        result.update({
            "before": m_before,
            "after_load": m_after_load,
            "after_infer": m_after_infer,
            "peak_infer": {"rss_mb": sampler.max_rss_mb, "private_mb": sampler.max_private_mb},
            "load_ms": round(load_ms, 2),
            "faces_detected": 0 if faces is None else len(faces),
        })

    elif stage == "agevision_onnx":
        import cv2
        import onnxruntime as ort
        from PIL import Image
        _, paths = _load_registry_paths()
        from services.analysis import get_cpu_thread_budget
        m_before = get_process_memory_mb()
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.intra_op_num_threads = get_cpu_thread_budget()
        opts.inter_op_num_threads = 1
        t_load = time.perf_counter()
        with PeakMemorySampler() as load_sampler:
            session = ort.InferenceSession(str(paths["agevision_onnx"]), sess_options=opts, providers=["CPUExecutionProvider"])
        load_ms = (time.perf_counter() - t_load) * 1000.0
        m_after_load = get_process_memory_mb()
        input_name = session.get_inputs()[0].name

        detector = cv2.FaceDetectorYN_create(str(paths["yunet"]), "", (320, 320), 0.60, 0.30, 5000)
        det_lock = threading.Lock()
        single_img = Image.open(REPO_ROOT / "test_fixtures" / "single_face.jpg").convert("RGB")
        single_boxes = _detect_yunet_boxes(detector, det_lock, single_img) or [(0, 0, single_img.width, single_img.height)]
        with PeakMemorySampler() as single_sampler:
            t_s = time.perf_counter()
            _run_agevision_onnx(session, input_name, single_img, single_boxes[0])
            single_ms = (time.perf_counter() - t_s) * 1000.0
        m_after_single = get_process_memory_mb()

        multi_img = Image.open(REPO_ROOT / "test_fixtures" / "multi_face.jpg").convert("RGB")
        multi_boxes = _detect_yunet_boxes(detector, det_lock, multi_img)
        with PeakMemorySampler() as multi_sampler:
            t_m = time.perf_counter()
            for box in multi_boxes:
                _run_agevision_onnx(session, input_name, multi_img, box)
            multi_ms = (time.perf_counter() - t_m) * 1000.0
        m_after_multi = get_process_memory_mb()
        gc.collect()
        m_after_gc = get_process_memory_mb()

        result.update({
            "before": m_before,
            "after_load": m_after_load,
            "peak_during_load": {"rss_mb": load_sampler.max_rss_mb, "private_mb": load_sampler.max_private_mb},
            "load_ms": round(load_ms, 2),
            "after_single": m_after_single,
            "peak_single": {"rss_mb": single_sampler.max_rss_mb, "private_mb": single_sampler.max_private_mb},
            "single_ms": round(single_ms, 2),
            "multi_faces": len(multi_boxes),
            "after_multi": m_after_multi,
            "peak_multi": {"rss_mb": multi_sampler.max_rss_mb, "private_mb": multi_sampler.max_private_mb},
            "multi_ms": round(multi_ms, 2),
            "after_gc": m_after_gc,
        })

    elif stage == "gra_net_tf":
        import numpy as np
        from PIL import Image
        m_before = get_process_memory_mb()
        t_imp = time.perf_counter()
        import tensorflow as tf
        from gra_net import _GatedBlend
        tf_import_ms = (time.perf_counter() - t_imp) * 1000.0
        m_after_tf_import = get_process_memory_mb()

        _, paths = _load_registry_paths()
        t_load = time.perf_counter()
        with PeakMemorySampler() as load_sampler:
            model = tf.keras.models.load_model(paths["gra_net_compact"], compile=False, custom_objects={"_GatedBlend": _GatedBlend})
        load_ms = (time.perf_counter() - t_load) * 1000.0
        m_after_load = get_process_memory_mb()

        img = Image.open(REPO_ROOT / "test_fixtures" / "single_face.jpg").convert("RGB").resize((32, 32))
        arr = np.asarray(img, dtype=np.float32)[None, ...] / 255.0
        with PeakMemorySampler() as infer_sampler:
            t_first = time.perf_counter()
            model.predict(arr, verbose=0)
            first_infer_ms = (time.perf_counter() - t_first) * 1000.0
            t_second = time.perf_counter()
            model.predict(arr, verbose=0)
            second_infer_ms = (time.perf_counter() - t_second) * 1000.0
        m_after_infer = get_process_memory_mb()
        gc.collect()
        m_after_gc = get_process_memory_mb()
        result.update({
            "before": m_before,
            "after_tf_import": m_after_tf_import,
            "tf_import_ms": round(tf_import_ms, 2),
            "after_load": m_after_load,
            "peak_during_load": {"rss_mb": load_sampler.max_rss_mb, "private_mb": load_sampler.max_private_mb},
            "load_ms": round(load_ms, 2),
            "after_infer": m_after_infer,
            "peak_infer": {"rss_mb": infer_sampler.max_rss_mb, "private_mb": infer_sampler.max_private_mb},
            "first_infer_ms": round(first_infer_ms, 2),
            "second_infer_ms": round(second_infer_ms, 2),
            "after_gc": m_after_gc,
        })

    elif stage == "emotion_tf":
        import cv2
        from PIL import Image
        _, paths = _load_registry_paths()
        detector = cv2.FaceDetectorYN_create(str(paths["yunet"]), "", (320, 320), 0.60, 0.30, 5000)
        det_lock = threading.Lock()
        m_before = get_process_memory_mb()
        t_load = time.perf_counter()
        from emotion.model_loader import load_emotion_assets
        from emotion.predictor import EmotionPredictor
        from emotion.tta import STANDARD, TTA5
        with PeakMemorySampler() as load_sampler:
            model, classes, _ = load_emotion_assets()
        load_ms = (time.perf_counter() - t_load) * 1000.0
        predictor = EmotionPredictor(model, classes, lambda im: _detect_yunet_boxes(detector, det_lock, im))
        m_after_load = get_process_memory_mb()

        multi_img = Image.open(REPO_ROOT / "test_fixtures" / "multi_face.jpg").convert("RGB")
        multi_boxes = _detect_yunet_boxes(detector, det_lock, multi_img)

        with PeakMemorySampler() as std_sampler:
            t_std = time.perf_counter()
            predictor.predict(multi_img, mode=STANDARD, boxes=multi_boxes)
            std_ms = (time.perf_counter() - t_std) * 1000.0
        m_after_std = get_process_memory_mb()

        with PeakMemorySampler() as tta_sampler:
            t_tta = time.perf_counter()
            predictor.predict(multi_img, mode=TTA5, boxes=multi_boxes)
            tta_ms = (time.perf_counter() - t_tta) * 1000.0
        m_after_tta = get_process_memory_mb()

        result.update({
            "before": m_before,
            "after_load": m_after_load,
            "peak_during_load": {"rss_mb": load_sampler.max_rss_mb, "private_mb": load_sampler.max_private_mb},
            "load_ms": round(load_ms, 2),
            "multi_faces": len(multi_boxes),
            "standard_ms": round(std_ms, 2),
            "after_standard": m_after_std,
            "peak_standard": {"rss_mb": std_sampler.max_rss_mb, "private_mb": std_sampler.max_private_mb},
            "tta5_ms": round(tta_ms, 2),
            "after_tta5": m_after_tta,
            "peak_tta5": {"rss_mb": tta_sampler.max_rss_mb, "private_mb": tta_sampler.max_private_mb},
        })

    elif stage == "combined_onnx_plus_emotion":
        import cv2
        import onnxruntime as ort
        from PIL import Image
        _, paths = _load_registry_paths()
        m_start = get_process_memory_mb()
        detector = cv2.FaceDetectorYN_create(str(paths["yunet"]), "", (320, 320), 0.60, 0.30, 5000)
        m_after_yunet = get_process_memory_mb()

        from services.analysis import get_cpu_thread_budget
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.intra_op_num_threads = get_cpu_thread_budget()
        opts.inter_op_num_threads = 1
        session = ort.InferenceSession(str(paths["agevision_onnx"]), sess_options=opts, providers=["CPUExecutionProvider"])
        input_name = session.get_inputs()[0].name
        m_after_onnx = get_process_memory_mb()

        from emotion.model_loader import load_emotion_assets
        from emotion.predictor import EmotionPredictor
        from emotion.tta import TTA5
        emo_model, classes, _ = load_emotion_assets()
        predictor = EmotionPredictor(emo_model, classes, lambda im: _detect_yunet_boxes(detector, threading.Lock(), im))
        m_after_emotion = get_process_memory_mb()

        multi_img = Image.open(REPO_ROOT / "test_fixtures" / "multi_face.jpg").convert("RGB")
        boxes = _detect_yunet_boxes(detector, threading.Lock(), multi_img)
        with PeakMemorySampler() as run_sampler:
            for b in boxes:
                _run_agevision_onnx(session, input_name, multi_img, b)
            predictor.predict(multi_img, mode=TTA5, boxes=boxes)
        m_after_run = get_process_memory_mb()
        gc.collect()
        m_after_gc = get_process_memory_mb()
        result.update({
            "start": m_start,
            "after_yunet": m_after_yunet,
            "after_onnx": m_after_onnx,
            "after_emotion": m_after_emotion,
            "peak_combined_infer": {"rss_mb": run_sampler.max_rss_mb, "private_mb": run_sampler.max_private_mb},
            "after_infer": m_after_run,
            "after_gc": m_after_gc,
        })

    elif stage == "combined_all_models":
        import cv2
        import onnxruntime as ort
        import tensorflow as tf
        from gra_net import _GatedBlend
        from emotion.model_loader import load_emotion_assets
        _, paths = _load_registry_paths()
        m_start = get_process_memory_mb()
        _det = cv2.FaceDetectorYN_create(str(paths["yunet"]), "", (320, 320), 0.60, 0.30, 5000)
        _haar = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        m_after_det = get_process_memory_mb()

        from services.analysis import get_cpu_thread_budget
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = get_cpu_thread_budget()
        opts.inter_op_num_threads = 1
        _ort_sess = ort.InferenceSession(str(paths["agevision_onnx"]), sess_options=opts, providers=["CPUExecutionProvider"])
        m_after_onnx = get_process_memory_mb()

        _gra = tf.keras.models.load_model(paths["gra_net_compact"], compile=False, custom_objects={"_GatedBlend": _GatedBlend})
        m_after_gra = get_process_memory_mb()

        _emo, _, _ = load_emotion_assets()
        m_after_all = get_process_memory_mb()
        result.update({
            "start": m_start,
            "after_detectors": m_after_det,
            "after_onnx": m_after_onnx,
            "after_gra": m_after_gra,
            "after_all": m_after_all,
        })

    elif stage == "repeated_predictions":
        import cv2
        import onnxruntime as ort
        import tensorflow as tf
        from PIL import Image
        from gra_net import _GatedBlend
        from emotion.model_loader import load_emotion_assets
        from emotion.predictor import EmotionPredictor
        from emotion.tta import TTA5
        from services.uploads import decode_image
        from services.quality import image_quality, face_quality

        _, paths = _load_registry_paths()
        detector = cv2.FaceDetectorYN_create(str(paths["yunet"]), "", (320, 320), 0.60, 0.30, 5000)
        det_lock = threading.Lock()
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = max(1, min(4, os.cpu_count() or 1))
        session = ort.InferenceSession(str(paths["agevision_onnx"]), sess_options=opts, providers=["CPUExecutionProvider"])
        input_name = session.get_inputs()[0].name
        emo_model, classes, _ = load_emotion_assets()
        predictor = EmotionPredictor(emo_model, classes, lambda im: _detect_yunet_boxes(detector, det_lock, im))
        gra_model = tf.keras.models.load_model(paths["gra_net_compact"], compile=False, custom_objects={"_GatedBlend": _GatedBlend})

        raw_bytes = (REPO_ROOT / "test_fixtures" / "multi_face.jpg").read_bytes()
        # Simulate postScriptGC = false (no explicit gc.collect between runs)
        tracemalloc.start()
        no_gc_series = []
        retained_bundles = []  # Simulates user session cache if keeping latest bundle only vs multiple
        for i in range(1, 26):
            img = decode_image(raw_bytes, max_bytes=16 * 1024 * 1024, max_pixels=40_000_000)
            boxes = _detect_yunet_boxes(detector, det_lock, img)
            for b in boxes:
                _run_agevision_onnx(session, input_name, img, b)
            predictor.predict(img, mode=TTA5, boxes=boxes)
            image_quality(img)
            for b in boxes:
                face_quality(img, b)
            if i % 5 == 0 or i == 1:
                cur_tm, peak_tm = tracemalloc.get_traced_memory()
                mem = get_process_memory_mb()
                no_gc_series.append({
                    "iteration": i,
                    **mem,
                    "tracemalloc_cur_mb": round(cur_tm / (1024**2), 2),
                    "tracemalloc_peak_mb": round(peak_tm / (1024**2), 2),
                })

        gc.collect()
        after_gc_mem = get_process_memory_mb()
        cur_tm, peak_tm = tracemalloc.get_traced_memory()

        # Also test GRA_Net model.predict() vs model(..., training=False) repeated calls
        import numpy as np
        x = np.zeros((1, 32, 32, 3), dtype=np.float32)
        gra_model.predict(x, verbose=0)  # warmup
        m_gra_start = get_process_memory_mb()
        for _ in range(30):
            gra_model.predict(x, verbose=0)
        m_gra_predict_end = get_process_memory_mb()
        gc.collect()
        m_gra_predict_gc = get_process_memory_mb()
        tracemalloc.stop()

        result.update({
            "no_gc_series": no_gc_series,
            "after_explicit_gc": {
                **after_gc_mem,
                "tracemalloc_cur_mb": round(cur_tm / (1024**2), 2),
            },
            "gra_30x_predict_start": m_gra_start,
            "gra_30x_predict_end": m_gra_predict_end,
            "gra_30x_predict_after_gc": m_gra_predict_gc,
        })

    elif stage == "image_preprocessing_copies":
        import cv2
        import numpy as np
        from PIL import Image
        from services.uploads import decode_image
        from services.quality import image_quality, face_quality
        from emotion.preprocessing import preprocess_face as emo_preprocess_face
        from emotion.tta import TTA5, build_input_batch
        from inference.api_engine import detect as api_detect, load_detector as api_load_detector
        from ui.live_camera_ui import draw_live_camera_detections

        api_load_detector()

        cases = [
            ("200x200_single", (REPO_ROOT / "test_fixtures" / "single_face.jpg").read_bytes()),
            ("1024x768_multi", (REPO_ROOT / "test_fixtures" / "multi_face.jpg").read_bytes()),
            ("4000x3000_12MP", _synthetic_photo_bytes(4000, 3000, faces_hint=True)),
        ]
        case_results = []
        tracemalloc.start()
        for label, payload in cases:
            gc.collect()
            tracemalloc.reset_peak()
            m0 = get_process_memory_mb()
            t0_c = time.perf_counter()
            img = decode_image(payload, max_bytes=16 * 1024 * 1024, max_pixels=40_000_000)
            t_dec = (time.perf_counter() - t0_c) * 1000.0

            t_det0 = time.perf_counter()
            boxes = api_detect(img)[:80]
            t_det = (time.perf_counter() - t_det0) * 1000.0

            # Measure emotion preprocess_face which converts FULL image RGB->BGR per face!
            t_emo0 = time.perf_counter()
            for box in boxes[:10]:
                gray, _ = emo_preprocess_face(img, box)
                _ = build_input_batch(gray, TTA5)
            t_emo_prep = (time.perf_counter() - t_emo0) * 1000.0

            # Measure quality + live_camera_ui RGBA alpha_composite + PNG export
            image_quality(img)
            for box in boxes[:10]:
                face_quality(img, box)
            preds = [{"gender": "Female", "age": 28, "emotion": "Happy"} for _ in boxes[:10]]
            annotated = draw_live_camera_detections(img, boxes[:10], preds, hud_text="Test HUD")
            png_buf = io.BytesIO()
            annotated.save(png_buf, format="PNG")
            png_kb = round(len(png_buf.getvalue()) / 1024.0, 2)

            m1 = get_process_memory_mb()
            cur_tm, peak_tm = tracemalloc.get_traced_memory()
            case_results.append({
                "label": label,
                "payload_kb": round(len(payload) / 1024.0, 2),
                "dimensions": list(img.size),
                "faces_detected": len(boxes),
                "decode_ms": round(t_dec, 2),
                "yunet_fullres_ms": round(t_det, 2),
                "emo_prep_10faces_ms": round(t_emo_prep, 2),
                "annotated_png_kb": png_kb,
                "rss_before_mb": m0["rss_mb"],
                "rss_after_mb": m1["rss_mb"],
                "peak_rss_mb": m1["peak_rss_mb"],
                "tracemalloc_peak_mb": round(peak_tm / (1024**2), 2),
            })
            del img, annotated, png_buf
        tracemalloc.stop()
        result["cases"] = case_results

    elif stage == "live_streamlit_server":
        # Start a real `streamlit run app.py` server in an isolated temp DB and measure startup RAM
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = pathlib.Path(tmpdir) / "live_probe.db"
            sock = socket.socket()
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
            sock.close()

            env = os.environ.copy()
            env["DATABASE_URL"] = f"sqlite:///{db_path.as_posix()}"
            env["TF_CPP_MIN_LOG_LEVEL"] = "2"
            cmd = [
                sys.executable, "-m", "streamlit", "run", str(REPO_ROOT / "app.py"),
                "--server.address=127.0.0.1",
                f"--server.port={port}",
                "--server.headless=true",
            ]
            t_start = time.perf_counter()
            proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            try:
                ready = False
                for _ in range(120):
                    if proc.poll() is not None:
                        break
                    try:
                        with urllib.request.urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=1.0) as resp:
                            if resp.status == 200:
                                ready = True
                                break
                    except Exception:
                        time.sleep(0.25)
                startup_ms = (time.perf_counter() - t_start) * 1000.0
                mem_after_health = get_process_tree_memory_mb(proc.pid)
                # Fetch root HTML page
                root_status = None
                if ready:
                    try:
                        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5.0) as resp:
                            root_status = resp.status
                    except Exception:
                        root_status = "error"
                time.sleep(0.5)
                mem_after_root = get_process_tree_memory_mb(proc.pid)

                # Connect 3 simultaneous WebSocket sessions to measure multi-user server RSS
                ws_sessions = []
                mem_after_3ws = None
                if ready:
                    import asyncio
                    import websockets
                    from streamlit.proto import BackMsg_pb2, ForwardMsg_pb2

                    async def _connect_sessions(n_clients: int):
                        async def _one(idx: int):
                            uri = f"ws://127.0.0.1:{port}/_stcore/stream"
                            async with websockets.connect(uri, max_size=None) as ws:
                                msg = BackMsg_pb2.BackMsg()
                                msg.rerun_script.query_string = ""
                                await ws.send(msg.SerializeToString())
                                sid = None
                                t_ws = time.perf_counter()
                                while time.perf_counter() - t_ws < 15.0:
                                    raw = await asyncio.wait_for(ws.recv(), timeout=5.0)
                                    if isinstance(raw, bytes):
                                        fm = ForwardMsg_pb2.ForwardMsg()
                                        fm.ParseFromString(raw)
                                        k = fm.WhichOneof("type")
                                        if k == "new_session":
                                            sid = fm.new_session.initialize.session_id
                                        elif k == "script_finished":
                                            break
                                return {"client": idx, "session_id": sid}
                        return await asyncio.gather(*(_one(i) for i in range(n_clients)))

                    try:
                        ws_sessions = asyncio.run(_connect_sessions(3))
                        mem_after_3ws = get_process_tree_memory_mb(proc.pid)
                    except Exception as exc:
                        ws_sessions = [{"error": f"{type(exc).__name__}: {exc}"}]

                result.update({
                    "ready": ready,
                    "startup_ms": round(startup_ms, 2),
                    "root_http_status": root_status,
                    "mem_after_health": mem_after_health,
                    "mem_after_root": mem_after_root,
                    "ws_sessions": ws_sessions,
                    "mem_after_3ws": mem_after_3ws,
                })
            finally:
                terminate_process_tree(proc)

    elif stage == "webrtc_camera":
        import av
        import cv2
        import numpy as np
        import onnxruntime as ort
        from PIL import Image
        from services.tracking import TemporalFaceTracker
        from ui.live_camera_ui import draw_live_camera_detections

        _, paths = _load_registry_paths()
        detector = cv2.FaceDetectorYN_create(str(paths["yunet"]), "", (320, 320), 0.60, 0.30, 5000)
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = max(1, min(4, os.cpu_count() or 1))
        session = ort.InferenceSession(str(paths["agevision_onnx"]), sess_options=opts, providers=["CPUExecutionProvider"])
        input_name = session.get_inputs()[0].name

        # Build a 1280x720 RGB frame containing multi_face.jpg centered
        src = Image.open(REPO_ROOT / "test_fixtures" / "multi_face.jpg").convert("RGB")
        canvas = Image.new("RGB", (1280, 720), (110, 110, 110))
        canvas.paste(src.resize((960, 720)), (160, 0))
        rgb_arr = np.asarray(canvas, dtype=np.uint8)

        m_before_stream = get_process_memory_mb()
        threads_before = threading.active_count()
        det_lock = threading.Lock()
        tracker = TemporalFaceTracker(threshold=0.25, window=5, age_alpha=0.35, max_missing=2, max_stale_s=0.40)

        # Simulate recv() + background detect/attr cadence across 30 720p frames (~2s @ 15 FPS)
        recv_times = []
        with PeakMemorySampler(interval_s=0.01) as sampler:
            t_cpu0 = time.process_time()
            t_wall0 = time.perf_counter()
            for fidx in range(30):
                t_f = time.perf_counter()
                frame = av.VideoFrame.from_ndarray(rgb_arr, format="rgb24")
                arr = frame.to_ndarray(format="rgb24")
                _copy = arr.copy()
                # Every 2nd frame run downscaled YuNet detection (mirroring _detect_loop)
                if fidx % 2 == 0:
                    small = cv2.resize(_copy, (480, 270), interpolation=cv2.INTER_AREA)
                    boxes = _detect_yunet_boxes(detector, det_lock, Image.fromarray(small, mode="RGB"))
                    px_boxes = [(int(x * 1280 / 480), int(y * 720 / 270), int(w * 1280 / 480), int(h * 720 / 270)) for x, y, w, h in boxes]
                else:
                    px_boxes = tracker._tracks and [tuple(int(v) for v in t.box) for t in tracker._tracks] or []
                # Every 7th frame (~0.5s) run AgeVision ONNX on faces (mirroring _attr_loop)
                preds = []
                if fidx % 7 == 0 and px_boxes:
                    for b in px_boxes[:4]:
                        _run_agevision_onnx(session, input_name, canvas, b)
                        preds.append({"gender": "Female", "age": 26})
                annotated = draw_live_camera_detections(
                    Image.fromarray(arr, mode="RGB"),
                    px_boxes,
                    preds or [{"gender": "Female", "age": 26}] * len(px_boxes),
                    hud_text="Live · Cam 15.0 FPS · Proc 15.0 FPS",
                )
                out_frame = av.VideoFrame.from_ndarray(np.asarray(annotated, dtype=np.uint8), format="rgb24")
                _ = out_frame
                recv_times.append((time.perf_counter() - t_f) * 1000.0)
            wall_s = time.perf_counter() - t_wall0
            cpu_s = time.process_time() - t_cpu0

        m_after_stream = get_process_memory_mb()
        result.update({
            "frames": 30,
            "resolution": "1280x720",
            "threads_before": threads_before,
            "threads_after": threading.active_count(),
            "wall_ms": round(wall_s * 1000.0, 2),
            "cpu_ms": round(cpu_s * 1000.0, 2),
            "mean_frame_ms": round(sum(recv_times) / len(recv_times), 2),
            "max_frame_ms": round(max(recv_times), 2),
            "mem_before_stream": m_before_stream,
            "mem_after_stream": m_after_stream,
            "peak_stream": {"rss_mb": sampler.max_rss_mb, "private_mb": sampler.max_private_mb},
        })

    result["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    return result


def run_all_stages() -> dict[str, Any]:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    stages = [
        "baseline_python",
        "dashboard_imports",
        "live_streamlit_server",
        "yunet",
        "haar",
        "agevision_onnx",
        "gra_net_tf",
        "emotion_tf",
        "combined_onnx_plus_emotion",
        "combined_all_models",
        "repeated_predictions",
        "image_preprocessing_copies",
        "webrtc_camera",
    ]
    report: dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python_version": sys.version,
        "cpu_count": os.cpu_count(),
        "stages": {},
    }
    log_lines = [f"Memory Profiling Run: {report['timestamp_utc']} | CPU={report['cpu_count']}"]
    for stg in stages:
        print(f"[memory_profiler] Running stage: {stg}...", flush=True)
        proc = subprocess.run(
            [sys.executable, __file__, "--stage", stg],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=300,
        )
        if proc.returncode != 0:
            stage_res = {"stage": stg, "error": proc.stderr.strip()[-800:], "returncode": proc.returncode}
        else:
            # Parse last JSON line
            lines = [ln for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
            stage_res = json.loads(lines[-1]) if lines else {"stage": stg, "raw": proc.stdout[-500:]}
        report["stages"][stg] = stage_res
        summary = json.dumps(stage_res, ensure_ascii=False)
        log_lines.append(f"[{stg}] {summary}")
        print(f"[memory_profiler] Done {stg} in {stage_res.get('elapsed_ms', '?')} ms", flush=True)

    (LOGS_DIR / "memory_profile.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (LOGS_DIR / "memory_profile.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    return report


def main() -> None:
    if len(sys.argv) >= 3 and sys.argv[1] == "--stage":
        res = _run_stage(sys.argv[2])
        print(json.dumps(res, ensure_ascii=False))
        return
    run_all_stages()


if __name__ == "__main__":
    main()
