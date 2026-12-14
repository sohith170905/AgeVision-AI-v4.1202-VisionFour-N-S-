"""Targeted regression tests for AgeVision AI functional stabilization."""

from __future__ import annotations

import ast
import configparser
from pathlib import Path
import time

import pytest
from streamlit.testing.v1 import AppTest

from core.model_registry import load_registry
from services import model_diagnostics as md
from services.live_pipeline import LiveClientSession, process_live_frame_bytes

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_FILE = PROJECT_ROOT / "app.py"
FIXTURES_DIR = PROJECT_ROOT / "test_fixtures"


def _guest_app(page: str | None = None, *, subpage: str | None = None, timeout: int = 45) -> AppTest:
    at = AppTest.from_file(str(APP_FILE), default_timeout=timeout)
    at.run()
    assert not at.exception, f"Initial landing failed: {at.exception}"
    at.button(key="auth_continue_guest").click().run()
    assert not at.exception, f"Guest continuation failed: {at.exception}"
    if page is not None:
        at.session_state["navigation_page"] = page
        if subpage is not None:
            at.session_state["analyze_subpage"] = subpage
            if subpage == "single":
                at.session_state["analysis_mode"] = "Single Person"
            elif subpage == "group":
                at.session_state["analysis_mode"] = "Group Analysis"
        at.run()
        assert not at.exception, f"Navigation to {page} failed: {at.exception}"
    return at


def test_pytest_ini_isolates_scratch_experiments() -> None:
    ini_path = PROJECT_ROOT / "pytest.ini"
    assert ini_path.is_file(), "pytest.ini must exist to isolate scratch tests"
    parser = configparser.ConfigParser()
    parser.read(ini_path, encoding="utf-8")
    testpaths = parser.get("pytest", "testpaths", fallback="")
    norecurse = parser.get("pytest", "norecursedirs", fallback="")
    assert "tests" in testpaths
    assert "deployment_optimization/tests" in testpaths
    assert "scratch" in norecurse


def test_camera_input_has_no_unsupported_resolution_kwarg() -> None:
    for rel in ("app.py", "ui/face_select.py"):
        src = (PROJECT_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func = node.func
                attr = getattr(func, "attr", None)
                if attr == "camera_input":
                    kw_names = [kw.arg for kw in node.keywords]
                    assert "resolution" not in kw_names, f"{rel}:{node.lineno} passes unsupported resolution= kwarg"


def test_button_callbacks_never_call_st_rerun() -> None:
    src = APP_FILE.read_text(encoding="utf-8")
    tree = ast.parse(src, filename="app.py")
    callback_names = {
        "_start_guest_session",
        "_return_to_auth_entry",
        "_on_nav_parent_click",
        "_on_analyze_sub_click",
        "_on_settings_sub_click",
        "request_navigation",
    }
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in callback_names:
            found.add(node.name)
            for inner in ast.walk(node):
                if isinstance(inner, ast.Call) and isinstance(inner.func, ast.Attribute):
                    if inner.func.attr == "rerun" and getattr(inner.func.value, "id", None) == "st":
                        pytest.fail(f"Callback {node.name} calls st.rerun() at line {inner.lineno}")
    assert found == callback_names


def test_model_diagnostics_nonblocking_full_and_error_classification() -> None:
    registry = load_registry(PROJECT_ROOT)

    nonblocking = md.evaluate_models_nonblocking(PROJECT_ROOT, registry)
    assert nonblocking["environment"]["python_compatible"] is True
    assert not nonblocking["environment"]["missing_core"]
    assert set(nonblocking["models"].keys()) == {"agevision_onnx", "expression_v1", "yunet", "gra_net_compact"}
    assert nonblocking["overall_status"] in (md.STATUS_READY, md.STATUS_NOT_TESTED)

    report, errors = md.run_full_model_diagnostics(PROJECT_ROOT, registry, selected_backend="clientscan")
    assert errors == {}
    assert report["overall_status"] == md.STATUS_READY
    for mid, row in report["models"].items():
        assert row["status"] == md.STATUS_READY, f"{mid} failed diagnostics: {row}"
        assert row["latency_ms"] is not None and row["latency_ms"] >= 0.0

    # Exception classification verification
    assert md.classify_exception(ModuleNotFoundError("No module named 'onnxruntime'"))[0] == md.STATUS_MISSING_DEP
    assert md.classify_exception(FileNotFoundError("missing weights.onnx"))[0] == md.STATUS_MISSING_FILE
    assert md.classify_exception(RuntimeError("corrupt onnx graph"))[0] == md.STATUS_INIT_FAILED


def test_model_loaders_never_permanently_cache_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    src = APP_FILE.read_text(encoding="utf-8")
    for expected in (
        "def _load_model_cached():",
        "def load_model():",
        "_load_model_cached.clear()",
        "def _load_clientscan_model_cached():",
        "def load_clientscan_model():",
        "_load_clientscan_model_cached.clear()",
        "def _load_group_face_detector_cached():",
        "_load_group_face_detector_cached.clear()",
        "def _cached_emotion_predictor_inner(",
        "_cached_emotion_predictor_inner.clear()",
    ):
        assert expected in src, f"Missing uncached wrapper / failure cache-clear pattern: {expected}"


def test_apptest_settings_model_diagnostics_and_reinit() -> None:
    at = _guest_app("⚙️ Settings")
    assert any("Active model" in m.value for m in at.markdown)
    assert any("Runtime status" in m.value for m in at.markdown)

    at.button(key="btn_run_model_diagnostics").click().run()
    assert not at.exception
    assert any("Ready" in m.value for m in at.markdown)

    at.button(key="btn_reinit_models").click().run()
    assert not at.exception
    assert any("Runtime caches cleared" in i.value for i in at.info)


def test_apptest_single_person_real_face_and_no_face_recovery() -> None:
    single_bytes = (FIXTURES_DIR / "single_face.jpg").read_bytes()
    no_face_bytes = (FIXTURES_DIR / "no_face.png").read_bytes()

    at = _guest_app("🔍 Analyze", subpage="single")
    at.get("file_uploader")[0].upload("single_face.jpg", single_bytes, "image/jpeg").run()
    assert not at.exception

    at.button(key="btn_run_single_analysis").click().run()
    assert not at.exception
    assert any("Face analyzed successfully" in s.value for s in at.success)

    # Clear via Retry/Re-upload with no-face image and verify graceful recovery
    at = _guest_app("🔍 Analyze", subpage="single")
    at.get("file_uploader")[0].upload("no_face.png", no_face_bytes, "image/png").run()
    assert not at.exception
    at.button(key="btn_run_single_analysis").click().run()
    assert not at.exception
    assert any("Retry analysis" in (b.label or "") for b in at.button)


def test_apptest_group_analysis_no_duplicate_uncertainty_banners_and_history() -> None:
    multi_bytes = (FIXTURES_DIR / "multi_face.jpg").read_bytes()

    at = _guest_app("🔍 Analyze", subpage="group")
    at.get("file_uploader")[0].upload("multi_face.jpg", multi_bytes, "image/jpeg").run()
    at.button(key="btn_run_group_analysis").click().run()
    assert not at.exception

    deadline = time.monotonic() + 25.0
    while at.session_state["_group_running"] and time.monotonic() < deadline:
        time.sleep(0.25)
        at.run()
        assert not at.exception

    assert not at.session_state["_group_running"], "Group analysis job did not finish within 25s"
    assert any("analyzed successfully" in s.value for s in at.success)

    # Group UI fix invariant: never emit duplicate top-level per-face warning banners
    for warn in at.warning:
        assert "estimate is uncertain" not in warn.value

    # History page reflects the completed guest session analysis cleanly
    at.session_state["navigation_page"] = "🕘 History"
    at.run()
    assert not at.exception
    history_entries = at.session_state["guest_prediction_history"]
    assert len(history_entries) >= 1


def test_apptest_facial_emotion_upload_and_mode_switch() -> None:
    single_bytes = (FIXTURES_DIR / "single_face.jpg").read_bytes()

    at = _guest_app("🎭 Facial Emotion Detection")
    at.get("file_uploader")[0].upload("single_face.jpg", single_bytes, "image/jpeg").run()
    assert not at.exception
    assert any("Face 1" in m.value or "Emotion" in m.value for m in at.markdown)


def test_live_pipeline_single_face_and_no_face_in_memory() -> None:
    registry = load_registry(PROJECT_ROOT)
    single_bytes = (FIXTURES_DIR / "single_face.jpg").read_bytes()
    no_face_bytes = (FIXTURES_DIR / "no_face.png").read_bytes()

    session = LiveClientSession()
    res1 = process_live_frame_bytes(
        single_bytes,
        session=session,
        client_id="regression-client",
        seq=1,
        backend="clientscan",
        include_expression=False,
        include_timing_summary=True,
        root=PROJECT_ROOT,
        registry=registry,
    )
    assert res1["ok"] is True
    assert res1["face_count"] >= 1
    assert len(res1["faces"]) == res1["face_count"]
    face = res1["faces"][0]
    pred = face["prediction"]
    assert pred["gender"] in ("Male", "Female")
    assert 0 <= pred["age"] <= 116
    assert len(face["norm_box"]) == 4

    res_empty = process_live_frame_bytes(
        no_face_bytes,
        session=LiveClientSession(),
        client_id="regression-empty-client",
        seq=1,
        backend="clientscan",
        include_expression=False,
        root=PROJECT_ROOT,
        registry=registry,
    )
    assert res_empty["ok"] is True
    assert res_empty["face_count"] == 0
    assert res_empty["faces"] == []


def test_live_nms_and_tracker_suppress_overlapping_duplicate_face() -> None:
    import numpy as np
    from services.face_pipeline import _filter_yunet_detections
    from services.tracking import TemporalFaceTracker

    dup_rows = np.asarray(
        [
            [200, 100, 220, 260, 270, 190, 350, 190, 310, 240, 280, 290, 340, 290, 0.92],
            [235, 165, 180, 210, 280, 220, 350, 220, 315, 265, 290, 310, 345, 310, 0.68],
        ],
        dtype=np.float32,
    )
    kept, total, _ = _filter_yunet_detections(dup_rows, 854, 480, 854, 480)
    assert total == 1 and len(kept) == 1

    tracker = TemporalFaceTracker(threshold=0.25, max_missing=1)
    assert len(tracker.update_boxes([(0.23, 0.21, 0.26, 0.54)], now=1.0)) == 1
    tracker._tracks.append(tracker._new_track((0.27, 0.34, 0.21, 0.43), ts=1.1))
    assert len(tracker.update_boxes([(0.23, 0.21, 0.26, 0.54)], now=1.2)) == 1


def test_onnx_runtime_options_avoid_spinlock_oversubscription() -> None:
    import onnxruntime as ort
    from services.analysis import configure_onnx_session_options, get_onnx_intra_op_threads

    threads = get_onnx_intra_op_threads()
    assert 1 <= threads <= 8
    opts = configure_onnx_session_options(ort)
    assert opts.intra_op_num_threads == threads
    assert opts.inter_op_num_threads == 1
    assert opts.get_session_config_entry("session.intra_op.allow_spinning") == "0"


def test_stabilization_ui_shell_and_deprecation_contracts() -> None:
    src = APP_FILE.read_text(encoding="utf-8")
    assert "_page_host.empty()" not in src
    assert 'key=f"nav_group_{item[\'id\']}"' in src
    assert "def _on_select_theme(target_theme: str)" in src
    assert ".hero-people {{" in src
    assert "use_container_width=" not in src


def test_live_mode_css_isolation_and_single_group_inline_images() -> None:
    live_ui = Path("ui/live_camera_ui.py").read_text(encoding="utf-8")
    assert "label:first-of-type input:checked" not in live_ui
    assert "label:last-of-type input:checked" not in live_ui
    assert "div[role=\"radiogroup\"] > :first-child input:checked" in live_ui
    assert "div[role=\"radiogroup\"] > :nth-child(2) input:checked" in live_ui

    app_src = Path("app.py").read_text(encoding="utf-8")
    assert "container-type: inline-size" in app_src
    assert "@container (max-width: 470px)" in app_src
    assert 'with st.container(key="single-image-stage"):\n                                _single_preview_uri' in app_src
    assert 'with st.container(key="single-crop-stage"):\n                                    _single_crop_uri' in app_src


def test_live_discards_expression_work_after_toggle_cycle(monkeypatch) -> None:
    import time
    from services.live_pipeline import LiveClientSession

    session = LiveClientSession()
    recorded = []
    monkeypatch.setattr(session.tracker, "record_emotion", lambda *args, **kwargs: recorded.append(args))
    frame_time = time.monotonic()
    session.set_expression_enabled(True, frame_time)
    session.set_expression_enabled(False, frame_time + 0.01)
    session.set_expression_enabled(True, frame_time + 0.02)
    prediction = {"emotion": "Happy"}
    session.commit_predictions(attr_updates=[], emotion_updates=[(1, prediction)], frame_now_mono=frame_time)
    assert not recorded
    assert session.inference_metrics()["expression_updates"] == 0

    session.commit_predictions(attr_updates=[], emotion_updates=[(1, prediction)], frame_now_mono=frame_time + 0.03)
    assert recorded == [(1, prediction)]
    assert session.inference_metrics()["expression_updates"] == 1


def test_native_live_expression_switches_independently_and_expires() -> None:
    import time

    session = LiveClientSession()
    now = time.monotonic()
    boxes = [(0.1, 0.1, 0.2, 0.3), (0.6, 0.1, 0.2, 0.3)]
    session.set_expression_enabled(True, now, epoch=1)
    session.step_boxes(boxes, include_expression=False, now_mono=now)
    targets = session.expression_targets(now, session.generation)

    def publish(seq, first, second, captured_at=now):
        session.record_live_expressions(
            targets, [first, second], captured_at=captured_at,
            generation=session.generation, seq=seq, elapsed_ms=12.5,
        )

    neutral = {"emotion": "Neutral", "confidence": 0.85}
    happy = {"emotion": "Happy", "confidence": 0.92}
    tentative = {"emotion": "Sad", "confidence": 0.6, "probabilities": {"sad": 0.6, "happy": 0.25}}
    dim = {**happy, "low_quality": True}
    publish(1, neutral, happy)
    items = session.native_snapshot(now)
    assert all(item["prediction"] is None for item in items)
    assert [item["expression"]["label"] for item in items] == ["Neutral", "Happy"]
    publish(2, happy, tentative)
    items = session.native_snapshot(now)
    assert [item["expression"]["label"] for item in items] == ["Happy", "Happy"]
    assert items[1]["expression"]["confidence"] == 0.25
    publish(3, dim, tentative)
    assert [item["expression"]["label"] for item in session.native_snapshot(now)] == ["Uncertain", "Sad"]
    publish(2, happy, happy)
    assert session.expression_metrics()["expression_seq"] == 3
    assert all("expression" not in item for item in session.native_snapshot(now + 1))
    session.step_boxes([boxes[1]], include_expression=False, now_mono=now + 0.01)
    publish(4, happy, neutral)
    assert [item.get("expression", {}).get("label") for item in session.native_snapshot(now + 0.01)] == [None, "Neutral"]
    session.set_expression_enabled(True, now + 0.03, epoch=3)
    publish(5, happy, happy)
    assert all("expression" not in item for item in session.native_snapshot(now + 0.03))


def test_native_live_expression_queue_replaces_old_frame_per_client(monkeypatch) -> None:
    import time
    import numpy as np
    from services.live_pipeline import LiveCoordinatorService

    service = LiveCoordinatorService()
    session = service.get_or_create_session("fixture")
    now = time.monotonic()
    session.set_expression_enabled(True, now, epoch=1)
    session.step_boxes([(0.1, 0.1, 0.5, 0.5)], include_expression=False, now_mono=now)
    targets = session.expression_targets(now, session.generation)
    submitted = []
    monkeypatch.setattr(service._expression_executor, "submit", lambda callback: submitted.append(callback))
    for seq in range(3):
        service._schedule_expression("fixture", session, np.zeros((80, 80, 3), np.uint8), targets,
                                     now, session.generation, seq, Path.cwd(), {})
    assert len(submitted) == 1
    assert list(service._expression_pending) == ["fixture"]
    assert service._expression_pending["fixture"].seq == 2
    assert session.expression_metrics()["expression_frames_dropped"] == 2
    service.stop_client("fixture")
    submitted[0]()
    assert not service._expression_pending and not service._expression_running


def test_rendering_stability_followup_contracts() -> None:
    app_src = APP_FILE.read_text(encoding="utf-8")
    settings_src = Path("ui/settings_ui.py").read_text(encoding="utf-8")
    about_src = Path("ui/about_ui.py").read_text(encoding="utf-8")
    live_src = Path("ui/live_camera_ui.py").read_text(encoding="utf-8")

    # Settings & About SVG/image bounds remain constrained without relying solely on delayed scoped CSS
    assert 'class="settings-hero-svg"' in settings_src and 'width="162" height="101"' in settings_src
    assert 'class="settings-runtime-face-img" width="70" height="70"' in settings_src
    assert ".settings-hero-svg {{" in app_src
    assert ".settings-runtime-face-img {{" in app_src
    assert "_load_about_svg_assets_cached" in about_src

    # Sidebar highlight & submenu locked atomically to mounted page root; no premature av-nav-pending highlight
    assert 'navBtn.classList.add("av-nav-pending")' not in live_src
    assert "div.st-key-subnav_about" in app_src and "overflow-y: auto" in app_src
    assert "flex: 1 1 0%" in app_src
    assert '{_active_nav_guard} [class*="st-key-page_root_"]:not(.st-key-page_root_{_early_route_dom_key})' in app_src
    assert "_build_cached_about_page_html(" in app_src
    assert "render_html_block(about_breadcrumb_html + about_html)" in app_src

    # Home "How it Works" step-card grid breakpoint aligns with .step-arrow hiding (1200px)
    assert "@media (max-width: 1200px)" in app_src
    assert '.stApp:has(.st-key-page_root_home) .how-it-works-container {{ grid-template-columns:repeat(2,minmax(0,1fr))' in app_src

    # Live Camera Snapshot prompt contrast & Stream aria-label/video readiness sync
    assert "stCameraInputWebcamStyledBox" in live_src and "stCameraInputWebcamComponent" in live_src
    assert "-webkit-text-fill-color: #F5F0FF" in live_src and "-webkit-text-fill-color: #F5F0FF" in app_src
    assert 'btn.setAttribute("aria-label", "Stop")' in live_src
    assert 'btn.setAttribute("aria-label", "Start")' in live_src
    assert "video.readyState >= 2 && video.videoWidth > 0" in live_src

    # Loading/layout/unstyled-flash stability contracts
    assert "av-route-loading" not in app_src
    assert "av-dashboard-loading" not in app_src
    assert "_render_dashboard_init_skeleton_html" in app_src
    assert "_load_static_svg_data_uris" in app_src
    assert "_load_analyze_light_css" in app_src
    assert "_start_deferred_model_warmup" in app_src
    assert "emo_progress_slot" not in app_src and 'container(key="emo_progress")' not in app_src
    assert 'tag: st.container(key=f"emo_results_{tag}") for tag in ("upload", "camera")' in app_src
    assert 'emo_results_slot = st.container(key="emo_result_body")' in app_src
    assert 'decoding="sync"' in app_src
    assert "prefers-reduced-motion: reduce" in app_src and "prefers-reduced-motion: reduce" in live_src
    assert ':not(:has(.av-page-ready[data-route="{_early_route_dom_key}"])) {{\n        visibility: hidden' not in app_src
    assert "+ render_analysing_results_card_html(" not in app_src
    assert ".st-key-camera_mode_segmented) > [data-testid=\"stColumn\"]" in live_src
    assert ".av-live-mode-wait-card" in live_src and "live_camera_res_wait" in app_src
