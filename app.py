# ============================================================
# CLASSIFICATION OF AGE AND GENDER FROM FACIAL IMAGES
# GRA_Net - Streamlit Application
# ============================================================

import base64
from collections import deque
import concurrent.futures
import html as _html
import json
import hashlib
import io
import logging
from logging.handlers import RotatingFileHandler
import os
import secrets
import threading
import time
import uuid
from pathlib import Path
from datetime import datetime, timezone

import sys
import streamlit as st
from streamlit import runtime as _st_runtime

# Prevent Streamlit's per-rerun cleanup from resetting cached Keras sessions
# while background Live Camera workers are actively predicting across 0.5s fragments.
try:
    import streamlit.runtime.scriptrunner.script_runner as _st_script_runner

    def _agevision_clean_problem_modules() -> None:
        if "matplotlib.pyplot" in sys.modules:
            try:
                sys.modules["matplotlib.pyplot"].close("all")
            except Exception:
                pass

    _st_script_runner._clean_problem_modules = _agevision_clean_problem_modules
except Exception:
    pass
from core.config import (
    APP_BRAND_NAME,
    BATCH_SIZE,
    CARDS_PER_PAGE,
    JOB_TIME_BUDGET_S,
    MAX_DETECT_SIDE,
    THUMB_SIZE,
    load_config,
)
from core.model_registry import load_registry, age_gender_model_id, resolve_model_path, short_hash
from ui.face_select import (
    render_svg_icon,
    LOW_CONFIDENCE_THRESHOLD,
    sort_faces_left_to_right,
    annotate_faces_image,
    generate_face_crop,
    image_to_base64_data_uri,
    clean_html_string,
    render_html_block,
    render_camera_snapshot_card,
    render_emotion_preview_card,
    render_emotion_empty_preview_card,
    render_emotion_results_view,
    render_emotion_result_card_html,
    render_horizontal_emotion_bars_html,
    render_live_status_pill,
    render_live_metrics_bar,
    render_live_preview_tile,
    render_live_stream_header,
    render_live_controls_header,
    render_camera_unavailable_warning,
    render_device_selector_widget,
    render_step_card,
    render_notice_strip,
    render_feature_chips,
    load_evaluation_metrics_data,
    render_evaluation_table,
)
from ui.about_ui import build_about_page_html
from ui.live_camera_ui import (
    draw_live_camera_detections,
    render_live_camera_header_html,
    render_face_result_card_html,
    render_empty_results_card_html,
    render_analysing_results_card_html,
    render_result_skeleton_html,
    render_error_results_card_html,
    render_snapshot_warning_banner_html,
    render_camera_unavailable_card_html,
    render_camera_error_banner_html,
    render_camera_coordinator_js,
    render_camera_cleanup_js,
    render_url_hash_sync_js,
    render_live_stream_stage_html,
    render_native_live_results_shell_html,
    render_native_live_controller_js,
    LIVE_CAMERA_CSS,
    image_to_data_uri as live_cam_image_to_data_uri,
)
from ui.history_ui import (
    HISTORY_CSS,
    compute_history_stats,
    render_history_header_html,
    render_history_stat_cards_html,
    render_history_date_label_html,
    render_history_page_label_html,
    render_history_records_table_html,
    render_history_empty_card_html,
    render_history_card_heading_html,
    render_history_loading_skeleton_html,
    render_history_error_card_html,
)

try:
    from services.live_pipeline import mount_live_routes_on_streamlit as _mount_live_early

    _mount_live_early()
except Exception:
    pass


# ============================================================
# PAGE CONFIG
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent
APP_CONFIG = load_config(PROJECT_ROOT)
MODEL_REGISTRY = load_registry(PROJECT_ROOT)
LOG_DIR = PROJECT_ROOT / "logs"
LOG_DIR.mkdir(exist_ok=True)
class _SanitizingFormatter(logging.Formatter):
    """Strip host user paths and bearer/session tokens from log lines and tracebacks."""

    def format(self, record: logging.LogRecord) -> str:
        formatted = super().format(record)
        try:
            from services.model_diagnostics import redact_sensitive_text

            return redact_sensitive_text(formatted, root=PROJECT_ROOT)
        except Exception:
            return formatted


LOGGER = logging.getLogger("age_gender_ai")
if not LOGGER.handlers:
    handler = RotatingFileHandler(LOG_DIR / "application.log", maxBytes=2_000_000, backupCount=3, encoding="utf-8")
    handler.setFormatter(_SanitizingFormatter("%(asctime)s %(levelname)s %(message)s"))
    LOGGER.addHandler(handler)
    LOGGER.setLevel(logging.INFO)

st.set_page_config(
    page_title=APP_CONFIG.app_name,
    page_icon=str(PROJECT_ROOT / "assets" / "agevision_favicon.svg"),
    layout="wide",
    initial_sidebar_state="auto"
)

# Low confidence threshold for multi-face emotion inspection
LOW_CONFIDENCE_THRESHOLD = 50.0

st.session_state.setdefault("theme_preference", "Dark")
st.session_state.setdefault("keep_history", True)
st.session_state.setdefault("expr_default", False)
theme_preference = st.session_state["theme_preference"]
AUTH_USER_ID = st.session_state.get("authenticated_user_id")
IS_LOGGED_IN = bool(AUTH_USER_ID)
IS_GUEST = bool(st.session_state.get("guest_mode")) and not IS_LOGGED_IN
CURRENT_USER_ID = AUTH_USER_ID if IS_LOGGED_IN else None
AUTH_ENTRY_PENDING = not (IS_LOGGED_IN or IS_GUEST)
AUTH_WELCOME_PENDING = AUTH_ENTRY_PENDING

# Keep entry UI in one stable Streamlit slot so the dashboard cannot inherit
# obsolete form blocks when a user enters the workspace.
auth_entry_surface = st.container(key="auth_entry_surface") if AUTH_ENTRY_PENDING else st.empty()

# Fresh auth entry hygiene: passwords and residual admin defaults must NEVER be retained
if AUTH_ENTRY_PENDING:
    if st.session_state.get("auth_signin_email_value", "").strip().lower() == "admin":
        st.session_state.pop("auth_signin_email_value", None)
    if st.session_state.get("auth_signin_email_input", "").strip().lower() == "admin":
        st.session_state.pop("auth_signin_email_input", None)

if AUTH_WELCOME_PENDING:
    st.markdown(
        """
        <style>
        [data-testid="stSidebar"],
        section[data-testid="stSidebar"],
        [data-testid="stSidebarCollapsedControl"],
        [data-testid="collapsedControl"],
        [data-testid="stHeader"],
        [data-testid="stToolbar"],
        [data-testid="stDecoration"],
        header {
            display: none !important;
            width: 0 !important;
            height: 0 !important;
            visibility: hidden !important;
            pointer-events: none !important;
        }
        [data-testid="stAppViewContainer"] > .main,
        .main {
            margin-left: 0 !important;
            padding: 0 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

@st.cache_data(show_spinner=False)
def _load_static_svg_data_uris(project_root_str: str) -> dict[str, str]:
    root = Path(project_root_str) / "assets"
    files = {
        "home_waves": "agevision_home_waves.svg",
        "home_waves_light": "agevision_home_waves_light.svg",
        "home_hero_wave_light": "agevision_home_hero_wave_light.svg",
        "sidebar_waves_light": "agevision_sidebar_waves_light.svg",
        "about_waves_light": "agevision_about_waves_light.svg",
        "about_waves_dark": "agevision_about_waves_dark.svg",
        "about_sidebar_waves": "agevision_about_sidebar_waves.svg",
    }
    return {
        key: "data:image/svg+xml;base64," + base64.b64encode((root / fname).read_bytes()).decode("ascii")
        for key, fname in files.items()
    }


@st.cache_data(show_spinner=False)
def _load_analyze_light_css(project_root_str: str) -> str:
    css_text = (Path(project_root_str) / "ui" / "analyze_light.css").read_text(encoding="utf-8")
    return f"<style>\n{css_text}\n</style>"


def _ensure_pandas():
    global pd
    if "pd" not in globals() or globals().get("pd") is None:
        import pandas as _pd_mod
        pd = _pd_mod
    return pd


def _ensure_altair():
    global alt
    if "alt" not in globals() or globals().get("alt") is None:
        import altair as _alt_mod
        alt = _alt_mod
    return alt


def _ensure_sqlalchemy():
    global create_engine, text
    if (
        "create_engine" not in globals()
        or globals().get("create_engine") is None
        or "text" not in globals()
        or globals().get("text") is None
    ):
        from sqlalchemy import create_engine as _ce, text as _tx
        create_engine = _ce
        text = _tx
    return create_engine, text


def _render_dashboard_init_skeleton_html(is_light: bool | None = None) -> str:
    if is_light is None:
        is_light = st.session_state.get("theme_preference", "Dark") == "Light"
    bg_card = "#FFFFFF" if is_light else "#1B1628"
    bg_border = "#DFD2F7" if is_light else "#443258"
    skel_bg = (
        "linear-gradient(90deg, #EDE5FC 25%, #F6F1FE 50%, #EDE5FC 75%)"
        if is_light
        else "linear-gradient(90deg, #211B30 25%, #2E2447 50%, #211B30 75%)"
    )
    skel_style = f"background:{skel_bg};background-size:200% 100%;"
    card_style = (
        f"background:{bg_card};border:1px solid {bg_border};border-radius:14px;padding:18px;"
        "min-height:208px;display:flex;flex-direction:column;justify-content:space-between;box-sizing:border-box;"
    )
    card = (
        f'<div class="av-skel-card" style="{card_style}">'
        f'<div><div class="av-skel" style="{skel_style}width:42px;height:42px;border-radius:10px;margin-bottom:14px;"></div>'
        f'<div class="av-skel" style="{skel_style}width:72%;height:18px;margin-bottom:10px;border-radius:6px;"></div>'
        f'<div class="av-skel" style="{skel_style}width:92%;height:12px;margin-bottom:6px;border-radius:6px;"></div>'
        f'<div class="av-skel" style="{skel_style}width:68%;height:12px;border-radius:6px;"></div></div>'
        f'<div class="av-skel" style="{skel_style}width:100%;height:38px;border-radius:9px;margin-top:16px;"></div>'
        '</div>'
    )
    cards = "".join(card for _ in range(4))
    return clean_html_string(f"""
    <div class="av-dashboard-init-skel" role="status" aria-busy="true" aria-label="Loading dashboard" style="width:100%;margin:0 auto;box-sizing:border-box;">
        <div class="av-skel-card" style="background:{bg_card};border:1px solid {bg_border};border-radius:14px;padding:24px;min-height:176px;margin-bottom:22px;display:flex;flex-direction:column;justify-content:center;gap:12px;box-sizing:border-box;">
            <div class="av-skel" style="{skel_style}width:260px;height:34px;border-radius:8px;"></div>
            <div class="av-skel" style="{skel_style}width:360px;max-width:80%;height:16px;border-radius:6px;"></div>
            <div class="av-skel" style="{skel_style}width:480px;max-width:92%;height:13px;border-radius:6px;"></div>
        </div>
        <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,220px),1fr));gap:16px;margin-bottom:22px;">
            {cards}
        </div>
        <div class="av-skel-card" style="background:{bg_card};border:1px solid {bg_border};border-radius:14px;padding:18px 22px;min-height:72px;display:flex;align-items:center;justify-content:space-between;gap:16px;box-sizing:border-box;">
            <div class="av-skel" style="{skel_style}width:28%;height:18px;border-radius:6px;"></div>
            <div class="av-skel" style="{skel_style}width:24%;height:18px;border-radius:6px;"></div>
            <div class="av-skel" style="{skel_style}width:24%;height:18px;border-radius:6px;"></div>
        </div>
    </div>
    """)


dashboard_loading_slot = None
if not AUTH_WELCOME_PENDING:
    _boot_is_light = theme_preference == "Light"
    _boot_main_bg = "#F7F4FD" if _boot_is_light else "#171321"
    _boot_sb_bg = "#FDFBFF" if _boot_is_light else "#13111D"
    _boot_sb_border = "#EAE4F6" if _boot_is_light else "#3D354D"
    _boot_sb_txt = "#1E1B3A" if _boot_is_light else "#C4BBD1"
    _boot_booting_guard = (
        f"""
        .stApp[data-theme] [data-testid="stSidebar"] {{
            background: {_boot_sb_bg} !important;
            border-right: 1px solid {_boot_sb_border} !important;
        }}
        .stApp:has(.av-dashboard-init-skel) [data-testid="stSidebar"],
        .stApp:has(.av-dashboard-init-skel) section[data-testid="stSidebar"] {{
            background: {_boot_sb_bg} !important;
            border-right: 1px solid {_boot_sb_border} !important;
        }}
        .stApp:has(.av-dashboard-init-skel) [data-testid="stMain"],
        .stApp:has(.av-dashboard-init-skel) [data-testid="stAppViewContainer"] {{
            background: {_boot_main_bg} !important;
        }}
        .stApp:has(.av-dashboard-init-skel) .st-key-sb_nav button {{
            color: {_boot_sb_txt} !important;
            background: transparent !important;
            border: 1px solid transparent !important;
            box-shadow: none !important;
        }}
        .stApp:has(.av-dashboard-init-skel) .sidebar-brand-title {{
            color: {"#181332" if _boot_is_light else "#F5F2FA"} !important;
        }}
        .stApp:has(.av-dashboard-init-skel) .sidebar-brand-subtitle,
        .stApp:has(.av-dashboard-init-skel) .sidebar-brand-tagline,
        .stApp:has(.av-dashboard-init-skel) .sidebar-guest-text {{
            color: {"#706B88" if _boot_is_light else "#A59BB8"} !important;
        }}
        .stMainBlockContainer:has(.av-dashboard-init-skel) .st-key-page_content_slot {{
            display: none !important;
        }}
        @media (min-width: 769px) {{
            .stApp {{
                --sidebar-width: clamp(242px, 15.5vw, 268px);
            }}
            .stApp:has(.av-dashboard-init-skel) [data-testid="stSidebar"][aria-expanded="true"],
            .stApp:has(.av-dashboard-init-skel) [data-testid="stSidebar"][data-collapsed="false"] {{
                width: var(--sidebar-width) !important;
                min-width: var(--sidebar-width) !important;
                max-width: var(--sidebar-width) !important;
            }}
            .stApp:has(.av-dashboard-init-skel):not(:has([data-testid="stSidebar"])) [data-testid="stMain"] {{
                margin-inline-start: var(--sidebar-width);
                width: calc(100% - var(--sidebar-width)) !important;
                min-width: 0 !important;
                max-width: calc(100% - var(--sidebar-width)) !important;
            }}
            .stApp [data-testid="stMainBlockContainer"]:has(.av-dashboard-init-skel) {{
                max-width: {1480 if _boot_is_light else 1450}px !important;
                padding-inline: {"clamp(26px, 2.3vw, 40px)" if _boot_is_light else "clamp(22px, 1.8vw, 34px)"} !important;
            }}
        }}
        """
        if not st.session_state.get("_dashboard_rendered")
        else ""
    )
    st.markdown(
        f"""
        <style>
        .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
            background-color: {_boot_main_bg};
        }}
        [data-testid="stSidebar"], section[data-testid="stSidebar"] {{
            background-color: {_boot_sb_bg};
        }}
        .stApp:has(.av-dashboard-init-skel) [class*="st-key-subnav_"] {{
            display: none !important;
        }}
        [class*="st-key-subnav_"] {{
            display: none;
        }}
        section[data-testid="stSidebar"] .st-key-sb_nav button {{
            background: transparent;
            border: 1px solid transparent;
            box-shadow: none;
        }}
        {_boot_booting_guard}
        </style>
        """,
        unsafe_allow_html=True,
    )
    dashboard_loading_slot = st.empty()
    if not st.session_state.get("_dashboard_rendered"):
        dashboard_loading_slot.markdown(
            _render_dashboard_init_skeleton_html(is_light=_boot_is_light),
            unsafe_allow_html=True,
        )
    _svg_uris = _load_static_svg_data_uris(str(PROJECT_ROOT))
    home_waves_data_uri = _svg_uris["home_waves"]
    home_waves_light_data_uri = _svg_uris["home_waves_light"]
    home_hero_wave_light_data_uri = _svg_uris["home_hero_wave_light"]
    sidebar_waves_light_data_uri = _svg_uris["sidebar_waves_light"]
    about_waves_light_data_uri = _svg_uris["about_waves_light"]
    about_waves_dark_data_uri = _svg_uris["about_waves_dark"]
    about_sidebar_waves_data_uri = _svg_uris["about_sidebar_waves"]
    theme_vars = """
        :root:not([data-theme="light"]) {
            color-scheme: dark;
            --app-bg: #0B0B14;
            --sidebar-bg: #13111D;
            --sidebar-surface: #13111D;
            --sidebar-border: #3D354D;
            --sidebar-shadow: none;
            --sidebar-footer-bg: #13111D;
            --sidebar-footer-border: #3D354D;
            --card-bg: #14141F;
            --card-hover-bg: #1A1A2C;
            --btn-hover-bg: #1A1A2C;
            --primary-text: #ECECF6;
            --secondary-text: #B4B4D0;
            --muted-text: #A0A0C2;
            --text-primary: #ECECF6;
            --text-secondary: #B4B4D0;
            --text-muted: #A0A0C2;
            --accent-text: #B4A9FF;
            --border-color: #1E1E32;
            --border-subtle: #26263D;
            --accent-color: #6A59E6;
            --accent-purple: #8B7CF6;
            --accent-glow: rgba(106, 89, 230, 0.25);
            --badge-bg: #25214F;
            --badge-border: #34345A;
            --active-green: #10B981;
            --input-bg: #1A1A2C;
            --shadow-card-hover: 0 8px 24px rgba(0, 0, 0, 0.45);
            --popover-shadow: 0 12px 32px rgba(0, 0, 0, 0.60);
            --nav-hover: rgba(168, 121, 245, 0.09);
            --nav-active-bg: rgba(109, 63, 234, 0.16);
            --nav-active-text: #F5F2FA;
            --nav-active-border: rgba(168, 121, 245, 0.72);
            --nav-active-shadow: none;
            --nav-text: #C4BBD1;
            --nav-hover-bg: rgba(168, 121, 245, 0.09);
            --nav-hover-text: #F5F2FA;
            --nav-icon: #A59BB8;
            --subnav-text: #B8ADD0;
            --subnav-active-bg: #292044;
            --subnav-active-text: #F5F0FF;
            --sidebar-line: rgba(198, 176, 236, 0.14);
            --footer-btn-bg: rgba(48, 38, 64, 0.74);
            --footer-btn-border: rgba(147, 96, 235, 0.42);
            --footer-btn-text: #F5F2FA;
            --footer-btn-hover-bg: rgba(67, 48, 94, 0.90);
            --footer-btn-hover-border: #A78BFA;
            --footer-btn-hover-text: #FFFFFF;
            --footer-icon-color: #A59BB8;
            --back-btn-bg: rgba(255, 255, 255, 0.05);
            --back-btn-border: #1E1E32;
            --back-btn-hover-bg: #232936;
            --back-btn-hover-text: #FFFFFF;
            --dropzone-bg: rgba(11, 13, 23, 0.55);
            --table-header-bg: #1A1A2C;
            --table-row-bg: #14141F;
            --model-panel-bg: #0B0B14;
            --hist-card-border: #26263D;
            --hist-card-shadow: none;
            --hist-icon-badge-bg: rgba(139, 92, 246, 0.18);
            --hist-pill-bg: rgba(139, 92, 246, 0.18);
            --hist-pill-border: rgba(167, 139, 250, 0.36);
            --hist-pill-text: #DDD6FE;
            --hist-privacy-bg: rgba(139, 92, 246, 0.16);
            --hist-privacy-border: rgba(167, 139, 250, 0.34);
            --hist-privacy-divider: rgba(167, 139, 250, 0.30);
            --hist-thead-bg: #1E1938;
            --hist-thead-text: #E9E5FF;
            --hist-row-divider: #26263D;
            --hist-row-hover: rgba(139, 92, 246, 0.08);
            --hist-muted-pill-bg: rgba(148, 163, 184, 0.14);
            --hist-muted-pill-border: rgba(148, 163, 184, 0.25);
            --hist-muted-pill-text: #CBD5E1;
            --hist-page-btn-bg: #1A1A2C;
            --hist-page-btn-border: #34345A;
            --hist-page-btn-text: #ECECF6;
            --hist-page-btn-disabled-bg: #12121D;
            --hist-page-btn-disabled-text: #8E8CA8;
            --hist-page-chip-bg: rgba(139, 92, 246, 0.18);
            --hist-page-chip-border: #8B7CF6;
            --hist-page-chip-text: #DDD6FE;
            --hist-male-color: #60A5FA;
            --hist-female-color: #F472B6;
            --hist-danger-bg: rgba(239, 68, 68, 0.08);
            --hist-danger-border: rgba(239, 68, 68, 0.58);
            --hist-danger-text: #FCA5A5;
            --hist-danger-hover-bg: rgba(239, 68, 68, 0.18);
            --hist-danger-disabled-bg: rgba(239, 68, 68, 0.06);
            --hist-danger-disabled-border: rgba(239, 68, 68, 0.34);
            --hist-danger-disabled-text: #D18E95;
            --hist-primary-btn-solid: #6D28D9;
            --hist-primary-btn-bg: linear-gradient(135deg, #7C3AED 0%, #6D28D9 100%);
            --hist-primary-btn-hover: linear-gradient(135deg, #8B5CF6 0%, #7C3AED 100%);
            --hist-primary-btn-shadow: 0 2px 10px rgba(109, 40, 217, 0.35);
            --hist-divider: #2E2B4A;
            --hist-error-bg: rgba(239, 68, 68, 0.12);
            --hist-error-border: rgba(239, 68, 68, 0.38);
            --hist-focus-ring: rgba(167, 139, 250, 0.32);
        }
        :root[data-theme="light"] {
            color-scheme: light;
            --app-bg: #F5F7FC;
            --sidebar-bg: #FDFBFF;
            --sidebar-surface: linear-gradient(180deg, #FFFFFF 0%, #FDFBFF 68%, #FAF7FF 100%);
            --sidebar-border: #EAE4F6;
            --sidebar-shadow: 4px 0 24px rgba(109, 40, 217, 0.045);
            --sidebar-footer-bg: transparent;
            --sidebar-footer-border: transparent;
            --card-bg: #FFFFFF;
            --card-hover-bg: #F8FAFC;
            --btn-hover-bg: #F5F3FF;
            --primary-text: #1A1633;
            --secondary-text: #4B4A63;
            --muted-text: #666580;
            --text-primary: #1A1633;
            --text-secondary: #4B4A63;
            --text-muted: #666580;
            --accent-text: #6D28D9;
            --border-color: #CBD5E1;
            --border-subtle: rgba(15, 23, 42, 0.08);
            --sidebar-line: #EFEAF9;
            --accent-color: #7C3AED;
            --accent-purple: #6D28D9;
            --accent-glow: rgba(124, 58, 237, 0.14);
            --badge-bg: #EDE9FE;
            --badge-border: #C4B5FD;
            --active-green: #10B981;
            --input-bg: #FFFFFF;
            --shadow-card-hover: 0 8px 24px rgba(15, 23, 42, 0.08);
            --popover-shadow: 0 12px 32px rgba(15, 23, 42, 0.12);
            --nav-hover: rgba(124, 58, 237, 0.06);
            --nav-active-bg: linear-gradient(90deg, #ECE3FF 0%, #F5F0FF 100%);
            --nav-active-text: #4C1D95;
            --nav-active-border: #9664FF;
            --nav-active-shadow: 0 0 0 2.5px rgba(146, 87, 255, 0.14), 0 2px 8px rgba(109, 40, 217, 0.08);
            --nav-text: #1E1B3A;
            --nav-hover-bg: rgba(124, 58, 237, 0.06);
            --nav-hover-text: #4C1D95;
            --nav-icon: #4A4668;
            --subnav-text: #4B4A63;
            --subnav-active-bg: #EEE5FC;
            --subnav-active-text: #6D28D9;
            --footer-btn-bg: rgba(255, 255, 255, 0.92);
            --footer-btn-border: #E2DAF4;
            --footer-btn-text: #181332;
            --footer-btn-hover-bg: #F5F0FF;
            --footer-btn-hover-border: #9664FF;
            --footer-btn-hover-text: #4C1D95;
            --footer-icon-color: #5C5775;
            --back-btn-bg: #FFFFFF;
            --back-btn-border: #CBD5E1;
            --back-btn-hover-bg: #F5F3FF;
            --back-btn-hover-text: #5B21B6;
            --dropzone-bg: #FFFFFF;
            --table-header-bg: #F1F5F9;
            --table-row-bg: #FFFFFF;
            --model-panel-bg: #FFFFFF;
            --hist-card-border: #E2DFF0;
            --hist-card-shadow: 0 2px 10px rgba(31, 20, 74, 0.045);
            --hist-icon-badge-bg: rgba(124, 58, 237, 0.10);
            --hist-pill-bg: rgba(124, 58, 237, 0.12);
            --hist-pill-border: rgba(124, 58, 237, 0.22);
            --hist-pill-text: #5B21B6;
            --hist-privacy-bg: rgba(124, 58, 237, 0.09);
            --hist-privacy-border: rgba(124, 58, 237, 0.26);
            --hist-privacy-divider: rgba(124, 58, 237, 0.25);
            --hist-thead-bg: #F1EDFC;
            --hist-thead-text: #1A1633;
            --hist-row-divider: #ECEAF4;
            --hist-row-hover: #F8F7FD;
            --hist-muted-pill-bg: rgba(100, 116, 139, 0.12);
            --hist-muted-pill-border: rgba(100, 116, 139, 0.22);
            --hist-muted-pill-text: #334155;
            --hist-page-btn-bg: #FFFFFF;
            --hist-page-btn-border: #D9D5E8;
            --hist-page-btn-text: #1A1633;
            --hist-page-btn-disabled-bg: #F1F0F6;
            --hist-page-btn-disabled-text: #64637D;
            --hist-page-chip-bg: #F5F2FF;
            --hist-page-chip-border: #7C3AED;
            --hist-page-chip-text: #5B21B6;
            --hist-male-color: #2563EB;
            --hist-female-color: #DB2777;
            --hist-danger-bg: #FFFFFF;
            --hist-danger-border: #DC2626;
            --hist-danger-text: #DC2626;
            --hist-danger-hover-bg: #FEF2F2;
            --hist-danger-disabled-bg: #FEF2F2;
            --hist-danger-disabled-border: #FECACA;
            --hist-danger-disabled-text: #991B1B;
            --hist-primary-btn-solid: #6D28D9;
            --hist-primary-btn-bg: linear-gradient(135deg, #7C3AED 0%, #6D28D9 100%);
            --hist-primary-btn-hover: linear-gradient(135deg, #6D28D9 0%, #5B21B6 100%);
            --hist-primary-btn-shadow: 0 2px 10px rgba(109, 40, 217, 0.24);
            --hist-divider: #E2DFF0;
            --hist-error-bg: #FEF2F2;
            --hist-error-border: #FCA5A5;
            --hist-focus-ring: rgba(124, 58, 237, 0.22);
        }
    """
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

        /* Shared Structural & Typography Tokens (Dark reference across all themes) */
        :root {{
            --font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            --font-heading: 'Space Grotesk', -apple-system, BlinkMacSystemFont, sans-serif;
            --sidebar-width: clamp(242px, 15.5vw, 268px);
            --content-max-width: 1450px;
            --content-pad-inline: clamp(24px, 2.8vw, 48px);
            --radius-card: 16px;
            --radius-card-sm: 14px;
            --radius-btn: 10px;
            --border-w: 1px;
            --fs-brand: 15.5px;
            --fw-brand: 700;
            --lh-brand: 1.25;
            --ls-brand: -0.01em;
            --fs-brand-sub: 12px;
            --fw-brand-sub: 400;
            --lh-brand-sub: 1.2;
            --fs-nav: 14px;
            --fw-nav: 500;
            --fw-nav-active: 600;
            --lh-nav: 1.3;
            --fs-subnav: 13.5px;
            --fw-subnav: 400;
            --fw-subnav-active: 500;
            --fs-footer: 12px;
            --lh-footer: 1.35;
            --fs-footer-btn: 13.5px;
            --fw-footer-btn: 600;
            --fs-breadcrumb: 15px;
            --fw-breadcrumb: 500;
            --fw-breadcrumb-current: 600;
            --lh-breadcrumb: 38px;
            --fs-hero-title: 32px;
            --fw-hero-title: 700;
            --lh-hero-title: 1.25;
            --ls-hero-title: -0.02em;
            --fs-hero-sub: 16px;
            --fw-hero-sub: 600;
            --lh-hero-sub: 1.4;
            --ls-hero-sub: -0.01em;
            --fs-body: 14px;
            --lh-body: 1.6;
            --fs-card-title: 18px;
            --fw-card-title: 700;
            --lh-card-title: 1.3;
            --ls-card-title: -0.01em;
            --fs-card-desc: 14px;
            --lh-card-desc: 1.5;
            --fs-btn: 14.5px;
            --fw-btn: 600;
            --fs-strip-label: 13px;
            --fw-strip-label: 400;
            --fs-strip-value: 16px;
            --fw-strip-value: 600;
            --fs-how-heading: 21px;
            --fw-how-heading: 750;
            --ls-how-heading: -0.01em;
            --fs-step-text: 12.5px;
            --fw-step-text: 600;
            --lh-step-text: 1.25;
            --fs-page-title: 40px;
            --fs-h1: 38px;
            --fs-h2: 24px;
            --fs-h3: 19px;
            --fs-table: 13.5px;
        }}

        /* The outgoing preview can outlive its route stylesheet. Keep its
           media layer clipped to the same stage during the handoff. */
        #av-live-stage {{
            position: relative;
            width: 100%;
            aspect-ratio: 16 / 9;
            margin: 0 auto;
            border-radius: 12px;
            overflow: hidden;
            contain: layout style paint;
        }}
        #av-live-native-video {{
            display: block;
            width: 100%;
            height: 100%;
            object-fit: cover;
        }}
        #av-live-stage > .av-live-overlay-canvas,
        #av-live-stage-status {{
            position: absolute;
            inset: 0;
        }}
        #av-live-stage > .av-live-overlay-canvas {{
            width: 100%;
            height: 100%;
            pointer-events: none;
        }}
        #av-live-stage:not(.is-streaming) #av-live-native-video {{
            visibility: hidden;
        }}
        .stApp[data-theme="light"] #av-live-stage:not(.is-streaming) {{
            background: #F5F0FC;
            border: 1px solid #DFD2F7;
        }}
        .stApp[data-theme="light"] #av-live-stage:not(.is-streaming) #av-live-stage-status {{
            background: radial-gradient(circle at 50% 44%, #F4EEFF 0%, #ECE3FB 78%);
            color: #191331;
        }}
        /* Hide incomplete route blocks before the sidebar's next CSS delta. */
        .st-key-page_content_slot [class*="st-key-av_slot_"] {{
            gap: 0 !important;
            margin: 0 !important;
            padding: 0 !important;
        }}
        .st-key-page_content_slot [class*="st-key-page_root_"]:not(:has(.av-page-ready)),
        .st-key-page_content_slot [data-testid="stLayoutWrapper"]:has(> [class*="st-key-page_root_"]):not(:has(.av-page-ready)),
        .st-key-page_content_slot [data-testid="stElementContainer"]:has(.av-page-ready) {{
            display: none !important;
        }}
        {theme_vars}

        /* ============================================================
           AGEVISION AI - UNIFIED COMMERCIAL SAAS DASHBOARD STYLES
           SHARED STRUCTURAL LAYOUT, GRIDS, DIMENSIONS & THEME VARIABLES
           ============================================================ */

        /* 1. Global Viewport & Container Dimensions */
        [data-testid="stAppViewContainer"], .stApp {{
            background-color: var(--app-bg) !important;
            background: var(--app-bg) !important;
            color: var(--primary-text) !important;
            font-family: var(--font-family) !important;
        }}

        h1, h2, h3, .camera-header-title, .results-panel-title, .sidebar-brand-title {{
            font-family: var(--font-heading) !important;
        }}

        /* Unscoped intrinsic bounds so Home, Settings, and About illustrations never flash oversized across transitions */
        .saas-hero-art {{
            max-width: 100% !important;
            display: flex !important;
            align-items: center !important;
            justify-content: center !important;
            overflow: hidden !important;
        }}
        .hero-people {{
            display: block !important;
            width: min(100%, 235px) !important;
            max-width: min(100%, 235px) !important;
            max-height: 220px !important;
            height: auto !important;
            object-fit: contain !important;
            object-position: center !important;
        }}
        .settings-hero-svg {{
            width: min(100%, 162px) !important;
            max-width: 162px !important;
            height: auto !important;
            display: block !important;
            flex-shrink: 0 !important;
        }}
        .settings-runtime-face-wrap {{
            width: 84px !important;
            height: 84px !important;
            flex-shrink: 0 !important;
            display: flex !important;
            align-items: center !important;
            justify-content: center !important;
            overflow: hidden !important;
        }}
        .settings-runtime-face-img {{
            width: min(100%, 70px) !important;
            height: min(100%, 70px) !important;
            max-width: 70px !important;
            max-height: 70px !important;
            object-fit: contain !important;
            display: block !important;
        }}
        .settings-icon-tile svg,
        .about-icon-tile svg {{
            width: 19px !important;
            height: 19px !important;
            max-width: 21px !important;
            max-height: 21px !important;
            display: block !important;
            flex-shrink: 0 !important;
        }}
        .about-hero-img {{
            display: block !important;
            width: 100% !important;
            max-width: 320px !important;
            height: auto !important;
            object-fit: contain !important;
        }}
        .about-model-face-img {{
            display: block !important;
            width: 100% !important;
            max-width: 162px !important;
            height: auto !important;
            object-fit: contain !important;
        }}
        .about-training-img {{
            display: block !important;
            width: 100% !important;
            max-width: 360px !important;
            height: auto !important;
            object-fit: contain !important;
        }}
        .about-imp-img {{
            display: block !important;
            width: 100% !important;
            max-width: 300px !important;
            height: auto !important;
            object-fit: contain !important;
        }}
        .about-expr-svg {{
            display: block !important;
            width: 100% !important;
            max-width: 78px !important;
            max-height: 78px !important;
            height: auto !important;
            object-fit: contain !important;
        }}

        /* Single Global Shared Sidebar Architecture (Home Dashboard reference across all pages & themes) */
        .stApp:not(:has(.auth-form-panel, .st-key-auth-gate-root)) section[data-testid="stSidebar"],
        .stApp:not(:has(.auth-form-panel, .st-key-auth-gate-root)) [data-testid="stSidebar"] {{
            background-color: var(--sidebar-bg, #13111D) !important;
            background: var(--sidebar-surface, var(--sidebar-bg, #13111D)) !important;
            box-sizing: border-box !important;
        }}

        .stApp:not(:has(.auth-form-panel, .st-key-auth-gate-root)) section[data-testid="stSidebar"][aria-expanded="true"],
        .stApp:not(:has(.auth-form-panel, .st-key-auth-gate-root)) [data-testid="stSidebar"][aria-expanded="true"],
        .stApp:not(:has(.auth-form-panel, .st-key-auth-gate-root)) section[data-testid="stSidebar"][data-collapsed="false"],
        .stApp:not(:has(.auth-form-panel, .st-key-auth-gate-root)) [data-testid="stSidebar"][data-collapsed="false"] {{
            position: relative !important;
            isolation: isolate !important;
            overflow: clip !important;
            width: var(--sidebar-width) !important;
            min-width: var(--sidebar-width) !important;
            max-width: var(--sidebar-width) !important;
            background-color: var(--sidebar-bg, #13111D) !important;
            background: var(--sidebar-surface, var(--sidebar-bg, #13111D)) !important;
            border-right: 1px solid var(--sidebar-border, #3D354D) !important;
            box-shadow: var(--sidebar-shadow, none) !important;
        }}

        .stApp:not(:has(.auth-form-panel, .st-key-auth-gate-root)) section[data-testid="stSidebar"][aria-expanded="true"] > div,
        .stApp:not(:has(.auth-form-panel, .st-key-auth-gate-root)) [data-testid="stSidebar"][aria-expanded="true"] > div,
        .stApp:not(:has(.auth-form-panel, .st-key-auth-gate-root)) section[data-testid="stSidebar"][data-collapsed="false"] > div,
        .stApp:not(:has(.auth-form-panel, .st-key-auth-gate-root)) [data-testid="stSidebar"][data-collapsed="false"] > div {{
            width: 100% !important;
            min-width: 0 !important;
            max-width: 100% !important;
            box-sizing: border-box !important;
            overflow: clip !important;
            padding: 0 !important;
            background: transparent !important;
            background-color: transparent !important;
        }}

        .stApp:not(:has(.auth-form-panel, .st-key-auth-gate-root)) section[data-testid="stSidebar"]:not([aria-expanded="true"]):not([data-collapsed="false"]),
        .stApp:not(:has(.auth-form-panel, .st-key-auth-gate-root)) section[data-testid="stSidebar"][aria-expanded="false"],
        .stApp:not(:has(.auth-form-panel, .st-key-auth-gate-root)) [data-testid="stSidebar"][aria-expanded="false"],
        .stApp:not(:has(.auth-form-panel, .st-key-auth-gate-root)) section[data-testid="stSidebar"][data-collapsed="true"],
        .stApp:not(:has(.auth-form-panel, .st-key-auth-gate-root)) [data-testid="stSidebar"][data-collapsed="true"] {{
            width: 0 !important;
            min-width: 0 !important;
            max-width: 0 !important;
            flex: 0 0 0 !important;
            margin: 0 !important;
            padding: 0 !important;
            border-right: none !important;
            box-shadow: none !important;
            background: transparent !important;
            overflow: hidden !important;
            visibility: hidden !important;
            pointer-events: none !important;
        }}

        .stApp:not(:has(.auth-form-panel, .st-key-auth-gate-root)) section[data-testid="stSidebar"]:not([aria-expanded="true"]):not([data-collapsed="false"]) > div,
        .stApp:not(:has(.auth-form-panel, .st-key-auth-gate-root)) section[data-testid="stSidebar"][aria-expanded="false"] > div,
        .stApp:not(:has(.auth-form-panel, .st-key-auth-gate-root)) [data-testid="stSidebar"][aria-expanded="false"] > div,
        .stApp:not(:has(.auth-form-panel, .st-key-auth-gate-root)) section[data-testid="stSidebar"][data-collapsed="true"] > div,
        .stApp:not(:has(.auth-form-panel, .st-key-auth-gate-root)) [data-testid="stSidebar"][data-collapsed="true"] > div {{
            width: 0 !important;
            min-width: 0 !important;
            max-width: 0 !important;
            overflow: hidden !important;
        }}

        .stApp:not(:has(.auth-form-panel, .st-key-auth-gate-root)) section[data-testid="stSidebar"]:not([aria-expanded="true"]):not([data-collapsed="false"])::after,
        .stApp:not(:has(.auth-form-panel, .st-key-auth-gate-root)) section[data-testid="stSidebar"][aria-expanded="false"]::after,
        .stApp:not(:has(.auth-form-panel, .st-key-auth-gate-root)) section[data-testid="stSidebar"][data-collapsed="true"]::after {{
            content: none !important;
            display: none !important;
        }}

        .stApp:not([data-theme="light"]):not(:has(.auth-form-panel, .st-key-auth-gate-root)) section[data-testid="stSidebar"][aria-expanded="true"]::after,
        .stApp:not([data-theme="light"]):not(:has(.auth-form-panel, .st-key-auth-gate-root)) section[data-testid="stSidebar"][data-collapsed="false"]::after {{
            content: "" !important;
            position: absolute !important;
            z-index: 0 !important;
            pointer-events: none !important;
            left: -18% !important;
            right: -8% !important;
            bottom: 66px !important;
            height: 136px !important;
            background: linear-gradient(165deg, transparent 18%, rgba(93, 54, 145, 0.22) 52%, rgba(53, 36, 88, 0.08) 82%, transparent) !important;
            border-radius: 58% 42% 0 0 / 24% 44% 0 0 !important;
            transform: rotate(-7deg) !important;
        }}

        .stApp[data-theme="light"]:not(:has(.auth-form-panel, .st-key-auth-gate-root)) section[data-testid="stSidebar"][aria-expanded="true"]::after,
        .stApp[data-theme="light"]:not(:has(.auth-form-panel, .st-key-auth-gate-root)) section[data-testid="stSidebar"][data-collapsed="false"]::after {{
            content: "" !important;
            position: absolute !important;
            z-index: 0 !important;
            pointer-events: none !important;
            left: 0 !important;
            right: 0 !important;
            bottom: 0 !important;
            height: 220px !important;
            background: url("{sidebar_waves_light_data_uri}") no-repeat left bottom / 100% 100% !important;
            opacity: 0.92 !important;
        }}

        .stApp:not(:has(.auth-form-panel, .st-key-auth-gate-root)) section[data-testid="stSidebar"] [data-testid="stSidebarHeader"],
        .stApp:not(:has(.auth-form-panel, .st-key-auth-gate-root)) section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {{
            position: relative !important;
            z-index: 1 !important;
        }}

        /* The shared top inset takes precedence over route-specific padding shorthands. */
        @layer agevision-dashboard-spacing {{
            .stApp:has(.st-key-page_content_slot) {{
                --page-top-inset: 1.5rem;
            }}
            .stApp:has(.st-key-page_content_slot) :is(.block-container, [data-testid="stMainBlockContainer"]) {{
                padding-top: var(--page-top-inset) !important;
            }}

            /* Center only the ready Analyze landing page, below the shared top inset. */
            .stApp:has(.st-key-page_root_analyze_hub .av-page-ready[data-route="analyze_hub"])
            :is(.block-container, [data-testid="stMainBlockContainer"]) {{
                display: flex;
                flex-direction: column;
                box-sizing: border-box;
                min-height: 100vh;
                min-height: 100dvh;
                padding-bottom: var(--page-top-inset) !important;
            }}
            .stApp:has(.st-key-page_root_analyze_hub .av-page-ready[data-route="analyze_hub"])
            :is(.block-container, [data-testid="stMainBlockContainer"]) > [data-testid="stVerticalBlock"] {{
                display: flex;
                flex-direction: column;
                flex: 1 0 auto;
                justify-content: safe center !important;
            }}
        }}

        /* Main Content Container - Centered, 1450px Max Width, 56px Padding */
        [data-testid="stAppViewContainer"] > .main {{
            margin-left: 0 !important;
        }}

        .stMainBlockContainer.block-container,
        [data-testid="stMainBlockContainer"],
        [data-testid="stAppViewContainer"] .block-container {{
            max-width: var(--content-max-width) !important;
            padding-top: 1.25rem !important;
            padding-bottom: 40px !important;
            padding-left: var(--content-pad-inline) !important;
            padding-right: var(--content-pad-inline) !important;
            margin: 0 auto !important;
        }}

        /* Collapse empty style injection wrappers to remove unintended flex gaps */
        .stMainBlockContainer > .stVerticalBlock > div:has(> .stMarkdown > div > style:only-child),
        .stMainBlockContainer > .stVerticalBlock > div.element-container:has(style:only-child) {{
            display: none !important;
            margin: 0 !important;
            height: 0 !important;
        }}

        /* Setup deltas still occupy flex gaps even when their own height is zero. */
        :is(.block-container, [data-testid="stMainBlockContainer"]) > [data-testid="stVerticalBlock"]:has(> [data-testid="stLayoutWrapper"] > .st-key-page_content_slot),
        .st-key-page_content_slot {{
            row-gap: 0 !important;
        }}

        /* Streamlit wraps this hidden inline anchor in a paragraph with a bottom margin. */
        .st-key-page_root_live_camera [data-testid="stMarkdownContainer"] > p:has(> .av-live-camera-page-anchor:only-child) {{
            margin-bottom: 0 !important;
        }}

        /* Transparent Header with persistent Expand/Collapse control */
        header[data-testid="stHeader"] {{
            background: transparent !important;
            background-color: transparent !important;
            height: 0 !important;
            min-height: 0 !important;
            overflow: visible !important;
            pointer-events: none !important;
            z-index: 999999 !important;
        }}

        header[data-testid="stHeader"] [data-testid="stToolbar"] {{
            background: transparent !important;
            align-self: flex-start !important;
            height: 1.5rem !important;
            min-height: 1.5rem !important;
            pointer-events: none !important;
        }}

        [data-testid="stDecoration"],
        [data-testid="stStatusWidget"],
        header[data-testid="stHeader"] .stAppDeployButton {{
            display: none !important;
        }}

        header[data-testid="stHeader"] [data-testid="stToolbarActions"] button {{
            pointer-events: auto !important;
        }}

        header[data-testid="stHeader"] button[data-testid="stExpandSidebarButton"] {{
            height: 1.5rem !important;
            min-height: 0 !important;
        }}

        [data-testid="stSidebarCollapsedControl"],
        [data-testid="stExpandSidebarButton"],
        header[data-testid="stHeader"] button[data-testid="stExpandSidebarButton"] {{
            pointer-events: auto !important;
            visibility: visible !important;
            opacity: 1 !important;
            display: flex !important;
            align-items: center !important;
            justify-content: center !important;
            cursor: pointer !important;
            z-index: 1000000 !important;
        }}

        /* 2. Sidebar Layout & Navigation (Clean Normal Flow) */
        /* ONE scroll container: [data-testid="stSidebarContent"] (transparent so shared ::after wave sits cleanly behind z-index: 1 content) */
        [data-testid="stSidebarContent"] {{
            overflow: clip !important;
            width: 100% !important;
            box-sizing: border-box !important;
            height: 100vh !important;
            height: 100dvh !important;
            max-height: 100vh !important;
            max-height: 100dvh !important;
            display: flex !important;
            flex-direction: column !important;
            padding: 0 !important;
            background: transparent !important;
            background-color: transparent !important;
        }}

        iframe[height="0"]:not([title*="webrtc"]):not([title*="streamlit_webrtc"]),
        .stCustomComponentV1:has(iframe[height="0"]:not([title*="webrtc"]):not([title*="streamlit_webrtc"])),
        .stElementContainer:has(iframe[height="0"]:not([title*="webrtc"]):not([title*="streamlit_webrtc"])) {{
            opacity: 0 !important;
            visibility: hidden !important;
            width: 0 !important;
            height: 0 !important;
            min-height: 0 !important;
            max-height: 0 !important;
            overflow: hidden !important;
            margin: 0 !important;
            padding: 0 !important;
            border: none !important;
            position: absolute !important;
            pointer-events: none !important;
        }}

        [data-testid="stSidebarResizeHandle"] {{
            display: none !important;
        }}

        /* Sidebar Header (collapse button always visible on every page) */
        [data-testid="stSidebarHeader"] {{
            padding: 0.5rem 12px 0 !important;
            margin-bottom: 0 !important;
            min-height: 0 !important;
            height: auto !important;
            background: transparent !important;
            display: flex !important;
            align-items: center !important;
            justify-content: flex-end !important;
            flex-shrink: 0 !important;
            opacity: 1 !important;
            visibility: visible !important;
        }}

        /* Keep the collapse control beside the branding in the top-right corner. */
        .stApp:not(:has(.auth-form-panel, .st-key-auth-gate-root)) section[data-testid="stSidebar"] [data-testid="stSidebarHeader"] {{
            position: absolute !important;
            top: 0 !important;
            right: 0 !important;
            z-index: 2 !important;
        }}

        [data-testid="stSidebarHeader"] [data-testid="stSidebarCollapseButton"],
        [data-testid="stSidebarCollapseButton"],
        [data-testid="stSidebarHeader"] [data-testid="stSidebarCollapseButton"] button,
        [data-testid="stSidebarCollapseButton"] button,
        [data-testid="stSidebarCollapseButton"] span,
        [data-testid="stSidebarCollapseButton"] [data-testid="stIconMaterial"],
        [data-testid="stSidebarCollapseButton"] svg {{
            display: flex !important;
            align-items: center !important;
            justify-content: center !important;
            cursor: pointer !important;
            color: var(--text-secondary, #B4B4D0) !important;
            fill: currentColor !important;
            opacity: 1 !important;
            visibility: visible !important;
            pointer-events: auto !important;
        }}

        /* Sidebar User Content: Flex Column Layout (auto-fills remaining sidebar height above footer) */
        [data-testid="stSidebarUserContent"] {{
            padding: 0.5rem 0 0 !important;
            width: 100% !important;
            flex: 1 1 0% !important;
            min-height: 0 !important;
            height: auto !important;
            max-height: 100% !important;
            display: flex !important;
            flex-direction: column !important;
            overflow: clip !important;
            box-sizing: border-box !important;
        }}

        [data-testid="stSidebarUserContent"] > div,
        [data-testid="stSidebarUserContent"] > div > [data-testid="stVerticalBlock"] {{
            display: flex !important;
            flex-direction: column !important;
            height: 100% !important;
            max-height: 100% !important;
            box-sizing: border-box !important;
            gap: 0 !important;
            padding: 0 !important;
            margin: 0 !important;
            width: 100% !important;
            overflow: clip !important;
        }}

        /* 3-Section Sidebar Flexbox Layout: Fixed Brand, Scrollable Nav, Fixed Footer */
        [data-testid="stSidebarUserContent"] div:has(> .st-key-sb_brand),
        .st-key-sb_brand {{
            flex-shrink: 0 !important;
            flex-grow: 0 !important;
        }}

        [data-testid="stSidebarUserContent"] div:has(> .st-key-sb_nav) {{
            flex: 1 1 auto !important;
            min-height: 0 !important;
            display: flex !important;
            flex-direction: column !important;
            overflow: hidden !important;
            width: 100% !important;
        }}

        [data-testid="stSidebarUserContent"] div:has(> .st-key-sb_footer),
        .st-key-sb_footer {{
            flex-shrink: 0 !important;
            flex-grow: 0 !important;
            margin-top: auto !important;
            z-index: 10 !important;
            background: var(--sidebar-footer-bg, #13111D) !important;
            background-color: var(--sidebar-footer-bg, #13111D) !important;
        }}

        /* Keyed Container: sb_brand (Fixed Header) */
        .st-key-sb_brand {{
            padding: 2px 14px 6px 14px !important;
            margin: 0 !important;
            box-sizing: border-box !important;
            width: 100% !important;
            min-height: 52px !important;
            height: auto !important;
            flex: 0 0 auto !important;
        }}

        /* Reserve the complete branding and divider height in the sidebar flow. */
        .st-key-sb_brand [data-testid="stMarkdownContainer"] {{
            margin: 0 !important;
        }}

        .st-key-sb_brand [data-testid="stElementContainer"],
        .st-key-sb_brand .stElementContainer {{
            padding: 0 !important;
            margin: 0 !important;
            width: 100% !important;
            box-sizing: border-box !important;
        }}

        .sidebar-brand-container {{
            display: flex !important;
            align-items: center !important;
            gap: 12px !important;
            padding: 0 0 12px 0 !important;
            margin: 0 !important;
            border-bottom: 1px solid var(--sidebar-line, #26263D) !important;
        }}

        .sidebar-brand-icon {{
            width: 36px !important;
            height: 36px !important;
            min-width: 36px !important;
            min-height: 36px !important;
            max-width: 36px !important;
            max-height: 36px !important;
            background: #6A59E6 !important;
            border-radius: 10px !important;
            display: flex !important;
            align-items: center !important;
            justify-content: center !important;
            flex-shrink: 0 !important;
            box-shadow: 0 2px 8px rgba(106, 89, 230, 0.35) !important;
            border: none !important;
        }}

        .sidebar-brand-icon svg {{
            width: 20px !important;
            height: 20px !important;
            stroke: #FFFFFF !important;
            stroke-width: 2.2 !important;
        }}

        .sidebar-brand-details {{
            display: flex !important;
            flex-direction: column !important;
            justify-content: center !important;
            flex: 1 1 auto !important;
            min-width: 0 !important;
            gap: 2px !important;
        }}

        .sidebar-brand-title {{
            font-size: var(--fs-brand) !important;
            font-weight: var(--fw-brand) !important;
            color: var(--primary-text, #F3F4F6) !important;
            letter-spacing: var(--ls-brand) !important;
            line-height: var(--lh-brand) !important;
            white-space: nowrap !important;
            overflow: hidden !important;
            text-overflow: ellipsis !important;
        }}

        .sidebar-brand-subtitle {{
            font-size: clamp(0.6875rem, 0.72vw, 0.75rem) !important;
            color: var(--muted-text, #9CA3AF) !important;
            font-weight: var(--fw-brand-sub) !important;
            line-height: 1.3 !important;
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: clip !important;
            overflow-wrap: break-word !important;
        }}

        .sidebar-brand-tagline {{
            font-size: 0.65625rem !important;
            color: var(--muted-text, #9CA3AF) !important;
            opacity: 0.85 !important;
            font-weight: 400 !important;
            line-height: 1.25 !important;
            white-space: normal !important;
            overflow: visible !important;
            overflow-wrap: break-word !important;
        }}

        /* Keyed Container: sb_nav (Middle Scrollable Navigation Region) */
        section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] div.st-key-sb_nav,
        section[data-testid="stSidebar"] div.st-key-sb_nav,
        div.st-key-sb_nav,
        .st-key-sb_nav {{
            --sidebar-nav-gap: 16px;
            --sidebar-nav-row-height: 44px;
            --sidebar-submenu-offset: 7px;
            --sidebar-submenu-gap: 2px;
            gap: var(--sidebar-nav-gap) !important;
            flex: 1 1 auto !important;
            min-height: 0 !important;
            height: 100% !important;
            overflow-y: auto !important;
            overflow-x: clip !important;
            scroll-behavior: smooth;
            padding: 4px 8px 16px 8px !important;
            box-sizing: border-box !important;
            width: 100% !important;
            scrollbar-width: thin !important;
            scrollbar-color: rgba(255, 255, 255, 0.18) transparent !important;
            overscroll-behavior: contain !important;
        }}

        section[data-testid="stSidebar"] div.st-key-sb_nav::-webkit-scrollbar,
        div.st-key-sb_nav::-webkit-scrollbar {{
            width: 4px !important;
        }}

        section[data-testid="stSidebar"] div.st-key-sb_nav::-webkit-scrollbar-track,
        div.st-key-sb_nav::-webkit-scrollbar-track {{
            background: transparent !important;
        }}

        section[data-testid="stSidebar"] div.st-key-sb_nav::-webkit-scrollbar-thumb,
        div.st-key-sb_nav::-webkit-scrollbar-thumb {{
            background: rgba(255, 255, 255, 0.18) !important;
            border-radius: 4px !important;
        }}

        section[data-testid="stSidebar"] div.st-key-sb_nav::-webkit-scrollbar-thumb:hover,
        div.st-key-sb_nav::-webkit-scrollbar-thumb:hover {{
            background: rgba(167, 139, 250, 0.5) !important;
        }}

        section[data-testid="stSidebar"] .st-key-sb_nav > .stVerticalBlock,
        section[data-testid="stSidebar"] .st-key-sb_nav > div[data-testid="stLayoutWrapper"] > .stVerticalBlock,
        section[data-testid="stSidebar"] .st-key-sb_nav > [data-testid="stVerticalBlock"],
        .st-key-sb_nav .stVerticalBlock,
        .st-key-sb_nav div[data-testid="stLayoutWrapper"] {{
            height: auto !important;
            min-height: 0 !important;
            max-height: none !important;
            overflow: visible !important;
            flex: 0 0 auto !important;
            display: flex !important;
            flex-direction: column !important;
            width: 100% !important;
        }}

        /* A mounted, zero-height submenu must not get a second flex gap. */
        section[data-testid="stSidebar"] .st-key-sb_nav [class*="st-key-nav_group_"] {{
            gap: 0 !important;
            margin: 0 !important;
            padding: 0 !important;
        }}

        .st-key-sb_nav [data-testid="stElementContainer"],
        .st-key-sb_nav .stElementContainer {{
            margin: 0 !important;
            padding: 0 !important;
            width: 100% !important;
        }}

        .st-key-sb_nav .stButton {{
            width: 100% !important;
            margin: 0 !important;
            padding: 0 !important;
        }}

        /* Clean button reset in navigation region with high specificity */
        section[data-testid="stSidebar"] div.st-key-sb_nav div[class*="st-key-nav_item_"] div[data-testid="stButton"] > button,
        section[data-testid="stSidebar"] div.st-key-sb_nav div[class*="st-key-sub_item_"] div[data-testid="stButton"] > button {{
            display: flex !important;
            align-items: center !important;
            justify-content: flex-start !important;
            width: 100% !important;
            box-sizing: border-box !important;
            border: none !important;
            outline: none !important;
            box-shadow: none !important;
            text-align: left !important;
            cursor: pointer !important;
            background-color: transparent !important;
            background: transparent !important;
            transition: none !important;
        }}

        section[data-testid="stSidebar"] div.st-key-sb_nav .stButton > button:focus,
        section[data-testid="stSidebar"] div.st-key-sb_nav .stButton > button:active {{
            outline: none !important;
            box-shadow: none !important;
            border: none !important;
        }}
        section[data-testid="stSidebar"] div.st-key-sb_nav div[class*="st-key-nav_item_"] div[data-testid="stButton"] > button:focus:not(:focus-visible):not(:hover),
        section[data-testid="stSidebar"] div.st-key-sb_nav div[class*="st-key-sub_item_"] div[data-testid="stButton"] > button:focus:not(:focus-visible):not(:hover) {{
            background: transparent !important;
            background-color: transparent !important;
            border: 1px solid transparent !important;
            box-shadow: none !important;
        }}

        section[data-testid="stSidebar"] div.st-key-sb_nav button > div,
        section[data-testid="stSidebar"] div.st-key-sb_nav button div[data-testid="stMarkdownContainer"],
        section[data-testid="stSidebar"] div.st-key-sb_nav button [data-testid="stMarkdownContainer"] {{
            display: flex !important;
            align-items: center !important;
            justify-content: flex-start !important;
            width: auto !important;
            flex: 1 1 auto !important;
            min-width: 0 !important;
            margin: 0 !important;
            padding: 0 !important;
        }}

        section[data-testid="stSidebar"] div.st-key-sb_nav button [data-testid="stMarkdownContainer"] p {{
            margin: 0 !important;
            padding: 0 !important;
            line-height: var(--lh-nav) !important;
            text-align: left !important;
            white-space: nowrap !important;
            overflow: visible !important;
            text-overflow: clip !important;
            font-size: var(--fs-nav) !important;
        }}

        /* Main navigation buttons retain the same border box in every state. */
        section[data-testid="stSidebar"] div.st-key-sb_nav div[class*="st-key-nav_item_"] div[data-testid="stButton"] > button {{
            height: var(--sidebar-nav-row-height) !important;
            min-height: var(--sidebar-nav-row-height) !important;
            padding: 0 12px !important;
            border: 1px solid transparent !important;
            border-radius: 12px !important;
            background: transparent !important;
            background-color: transparent !important;
            color: var(--nav-text, #C4BBD1) !important;
            font-size: var(--fs-nav) !important;
            font-weight: var(--fw-nav) !important;
        }}

        /* Inactive Main Nav Hover */
        section[data-testid="stSidebar"] div.st-key-sb_nav div[class*="st-key-nav_item_"] div[data-testid="stButton"] > button:hover {{
            background: var(--nav-hover-bg, #1A2029) !important;
            background-color: var(--nav-hover-bg, #1A2029) !important;
            color: var(--nav-hover-text, #F3F4F6) !important;
        }}

        /* Main Navigation SVG Icons (Consistent 18px dimensions, 12px gap via mask) */
        section[data-testid="stSidebar"] div.st-key-sb_nav div[class*="st-key-nav_item_"] div[data-testid="stButton"] > button::before {{
            content: "" !important;
            display: inline-block !important;
            flex-shrink: 0 !important;
            width: 18px !important;
            height: 18px !important;
            min-width: 18px !important;
            margin-right: 12px !important;
            background-color: var(--nav-icon, #929CAB) !important;
            -webkit-mask-size: contain !important;
            mask-size: contain !important;
            -webkit-mask-repeat: no-repeat !important;
            mask-repeat: no-repeat !important;
            -webkit-mask-position: center !important;
            mask-position: center !important;
            transition: none !important;
        }}

        section[data-testid="stSidebar"] div.st-key-sb_nav div[class*="st-key-nav_item_"] div[data-testid="stButton"] > button:hover::before {{
            background-color: var(--nav-hover-text, #F3F4F6);
        }}

        /* 1. Home */
        .st-key-nav_btn_home button::before {{
            -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M3 9l9-7 9 7v11a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z'/%3E%3Cpolyline points='9 22 9 12 15 12 15 22'/%3E%3C/svg%3E") !important;
            mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M3 9l9-7 9 7v11a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z'/%3E%3Cpolyline points='9 22 9 12 15 12 15 22'/%3E%3C/svg%3E") !important;
        }}

        /* 2. Analyze */
        .st-key-nav_btn_analyze button::before {{
            -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Ccircle cx='11' cy='11' r='8'/%3E%3Cline x1='21' y1='21' x2='16.65' y2='16.65'/%3E%3C/svg%3E") !important;
            mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Ccircle cx='11' cy='11' r='8'/%3E%3Cline x1='21' y1='21' x2='16.65' y2='16.65'/%3E%3C/svg%3E") !important;
        }}

        /* 3. Facial Emotion Detection */
        .st-key-nav_btn_emotion button::before {{
            -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Ccircle cx='12' cy='12' r='10'/%3E%3Cpath d='M8 14s1.5 2 4 2 4-2 4-2'/%3E%3Cline x1='9' y1='9' x2='9.01' y2='9'/%3E%3Cline x1='15' y1='9' x2='15.01' y2='9'/%3E%3C/svg%3E") !important;
            mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Ccircle cx='12' cy='12' r='10'/%3E%3Cpath d='M8 14s1.5 2 4 2 4-2 4-2'/%3E%3Cline x1='9' y1='9' x2='9.01' y2='9'/%3E%3Cline x1='15' y1='9' x2='15.01' y2='9'/%3E%3C/svg%3E") !important;
        }}

        /* 4. Live Camera */
        .st-key-nav_btn_camera button::before {{
            -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z'/%3E%3Ccircle cx='12' cy='13' r='4'/%3E%3C/svg%3E") !important;
            mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z'/%3E%3Ccircle cx='12' cy='13' r='4'/%3E%3C/svg%3E") !important;
        }}

        /* 5. History */
        .st-key-nav_btn_history button::before {{
            -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8'/%3E%3Cpath d='M3 3v5h5'/%3E%3Cpolyline points='12 7 12 12 15 15'/%3E%3C/svg%3E") !important;
            mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8'/%3E%3Cpath d='M3 3v5h5'/%3E%3Cpolyline points='12 7 12 12 15 15'/%3E%3C/svg%3E") !important;
        }}

        /* 6. Settings */
        .st-key-nav_btn_settings button::before {{
            -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Ccircle cx='12' cy='12' r='4'/%3E%3Cpath d='M12 2v2'/%3E%3Cpath d='M12 20v2'/%3E%3Cpath d='M4.93 4.93l1.41 1.41'/%3E%3Cpath d='M17.66 17.66l1.41 1.41'/%3E%3Cpath d='M2 12h2'/%3E%3Cpath d='M20 12h2'/%3E%3Cpath d='M6.34 17.66l-1.41 1.41'/%3E%3Cpath d='M19.07 4.93l-1.41 1.41'/%3E%3C/svg%3E") !important;
            mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Ccircle cx='12' cy='12' r='4'/%3E%3Cpath d='M12 2v2'/%3E%3Cpath d='M12 20v2'/%3E%3Cpath d='M4.93 4.93l1.41 1.41'/%3E%3Cpath d='M17.66 17.66l1.41 1.41'/%3E%3Cpath d='M2 12h2'/%3E%3Cpath d='M20 12h2'/%3E%3Cpath d='M6.34 17.66l-1.41 1.41'/%3E%3Cpath d='M19.07 4.93l-1.41 1.41'/%3E%3C/svg%3E") !important;
        }}

        /* 7. About AI */
        .st-key-nav_btn_about button::before {{
            -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Ccircle cx='12' cy='12' r='10'/%3E%3Cline x1='12' y1='16' x2='12' y2='12'/%3E%3Cline x1='12' y1='8' x2='12.01' y2='8'/%3E%3C/svg%3E") !important;
            mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Ccircle cx='12' cy='12' r='10'/%3E%3Cline x1='12' y1='16' x2='12' y2='12'/%3E%3Cline x1='12' y1='8' x2='12.01' y2='8'/%3E%3C/svg%3E") !important;
        }}

        /* Submenu Wrapper & Container (Smooth grid expand/collapse with zero abrupt vertical jumping) */
        section[data-testid="stSidebar"] .st-key-sb_nav [data-testid="stLayoutWrapper"]:has(> [class*="st-key-subnav_"]) {{
            display: grid !important;
            grid-template-rows: 1fr;
            overflow: hidden !important;
            min-height: 0 !important;
            opacity: 1 !important;
            visibility: visible !important;
            transition: grid-template-rows 0.26s cubic-bezier(0.22, 1, 0.36, 1), opacity 0.2s ease !important;
        }}

        section[data-testid="stSidebar"] .st-key-sb_nav [class*="st-key-subnav_"] {{
            min-height: 0 !important;
            overflow: hidden !important;
            margin: var(--sidebar-submenu-offset) 0 0 !important;
            padding: 0 !important;
            box-sizing: border-box !important;
            width: calc(100% - 20px) !important;
            display: flex !important;
            flex-direction: column !important;
            gap: var(--sidebar-submenu-gap) !important;
            transition: margin-top 0.26s cubic-bezier(0.22, 1, 0.36, 1) !important;
        }}

        /* Independently scrollable About AI submenu while keeping account footer and sb_nav unclipped */
        section[data-testid="stSidebar"] div.st-key-sb_nav div.st-key-subnav_about {{
            max-height: clamp(68px, calc(100dvh - 730px), 176px) !important;
            overflow-y: auto !important;
            overflow-x: hidden !important;
            overscroll-behavior: contain !important;
            scrollbar-width: thin !important;
            scrollbar-color: rgba(167, 139, 250, 0.42) transparent !important;
            padding-right: 4px !important;
        }}
        section[data-testid="stSidebar"] div.st-key-sb_nav div.st-key-subnav_about::-webkit-scrollbar {{
            width: 4px !important;
        }}
        section[data-testid="stSidebar"] div.st-key-sb_nav div.st-key-subnav_about::-webkit-scrollbar-track {{
            background: transparent !important;
        }}
        section[data-testid="stSidebar"] div.st-key-sb_nav div.st-key-subnav_about::-webkit-scrollbar-thumb {{
            background: rgba(167, 139, 250, 0.42) !important;
            border-radius: 4px !important;
        }}
        .stApp[data-theme="light"] section[data-testid="stSidebar"] div.st-key-sb_nav div.st-key-subnav_about {{
            scrollbar-color: rgba(124, 58, 237, 0.35) transparent !important;
        }}
        .stApp[data-theme="light"] section[data-testid="stSidebar"] div.st-key-sb_nav div.st-key-subnav_about::-webkit-scrollbar-thumb {{
            background: rgba(124, 58, 237, 0.35) !important;
        }}

        /* Keep submenu rows mounted and collapse inactive branches smoothly without 0ms display flips. */
        .stApp:not(:has([class*="st-key-page_root_analyze"] .av-page-ready[data-route^="analyze_"])) section[data-testid="stSidebar"] .st-key-sb_nav [data-testid="stLayoutWrapper"]:has(> .st-key-subnav_analyze),
        .stApp:not(:has(.st-key-page_root_settings .av-page-ready[data-route="settings"])) section[data-testid="stSidebar"] .st-key-sb_nav [data-testid="stLayoutWrapper"]:has(> .st-key-subnav_settings),
        .stApp:not(:has(.st-key-page_root_about .av-page-ready[data-route="about"])) section[data-testid="stSidebar"] .st-key-sb_nav [data-testid="stLayoutWrapper"]:has(> .st-key-subnav_about) {{
            grid-template-rows: 0fr !important;
            opacity: 0 !important;
            pointer-events: none !important;
            visibility: hidden !important;
        }}
        .stApp:not(:has([class*="st-key-page_root_analyze"] .av-page-ready[data-route^="analyze_"])) section[data-testid="stSidebar"] .st-key-sb_nav .st-key-subnav_analyze,
        .stApp:not(:has(.st-key-page_root_settings .av-page-ready[data-route="settings"])) section[data-testid="stSidebar"] .st-key-sb_nav .st-key-subnav_settings,
        .stApp:not(:has(.st-key-page_root_about .av-page-ready[data-route="about"])) section[data-testid="stSidebar"] .st-key-sb_nav .st-key-subnav_about {{
            margin-top: 0 !important;
        }}
        .stApp:not(:has(.st-key-page_root_about .av-page-ready[data-route="about"])) section[data-testid="stSidebar"] .st-key-sb_footer div.st-key-sidebar_about_back_home_btn {{
            height: 0 !important;
            max-height: 0 !important;
            min-height: 0 !important;
            margin-top: -16px !important;
            margin-bottom: 0 !important;
            padding: 0 !important;
            border: 0 !important;
            opacity: 0 !important;
            pointer-events: none !important;
            visibility: hidden !important;
            overflow: hidden !important;
        }}
        @media (prefers-reduced-motion: reduce) {{
            section[data-testid="stSidebar"] [data-testid="stLayoutWrapper"]:has(> [class*="st-key-subnav_"]),
            section[data-testid="stSidebar"] .st-key-sb_nav [class*="st-key-subnav_"],
            section[data-testid="stSidebar"] .st-key-sb_footer div.st-key-sidebar_about_back_home_btn {{
                transition: none !important;
            }}
            section[data-testid="stSidebar"] div.st-key-sb_nav {{
                scroll-behavior: auto !important;
            }}
        }}

        /* Keep sidebar & main elements visible and solid during reruns (no opacity dips on theme/page switches) */
        /* Camera-only elements may outlive the camera root while Streamlit applies a route's deltas. */
        [data-testid="stMain"] :is(.st-key-camera_mode_segmented, .st-key-live_cam_mode_panel_stream,
            .st-key-live_cam_res_panel_stream, .st-key-live_cam_res_panel_snap, .st-key-live_camera_display_card,
            .st-key-live_camera_expr_container, .st-key-live_camera_mode_wait, .st-key-live_camera_res_wait):not(.st-key-page_root_live_camera *),
        .st-key-live_camera_mode_wait,
        .st-key-live_camera_res_wait {{
            display: none !important;
        }}

        [data-testid="stSidebar"] [data-stale="true"],
        [data-testid="stSidebar"] .stElementContainer[data-stale="true"],
        [data-testid="stSidebar"] .stElementContainer[data-stale="true"] *,
        [data-testid="stSidebar"] div[data-stale="true"],
        [data-testid="stSidebar"] div[data-stale="true"] *,
        [data-testid="stSidebar"] .stElement--stale,
        [data-testid="stMain"] [data-stale="true"],
        [data-testid="stMain"] .stElementContainer[data-stale="true"],
        [data-testid="stMain"] div[data-stale="true"],
        [data-testid="stMain"] .stElement--stale {{
            opacity: 1 !important;
            transition: none !important;
            animation: none !important;
        }}

        /* Submenu Item Buttons & Links */
        section[data-testid="stSidebar"] div.st-key-sb_nav div[class*="st-key-sub_item_"] div[data-testid="stButton"] > button,
        .sidebar-subnav-links,
        .sidebar-subnav-link {{
            width: 100% !important;
            box-sizing: border-box !important;
        }}

        section[data-testid="stSidebar"] div.st-key-sb_nav div[class*="st-key-sub_item_"] div[data-testid="stButton"] > button,
        .sidebar-subnav-link {{
            height: 30px !important;
            min-height: 30px !important;
            padding: 0 10px !important;
            border-radius: 8px !important;
            background: transparent !important;
            background-color: transparent !important;
            color: var(--subnav-text, #9CA3AF) !important;
            font-size: var(--fs-subnav) !important;
            font-weight: var(--fw-subnav) !important;
            text-decoration: none !important;
            white-space: nowrap !important;
            overflow: hidden !important;
            text-overflow: ellipsis !important;
            display: flex !important;
            align-items: center !important;
            cursor: pointer !important;
            transition: none !important;
        }}

        /* Inactive Submenu Hover */
        section[data-testid="stSidebar"] div.st-key-sb_nav div[class*="st-key-sub_item_"] div[data-testid="stButton"] > button:hover,
        .sidebar-subnav-link:hover {{
            background: var(--nav-hover-bg, #1A2029) !important;
            background-color: var(--nav-hover-bg, #1A2029) !important;
            color: var(--nav-hover-text, #F3F4F6) !important;
            text-decoration: none !important;
        }}

        /* HTML subsection labels use the same typography as Streamlit button labels. */
        .sidebar-subnav-link {{
            font-size: var(--fs-nav) !important;
            line-height: var(--lh-nav) !important;
            text-align: left !important;
            justify-content: flex-start !important;
            border: none !important;
            box-shadow: none !important;
        }}

        /* Active Submenu Item & Immediate Pending Click State */
        .sidebar-subnav-link.active,
        .sidebar-subnav-link[data-active="true"],
        section[data-testid="stSidebar"] div.st-key-sb_nav div[class*="st-key-sub_item_"] button.scrollspy-active,
        section[data-testid="stSidebar"] div.st-key-sb_nav div[class*="st-key-sub_item_"] button.scrollspy-active:hover {{
            background: var(--subnav-active-bg, #1A2029) !important;
            background-color: var(--subnav-active-bg, #1A2029) !important;
            color: var(--subnav-active-text, #A78BFA) !important;
            text-decoration: none !important;
        }}

        section[data-testid="stSidebar"] div.st-key-sb_nav div[class*="st-key-sub_item_"] button.scrollspy-active,
        section[data-testid="stSidebar"] div.st-key-sb_nav div[class*="st-key-sub_item_"] button.scrollspy-active:hover {{
            font-weight: var(--fw-subnav-active) !important;
        }}

        section[data-testid="stSidebar"] div.st-key-sb_nav div[class*="st-key-sub_item_"] button.scrollspy-active [data-testid="stMarkdownContainer"] p,
        section[data-testid="stSidebar"] div.st-key-sb_nav div[class*="st-key-sub_item_"] button.scrollspy-active:hover [data-testid="stMarkdownContainer"] p {{
            color: var(--subnav-active-text, #A78BFA) !important;
        }}

        section[data-testid="stSidebar"] div.st-key-sb_nav div[class*="st-key-nav_item_"] button.av-nav-pending,
        section[data-testid="stSidebar"] div.st-key-sb_nav div[class*="st-key-nav_item_"] button.av-nav-pending:hover {{
            background: var(--nav-active-bg, rgba(109, 63, 234, 0.16)) !important;
            background-color: var(--nav-active-bg, rgba(109, 63, 234, 0.16)) !important;
            color: var(--nav-active-text, #F5F2FA) !important;
            border: 1px solid var(--nav-active-border, rgba(168, 121, 245, 0.72)) !important;
            box-shadow: var(--nav-active-shadow, none) !important;
            border-radius: 12px !important;
            font-weight: var(--fw-nav-active) !important;
            padding: 0 12px !important;
        }}

        section[data-testid="stSidebar"] div.st-key-sb_nav div[class*="st-key-nav_item_"] button.av-nav-pending::before {{
            background-color: var(--nav-active-text, #ECECF6) !important;
        }}

        .stApp[data-theme="light"] section[data-testid="stSidebar"] div.st-key-sb_nav div[class*="st-key-nav_item_"] button.av-nav-pending [data-testid="stMarkdownContainer"] p {{
            color: var(--nav-active-text, #6D28D9) !important;
        }}

        .sidebar-subnav-links {{
            display: flex !important;
            flex-direction: column !important;
            gap: var(--sidebar-submenu-gap) !important;
            width: 100% !important;
            margin: 0 !important;
            padding: 0 !important;
        }}

        /* Sticky / Fixed Footer */
        .st-key-sb_footer {{
            flex-shrink: 0 !important;
            margin-top: auto !important;
            padding: 8px 10px 10px 10px !important;
            border-top: 1px solid var(--sidebar-footer-border, #3D354D) !important;
            background: var(--sidebar-footer-bg, #13111D) !important;
            background-color: var(--sidebar-footer-bg, #13111D) !important;
            box-sizing: border-box !important;
            width: 100% !important;
            z-index: 10 !important;
        }}

        .st-key-sb_footer [data-testid="stElementContainer"],
        .st-key-sb_footer .stElementContainer {{
            padding: 0 !important;
            margin: 0 !important;
            width: 100% !important;
            box-sizing: border-box !important;
        }}

        .sidebar-bottom-section {{
            padding: 0 !important;
            margin: 0 0 10px 0 !important;
        }}

        .sidebar-guest-row {{
            display: flex !important;
            align-items: center !important;
            gap: 10px !important;
            margin-bottom: 10px !important;
        }}

        .sidebar-guest-user-icon {{
            flex-shrink: 0 !important;
            width: 16px !important;
            height: 16px !important;
            color: var(--footer-icon-color, #94A3B8) !important;
            stroke: var(--footer-icon-color, #94A3B8) !important;
        }}

        .sidebar-guest-text {{
            font-size: var(--fs-footer) !important;
            color: var(--muted-text, #A0A0C2) !important;
            line-height: var(--lh-footer) !important;
            word-break: break-word !important;
        }}

        /* Exit Guest Mode / Log Out button */
        section[data-testid="stSidebar"] .st-key-sb_footer .stButton,
        section[data-testid="stSidebar"] .st-key-sb_footer div[data-testid="stButton"] > button,
        section[data-testid="stSidebar"] .st-key-sidebar_exit_guest_btn div[data-testid="stButton"] > button,
        section[data-testid="stSidebar"] .st-key-sidebar_logout_btn div[data-testid="stButton"] > button {{
            width: 100% !important;
            height: 44px !important;
            min-height: 44px !important;
            background: var(--footer-btn-bg, #1A1A2C) !important;
            border: 1px solid var(--footer-btn-border, #34345A) !important;
            border-radius: 12px !important;
            color: var(--footer-btn-text, #ECECF6) !important;
            font-size: var(--fs-footer-btn) !important;
            font-weight: var(--fw-footer-btn) !important;
            display: flex !important;
            align-items: center !important;
            justify-content: center !important;
            cursor: pointer !important;
            transition: none !important;
        }}

        section[data-testid="stSidebar"] .st-key-sb_footer div.st-key-sidebar_about_back_home_btn {{
            height: 44px !important;
            max-height: 44px !important;
            min-height: 0 !important;
            overflow: hidden !important;
            margin-top: 0 !important;
            margin-bottom: 0 !important;
            opacity: 1 !important;
            visibility: visible !important;
            pointer-events: auto !important;
            transition: height 0.26s cubic-bezier(0.22, 1, 0.36, 1), max-height 0.26s cubic-bezier(0.22, 1, 0.36, 1), margin 0.26s cubic-bezier(0.22, 1, 0.36, 1), opacity 0.2s ease !important;
        }}
        section[data-testid="stSidebar"] .st-key-sb_footer div.st-key-sidebar_about_back_home_btn .stButton {{
            min-height: 0 !important;
        }}

        .st-key-sb_footer .stButton button:hover,
        .st-key-sidebar_exit_guest_btn button:hover,
        .st-key-sidebar_logout_btn button:hover {{
            background: var(--footer-btn-hover-bg, #1A2029) !important;
            border-color: var(--footer-btn-hover-border, #A78BFA) !important;
            color: var(--footer-btn-hover-text, #FFFFFF) !important;
        }}

        /* Compatibility block for AppTest and widget state: completely hidden */
        [data-testid="stSidebarUserContent"] div[class*="st-key-sb_compat"],
        [data-testid="stSidebarUserContent"] .st-key-sb_compat,
        [data-testid="stSidebarUserContent"] .st-key-sb_compat *,
        [data-testid="stSidebar"] input[type="radio"],
        [data-testid="stSidebar"] [role="radiogroup"] {{
            display: none !important;
            visibility: hidden !important;
            height: 0 !important;
            width: 0 !important;
            min-height: 0 !important;
            max-height: 0 !important;
            padding: 0 !important;
            margin: 0 !important;
            opacity: 0 !important;
            pointer-events: none !important;
            overflow: hidden !important;
        }}

        /* Light Mode Support: Sidebar scrollbar */

        .stApp[data-theme="light"] section[data-testid="stSidebar"] div.st-key-sb_nav,
        .stApp[data-theme="light"] div.st-key-sb_nav {{
            scrollbar-color: rgba(0, 0, 0, 0.18) transparent !important;
        }}

        .stApp[data-theme="light"] section[data-testid="stSidebar"] div.st-key-sb_nav::-webkit-scrollbar-thumb,
        .stApp[data-theme="light"] div.st-key-sb_nav::-webkit-scrollbar-thumb {{
            background: rgba(0, 0, 0, 0.18) !important;
        }}

        .stApp[data-theme="light"] section[data-testid="stSidebar"] div.st-key-sb_nav::-webkit-scrollbar-thumb:hover,
        .stApp[data-theme="light"] div.st-key-sb_nav::-webkit-scrollbar-thumb:hover {{
            background: rgba(124, 58, 237, 0.45) !important;
        }}
        /* 4. Top Header Bar Breadcrumb */
        .header-breadcrumb {{
            font-size: var(--fs-breadcrumb);
            font-weight: var(--fw-breadcrumb);
            color: var(--muted-text);
            display: flex;
            align-items: center;
            gap: 8px;
            margin: 0 0 18px 0 !important;
            height: var(--lh-breadcrumb);
            line-height: var(--lh-breadcrumb);
        }}
        .breadcrumb-app {{ color: var(--muted-text); }}
        .breadcrumb-sep {{ color: var(--border-color); font-size: 16px; }}
        .breadcrumb-current {{ color: var(--primary-text); font-weight: var(--fw-breadcrumb-current); }}

        /* Popover Dropdown Container */
        [data-baseweb="popover"],
        [data-baseweb="popover"] > div,
        div[data-testid="stPopoverBody"] {{
            background-color: var(--card-bg) !important;
            background: var(--card-bg) !important;
            border: 1px solid var(--border-color) !important;
            border-radius: 12px !important;
            color: var(--primary-text) !important;
            box-shadow: var(--popover-shadow) !important;
            padding: 14px 16px !important;
        }}

        [data-baseweb="popover"] p,
        [data-baseweb="popover"] span,
        [data-baseweb="popover"] div,
        [data-baseweb="popover"] * {{
            color: var(--primary-text) !important;
        }}

        [data-baseweb="popover"] .stCaption,
        [data-baseweb="popover"] small,
        [data-baseweb="popover"] [data-testid="stCaptionContainer"] {{
            color: var(--secondary-text) !important;
        }}

        [data-baseweb="popover"] button {{
            background-color: var(--card-hover-bg) !important;
            background: var(--card-hover-bg) !important;
            border: 1px solid var(--border-color) !important;
            color: var(--primary-text) !important;
            border-radius: 8px !important;
            font-size: 13.5px !important;
            font-weight: 600 !important;
        }}

        [data-baseweb="popover"] button:hover {{
            background-color: var(--card-bg) !important;
            border-color: var(--accent-color) !important;
            color: var(--accent-color) !important;
        }}

        /* 5. Hero Section Alignment */
        [data-testid*="st-key-saas-hero-card"],
        .st-key-saas-hero-card {{
            position: relative;
            background: var(--card-bg) !important;
            border: 1px solid var(--border-color) !important;
            border-radius: 16px !important;
            padding: 32px !important;
            margin-top: 14px !important;
            margin-bottom: 28px !important;
            overflow: hidden !important;
            box-sizing: border-box !important;
        }}

        .saas-hero-glow {{
            position: absolute;
            top: -80px;
            right: -40px;
            width: 480px;
            height: 380px;
            background: radial-gradient(circle, var(--accent-glow) 0%, transparent 70%);
            pointer-events: none;
            border-radius: 50%;
        }}

        .saas-hero-content {{
            position: relative !important;
            z-index: 2 !important;
            display: flex !important;
            flex-direction: column !important;
            align-items: flex-start !important;
            justify-content: flex-start !important;
            width: 100% !important;
            text-align: left !important;
            margin: 0 !important;
            padding: 0 !important;
        }}

        .saas-hero-title {{
            font-size: var(--fs-hero-title) !important;
            font-weight: var(--fw-hero-title) !important;
            color: var(--primary-text) !important;
            margin: 0 0 8px 0 !important;
            padding: 0 !important;
            letter-spacing: var(--ls-hero-title) !important;
            line-height: var(--lh-hero-title) !important;
            text-align: left !important;
        }}

        .saas-gradient-text {{
            background: linear-gradient(110deg, #9b78ff 10%, #7651e8 90%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }}

        .saas-hero-subtitle {{
            font-size: var(--fs-hero-sub) !important;
            font-weight: var(--fw-hero-sub) !important;
            color: var(--primary-text) !important;
            margin: 0 0 14px 0 !important;
            padding: 0 !important;
            letter-spacing: var(--ls-hero-sub) !important;
            line-height: var(--lh-hero-sub) !important;
            text-align: left !important;
        }}

        .saas-hero-subtitle a,
        .saas-hero-subtitle [data-testid="stHeaderActionElements"],
        .saas-hero-subtitle svg {{
            display: none !important;
            visibility: hidden !important;
            pointer-events: none !important;
            width: 0 !important;
            height: 0 !important;
            margin: 0 !important;
            padding: 0 !important;
        }}

        .saas-hero-desc {{
            font-size: var(--fs-body) !important;
            font-weight: 400 !important;
            color: var(--secondary-text) !important;
            max-width: 100% !important;
            line-height: var(--lh-body) !important;
            margin: 0 !important;
            padding: 0 !important;
            text-align: left !important;
            white-space: normal !important;
            text-wrap: normal !important;
        }}

        /* 6. Feature Card Grid Alignment */
        div[data-testid="stHorizontalBlock"]:has([data-testid*="saas-feature-card-"]),
        div[data-testid="stHorizontalBlock"]:has([class*="saas-feature-card-"]) {{
            gap: 18px !important;
            align-items: stretch !important;
            margin-bottom: 36px !important;
        }}

        div[data-testid="stHorizontalBlock"]:has([data-testid*="saas-feature-card-"]) > div[data-testid="stColumn"],
        div[data-testid="stHorizontalBlock"]:has([class*="saas-feature-card-"]) > div[data-testid="stColumn"] {{
            display: flex !important;
            flex-direction: column !important;
        }}

        div[data-testid="stColumn"]:has([class*="st-key-saas-feature-card-"]) > div[data-testid="stVerticalBlock"],
        div[data-testid="stColumn"]:has([class*="st-key-saas-feature-card-"]) > div[data-testid="stVerticalBlock"] > div,
        [data-testid*="st-key-saas-feature-card-"],
        [class*="st-key-saas-feature-card-"],
        [data-testid*="saas-feature-card-"],
        [class*="saas-feature-card-"] {{
            height: 100% !important;
            display: flex !important;
            flex-direction: column !important;
            flex: 1 1 100% !important;
            box-sizing: border-box !important;
        }}

        [data-testid*="saas-feature-card-"] > [data-testid="stVerticalBlockBorderWrapper"],
        [class*="saas-feature-card-"] > [data-testid="stVerticalBlockBorderWrapper"] {{
            height: 100% !important;
            display: flex !important;
            flex-direction: column !important;
            background-color: var(--card-bg) !important;
            border: 1px solid var(--border-color) !important;
            border-radius: 14px !important;
            padding: 0 !important;
            box-shadow: var(--shadow-card-hover) !important;
            transition: transform 0.18s ease, border-color 0.18s ease, box-shadow 0.18s ease !important;
        }}

        [data-testid*="saas-feature-card-"] > [data-testid="stVerticalBlockBorderWrapper"]:hover,
        [class*="saas-feature-card-"] > [data-testid="stVerticalBlockBorderWrapper"]:hover {{
            transform: translateY(-2px) !important;
            border-color: var(--accent-color) !important;
            box-shadow: var(--shadow-card-hover) !important;
        }}

        [data-testid="stVerticalBlock"][class*="st-key-saas-feature-card-"],
        [data-testid*="saas-feature-card-"] [data-testid="stVerticalBlock"],
        [class*="saas-feature-card-"] [data-testid="stVerticalBlock"] {{
            height: 100% !important;
            display: flex !important;
            flex-direction: column !important;
            justify-content: space-between !important;
            padding: 22px 20px 20px 20px !important;
            box-sizing: border-box !important;
        }}

        .feature-icon-badge {{
            width: 44px !important;
            height: 44px !important;
            min-width: 44px !important;
            min-height: 44px !important;
            max-width: 44px !important;
            max-height: 44px !important;
            border-radius: 10px !important;
            background: var(--badge-bg) !important;
            border: 1px solid var(--badge-border) !important;
            display: flex !important;
            align-items: center !important;
            justify-content: center !important;
            color: var(--accent-purple) !important;
            margin-bottom: 14px !important;
            flex-shrink: 0 !important;
            overflow: hidden !important;
        }}

        .badge-svg, svg.badge-svg, .feature-icon-badge svg {{
            width: 22px !important;
            height: 22px !important;
            min-width: 22px !important;
            min-height: 22px !important;
            max-width: 22px !important;
            max-height: 22px !important;
            color: var(--accent-purple) !important;
            flex-shrink: 0 !important;
        }}

        .feature-card-title {{
            font-size: var(--fs-card-title) !important;
            font-weight: var(--fw-card-title) !important;
            color: var(--primary-text) !important;
            margin-bottom: 8px !important;
            letter-spacing: var(--ls-card-title) !important;
            line-height: var(--lh-card-title) !important;
            min-height: 24px !important;
        }}

        .feature-card-desc {{
            font-size: var(--fs-card-desc) !important;
            color: var(--secondary-text) !important;
            line-height: var(--lh-card-desc) !important;
            margin-bottom: 18px !important;
            min-height: 44px !important;
        }}

        /* Push Feature & Navigation Card Buttons to Bottom — Unified Card Button Style */
        .stApp :is(
            [data-testid*="st-key-saas-feature-card-"],
            [class*="st-key-saas-feature-card-"],
            [data-testid*="st-key-analyze_card_"],
            [class*="st-key-analyze_card_"]
        ) [data-testid="stElementContainer"]:has(div[data-testid="stButton"]),
        .stApp :is(
            [data-testid*="st-key-saas-feature-card-"],
            [class*="st-key-saas-feature-card-"],
            [data-testid*="st-key-analyze_card_"],
            [class*="st-key-analyze_card_"]
        ) div[data-testid="stButton"] {{
            margin-top: auto !important;
            width: 100% !important;
        }}

        .stApp :is(
            [data-testid*="st-key-saas-feature-card-"],
            [class*="st-key-saas-feature-card-"],
            [data-testid*="st-key-analyze_card_"],
            [class*="st-key-analyze_card_"]
        ) div[data-testid="stButton"] > button,
        .stApp :is(
            [data-testid*="st-key-saas-feature-card-"],
            [class*="st-key-saas-feature-card-"],
            [data-testid*="st-key-analyze_card_"],
            [class*="st-key-analyze_card_"]
        ) div[data-testid="stButton"] > button:focus:not(:focus-visible):not(:hover) {{
            height: auto !important;
            min-height: 44px !important;
            width: 100% !important;
            font-size: var(--fs-btn) !important;
            font-weight: var(--fw-btn) !important;
            background-color: var(--card-bg) !important;
            background: var(--card-bg) !important;
            border: 1px solid var(--border-color) !important;
            color: var(--primary-text) !important;
            border-radius: var(--radius-btn) !important;
            padding: 8px 16px !important;
            box-shadow: none !important;
            transform: none !important;
            transition: all 0.18s ease !important;
        }}

        .stApp :is(
            [data-testid*="st-key-saas-feature-card-"],
            [class*="st-key-saas-feature-card-"],
            [data-testid*="st-key-analyze_card_"],
            [class*="st-key-analyze_card_"]
        ) div[data-testid="stButton"] > button:is(:hover, :focus-visible) {{
            background-color: var(--btn-hover-bg, var(--card-hover-bg)) !important;
            background: var(--btn-hover-bg, var(--card-hover-bg)) !important;
            border-color: var(--accent-color) !important;
            color: var(--primary-text) !important;
            transform: none !important;
            box-shadow: none !important;
        }}

        /* 7. Model Information Panel - Precision 3-Column CSS Grid */
        .model-info-panel {{
            display: grid !important;
            grid-template-columns: 1fr 1fr 1fr !important;
            align-items: center !important;
            width: 100% !important;
            height: 78px !important;
            min-height: 78px !important;
            max-height: 80px !important;
            background-color: var(--model-panel-bg) !important;
            border: 1px solid var(--border-color) !important;
            border-radius: 12px !important;
            box-sizing: border-box !important;
            margin: 0 0 36px 0 !important;
            padding: 0 !important;
        }}

        .model-info-section {{
            display: flex !important;
            align-items: center !important;
            justify-content: flex-start !important;
            gap: 16px !important;
            padding: 0 28px !important;
            box-sizing: border-box !important;
            height: 100% !important;
            min-width: 0 !important;
            position: relative !important;
        }}

        .model-info-section:not(:last-child)::after {{
            content: "" !important;
            position: absolute !important;
            right: 0 !important;
            top: 50% !important;
            transform: translateY(-50%) !important;
            width: 1px !important;
            height: 38px !important;
            background-color: var(--border-color) !important;
        }}

        .model-info-icon-badge {{
            width: 44px !important;
            height: 44px !important;
            min-width: 44px !important;
            min-height: 44px !important;
            max-width: 44px !important;
            max-height: 44px !important;
            border-radius: 10px !important;
            background: var(--badge-bg) !important;
            border: 1px solid var(--badge-border) !important;
            display: flex !important;
            align-items: center !important;
            justify-content: center !important;
            color: var(--accent-purple) !important;
            flex-shrink: 0 !important;
            box-sizing: border-box !important;
            overflow: hidden !important;
        }}

        .model-info-svg, svg.model-info-svg, .model-info-icon-badge svg {{
            width: 22px !important;
            height: 22px !important;
            min-width: 22px !important;
            min-height: 22px !important;
            max-width: 22px !important;
            max-height: 22px !important;
            stroke: var(--accent-purple) !important;
            stroke-width: 2 !important;
            flex-shrink: 0 !important;
        }}

        .model-info-text {{
            display: flex !important;
            flex-direction: column !important;
            justify-content: center !important;
            align-items: flex-start !important;
            min-width: 0 !important;
            text-align: left !important;
        }}

        .model-info-label {{
            font-size: var(--fs-strip-label) !important;
            font-weight: var(--fw-strip-label) !important;
            color: var(--muted-text) !important;
            margin: 0 0 3px 0 !important;
            line-height: 1.2 !important;
            letter-spacing: normal !important;
            white-space: nowrap !important;
        }}

        .model-info-value {{
            font-size: var(--fs-strip-value) !important;
            font-weight: var(--fw-strip-value) !important;
            color: var(--primary-text) !important;
            margin: 0 !important;
            line-height: 1.2 !important;
            letter-spacing: -0.01em !important;
            white-space: nowrap !important;
        }}

        .model-info-sep {{
            display: none !important;
        }}

        @media (max-width: 860px) {{
            .model-info-panel {{
                grid-template-columns: 1fr !important;
                height: auto !important;
                max-height: none !important;
                padding: 16px !important;
                gap: 12px !important;
            }}
            .model-info-sep {{
                display: none !important;
            }}
            .model-info-section {{
                padding: 6px 4px !important;
            }}
        }}

        /* 8. How It Works Section Alignment */
        .how-it-works-title-wrap {{
            display: flex !important;
            align-items: center !important;
            gap: 10px !important;
            margin: 0 0 16px 0 !important;
        }}

        .purple-bar {{
            width: 4px !important;
            height: 20px !important;
            background: var(--accent-color) !important;
            border-radius: 2px !important;
            display: inline-block !important;
        }}

        .how-it-works-heading {{
            font-size: var(--fs-how-heading) !important;
            font-weight: var(--fw-how-heading) !important;
            color: var(--primary-text) !important;
            margin: 0 !important;
            letter-spacing: var(--ls-how-heading) !important;
        }}

        .how-it-works-container {{
            display: flex !important;
            align-items: center !important;
            justify-content: space-between !important;
            gap: 10px !important;
            margin-bottom: 32px !important;
            width: 100% !important;
        }}

        .step-card {{
            display: flex !important;
            align-items: center !important;
            gap: 12px !important;
            background: var(--card-bg) !important;
            border: 1px solid var(--border-color) !important;
            border-radius: 14px !important;
            padding: 10px 14px !important;
            flex: 1 1 0 !important;
            min-width: 0 !important;
            height: 60px !important;
            min-height: 60px !important;
            max-height: 60px !important;
            box-sizing: border-box !important;
            transition: border-color 0.18s ease !important;
        }}

        .step-card:hover {{
            border-color: var(--accent-color) !important;
        }}

        .step-num-badge {{
            width: 26px !important;
            height: 26px !important;
            min-width: 26px !important;
            min-height: 26px !important;
            border-radius: 50% !important;
            background: var(--accent-color) !important;
            color: #ffffff !important;
            font-size: 13px !important;
            font-weight: 750 !important;
            display: flex !important;
            align-items: center !important;
            justify-content: center !important;
            flex-shrink: 0 !important;
        }}

        .step-icon {{
            width: 22px !important;
            height: 22px !important;
            min-width: 22px !important;
            min-height: 22px !important;
            color: var(--accent-purple) !important;
            display: flex !important;
            align-items: center !important;
            justify-content: center !important;
            flex-shrink: 0 !important;
        }}

        .step-svg, svg.step-svg, .step-icon svg {{
            width: 18px !important;
            height: 18px !important;
            min-width: 18px !important;
            min-height: 18px !important;
            max-width: 18px !important;
            max-height: 18px !important;
            color: var(--accent-purple) !important;
            flex-shrink: 0 !important;
        }}

        .step-text {{
            font-size: var(--fs-step-text) !important;
            font-weight: var(--fw-step-text) !important;
            color: var(--primary-text) !important;
            line-height: var(--lh-step-text) !important;
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: clip !important;
            display: flex !important;
            align-items: center !important;
            flex: 1 1 auto !important;
            word-break: normal !important;
        }}

        .step-arrow {{
            color: var(--accent-color) !important;
            font-size: 18px !important;
            font-weight: 700 !important;
            flex-shrink: 0 !important;
            padding: 0 !important;
            line-height: 1 !important;
            display: flex !important;
            align-items: center !important;
            justify-content: center !important;
            width: 18px !important;
            height: 60px !important;
        }}

        /* 9. General Buttons (Strict Color Separation) */
        button[data-testid="baseButton-secondary"],
        button[data-testid="stBaseButton-secondary"],
        div[data-testid="stButton"] > button:not([kind="primary"]),
        .stButton > button:not([kind="primary"]) {{
            background-color: var(--card-bg) !important;
            background: var(--card-bg) !important;
            border: 1px solid var(--border-color) !important;
            border-radius: var(--radius-btn) !important;
            color: var(--primary-text) !important;
            font-size: var(--fs-btn) !important;
            font-weight: var(--fw-btn) !important;
            box-shadow: none !important;
            transition: all 0.18s ease !important;
        }}

        button[data-testid="baseButton-secondary"]:hover,
        button[data-testid="stBaseButton-secondary"]:hover,
        div[data-testid="stButton"] > button:not([kind="primary"]):hover,
        .stButton > button:not([kind="primary"]):hover {{
            background-color: var(--card-hover-bg) !important;
            background: var(--card-hover-bg) !important;
            border-color: var(--accent-color) !important;
            color: var(--primary-text) !important;
        }}

        button[data-testid="baseButton-primary"],
        button[data-testid="stBaseButton-primary"],
        div[data-testid="stButton"] > button[kind="primary"],
        .stButton > button[kind="primary"] {{
            background: linear-gradient(135deg, #7651e8 0%, #5a36d8 100%) !important;
            background-color: #7651e8 !important;
            border: 1px solid #9b78ff !important;
            border-radius: var(--radius-btn) !important;
            color: #ffffff !important;
            font-size: var(--fs-btn) !important;
            font-weight: 650 !important;
            box-shadow: 0 4px 16px rgba(118, 81, 232, 0.35) !important;
            transition: all 0.18s ease !important;
        }}

        button[data-testid="baseButton-primary"]:hover,
        button[data-testid="stBaseButton-primary"]:hover,
        div[data-testid="stButton"] > button[kind="primary"]:hover,
        .stButton > button[kind="primary"]:hover {{
            background: linear-gradient(135deg, #8764f2 0%, #6842e4 100%) !important;
            border-color: #b399ff !important;
            box-shadow: 0 6px 20px rgba(118, 81, 232, 0.5) !important;
            transform: translateY(-1px) !important;
            color: #ffffff !important;
        }}

        /* 10. Global Containers, Cards, Inputs, Tables across all pages */
        [data-testid="stVerticalBlockBorderWrapper"] {{
            background-color: var(--card-bg) !important;
            border: 1px solid var(--border-color) !important;
            border-radius: var(--radius-card-sm) !important;
        }}

        .result-card, .analysis-summary-card {{
            background: var(--card-bg) !important;
            border: 1px solid var(--border-color) !important;
            border-radius: var(--radius-card-sm) !important;
            padding: 22px !important;
            margin-bottom: 18px !important;
        }}

        .main-title, h1 {{
            font-size: var(--fs-h1) !important;
            font-weight: 800 !important;
            color: var(--primary-text) !important;
            margin-bottom: 8px !important;
        }}

        .section-title, h2 {{
            font-size: var(--fs-h2) !important;
            font-weight: 750 !important;
            color: var(--primary-text) !important;
            margin-bottom: 12px !important;
        }}

        h3 {{
            font-size: var(--fs-h3) !important;
            font-weight: 700 !important;
            color: var(--primary-text) !important;
        }}

        .subtitle {{
            color: var(--secondary-text) !important;
            font-size: 16px !important;
            line-height: 1.5 !important;
            margin-bottom: 22px !important;
        }}

        .metric-label {{
            color: var(--muted-text) !important;
            font-size: 14px !important;
            font-weight: 500 !important;
        }}

        .metric-value {{
            color: var(--primary-text) !important;
            font-size: 24px !important;
            font-weight: 750 !important;
        }}

        [data-testid="stAppViewContainer"] [data-baseweb="input"],
        [data-testid="stAppViewContainer"] [data-baseweb="input"] input,
        [data-testid="stAppViewContainer"] [data-baseweb="textarea"] textarea,
        [data-testid="stAppViewContainer"] [data-testid="stNumberInput"] input,
        [data-testid="stAppViewContainer"] [data-testid="stTextInput"] input,
        [data-testid="stAppViewContainer"] [data-baseweb="select"] > div {{
            background-color: var(--input-bg) !important;
            background: var(--input-bg) !important;
            border-color: var(--border-color) !important;
            color: var(--primary-text) !important;
            border-radius: 8px !important;
            font-size: 14.5px !important;
        }}

        [data-testid="stAppViewContainer"] [data-baseweb="input"] input:focus,
        [data-testid="stAppViewContainer"] [data-baseweb="textarea"] textarea:focus,
        [data-testid="stAppViewContainer"] [data-baseweb="select"] > div:focus-within {{
            border-color: var(--accent-color) !important;
            box-shadow: 0 0 0 1px var(--accent-color) !important;
        }}

        [data-testid="stAppViewContainer"] [data-testid="stFileUploader"] [data-testid="stFileUploaderDropzone"],
        [data-testid="stFileUploaderDropzone"] {{
            background-color: var(--card-bg) !important;
            background: var(--card-bg) !important;
            border: 1px dashed var(--border-color) !important;
            border-radius: 12px !important;
            color: var(--primary-text) !important;
            padding: 24px 18px !important;
        }}

        [data-testid="stFileUploader"] [data-testid="stFileUploaderDropzone"] :not(button):not(button *),
        [data-testid="stFileUploaderDropzone"] :not(button):not(button *) {{
            color: var(--secondary-text) !important;
        }}

        [data-testid="stFileUploader"] [data-testid="stFileUploaderDropzone"] :is(button[data-testid="stBaseButton-secondary"], button[kind="secondary"], button):not([data-testid="stBaseButton-minimal"]):not([data-testid="stBaseButton-borderlessIcon"]):not([aria-label="Add files"]):not([aria-label*="Remove"]):not([aria-label*="Delete"]),
        [data-testid="stFileUploaderDropzone"] :is(button[data-testid="stBaseButton-secondary"], button[kind="secondary"], button):not([data-testid="stBaseButton-minimal"]):not([data-testid="stBaseButton-borderlessIcon"]):not([aria-label="Add files"]):not([aria-label*="Remove"]):not([aria-label*="Delete"]) {{
            display: inline-flex !important;
            align-items: center !important;
            justify-content: center !important;
            gap: 8px !important;
            padding: 8px 16px !important;
            height: 40px !important;
            min-height: 40px !important;
            border-radius: 10px !important;
            background: var(--accent-color) !important;
            background-color: var(--accent-color) !important;
            border: 1px solid var(--accent-purple) !important;
            color: #ffffff !important;
            -webkit-text-fill-color: #ffffff !important;
            opacity: 1 !important;
            font-size: 14.5px !important;
            font-weight: 600 !important;
            line-height: 1.2 !important;
            box-sizing: border-box !important;
            text-align: center !important;
        }}

        [data-testid="stFileUploaderDropzone"] :is(button[data-testid="stBaseButton-secondary"], button[kind="secondary"], button):not([data-testid="stBaseButton-minimal"]):not([data-testid="stBaseButton-borderlessIcon"]):not([aria-label="Add files"]):not([aria-label*="Remove"]):not([aria-label*="Delete"]):hover:not(:disabled) {{
            background: var(--accent-purple) !important;
            background-color: var(--accent-purple) !important;
            border-color: var(--accent-purple) !important;
            color: #ffffff !important;
            -webkit-text-fill-color: #ffffff !important;
            opacity: 1 !important;
        }}

        [data-testid="stFileUploader"] [data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"] > div,
        [data-testid="stFileUploader"] [data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"] > div > span,
        [data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"] > div,
        [data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"] > div > span {{
            display: inline-flex !important;
            align-items: center !important;
            justify-content: center !important;
            gap: 8px !important;
            margin: 0 !important;
            padding: 0 !important;
            width: auto !important;
            line-height: 1.2 !important;
        }}

        [data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"]:not(:disabled),
        [data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"]:not(:disabled) *,
        [data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"]:not(:disabled) [data-testid="stIconMaterial"],
        [data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"]:not(:disabled) svg,
        [data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"]:not(:disabled) svg *,
        [data-testid="stFileUploaderDropzone"] button[kind="secondary"]:not(:disabled),
        [data-testid="stFileUploaderDropzone"] button[kind="secondary"]:not(:disabled) * {{
            color: #ffffff !important;
            -webkit-text-fill-color: #ffffff !important;
            fill: currentColor !important;
            opacity: 1 !important;
        }}

        [data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"]:not(:disabled) svg[fill="none"],
        [data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"]:not(:disabled) svg[fill="none"] * {{
            fill: none !important;
            stroke: currentColor !important;
        }}

        [data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"] span:has(> [data-testid="stIconMaterial"]),
        [data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"] [data-testid="stIconMaterial"],
        [data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"] svg {{
            display: inline-flex !important;
            align-items: center !important;
            justify-content: center !important;
            visibility: visible !important;
            opacity: 1 !important;
            flex-shrink: 0 !important;
            width: 16px !important;
            height: 16px !important;
            font-size: 16px !important;
            line-height: 1 !important;
            margin: 0 !important;
        }}

        [data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"] [data-testid="stMarkdownContainer"],
        [data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"] [data-testid="stMarkdownContainer"] p {{
            display: inline-flex !important;
            align-items: center !important;
            justify-content: center !important;
            color: #ffffff !important;
            -webkit-text-fill-color: #ffffff !important;
            opacity: 1 !important;
            font-size: 14.5px !important;
            font-weight: 600 !important;
            line-height: 1.2 !important;
            margin: 0 !important;
            padding: 0 !important;
        }}

        [data-testid="stAppViewContainer"] [data-testid="stCameraInput"] {{
            background: var(--card-bg) !important;
            border: 1px solid var(--border-color) !important;
            border-radius: 12px !important;
            color: var(--primary-text) !important;
        }}

        .history-table-wrap {{ overflow-x: auto; width: 100%; }}
        .history-table {{
            width: 100%;
            border-collapse: collapse;
            color: var(--primary-text) !important;
            background: var(--table-row-bg) !important;
            font-size: 13.5px;
            border: 1px solid var(--border-color);
        }}
        .history-table th {{
            background: var(--table-header-bg) !important;
            color: var(--primary-text) !important;
            font-weight: 700;
            text-align: left;
            padding: 12px 10px;
            border: 1px solid var(--border-color);
            white-space: nowrap;
        }}
        .history-table td {{
            background: var(--table-row-bg) !important;
            color: var(--primary-text) !important;
            padding: 10px 10px;
            border: 1px solid var(--border-color);
            white-space: nowrap;
        }}

        [data-testid="stDataFrame"], [data-testid="stTable"] {{
            border: 1px solid var(--border-color) !important;
            border-radius: 12px !important;
            background: var(--card-bg) !important;
        }}

        [data-testid="stTabs"] [role="tablist"] {{
            gap: 6px;
            border-bottom: 1px solid var(--border-color) !important;
            margin-bottom: 16px;
        }}
        [data-testid="stTabs"] [role="tab"] {{
            color: var(--secondary-text) !important;
            background: var(--card-bg) !important;
            border: 1px solid var(--border-color) !important;
            border-bottom: none !important;
            border-radius: 8px 8px 0 0 !important;
            padding: 8px 18px !important;
            font-size: 14.5px !important;
            font-weight: 500 !important;
        }}
        [data-testid="stTabs"] [role="tab"]:hover {{
            background: var(--card-hover-bg) !important;
            color: var(--primary-text) !important;
        }}
        [data-testid="stTabs"] [role="tab"][aria-selected="true"] {{
            background: var(--badge-bg) !important;
            color: var(--accent-purple) !important;
            border-top: 2px solid var(--accent-color) !important;
            font-weight: 600 !important;
        }}
        [data-testid="stTabs"] [role="tab"][aria-selected="true"] * {{
            color: var(--accent-purple) !important;
        }}

        [data-testid="stMetric"] {{
            background-color: var(--card-bg) !important;
            border: 1px solid var(--border-color) !important;
            border-radius: 12px !important;
            padding: 14px 18px !important;
        }}
        [data-testid="stMetricLabel"] {{
            color: var(--muted-text) !important;
            font-size: 13.5px !important;
            font-weight: 500 !important;
        }}
        [data-testid="stMetricValue"] {{
            color: var(--primary-text) !important;
            font-size: 24px !important;
            font-weight: 750 !important;
        }}

        [data-testid="stAppViewContainer"] [data-testid="stAlert"],
        [data-testid="stAppViewContainer"] [data-testid="stAlertContainer"] {{
            background-color: rgba(139, 92, 246, 0.10) !important;
            border: 1px solid rgba(139, 92, 246, 0.30) !important;
            border-radius: 12px !important;
            color: var(--primary-text) !important;
        }}
        [data-testid="stAppViewContainer"] [data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]),
        [data-testid="stAppViewContainer"] [data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) {{
            background-color: rgba(139, 92, 246, 0.12) !important;
            border: 1px solid rgba(139, 92, 246, 0.36) !important;
            color: var(--primary-text) !important;
        }}
        [data-testid="stAppViewContainer"] [data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]),
        [data-testid="stAppViewContainer"] [data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) {{
            background-color: rgba(16, 185, 129, 0.12) !important;
            border: 1px solid rgba(16, 185, 129, 0.36) !important;
            color: var(--primary-text) !important;
        }}
        [data-testid="stAppViewContainer"] [data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]),
        [data-testid="stAppViewContainer"] [data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) {{
            background-color: rgba(245, 158, 11, 0.11) !important;
            border: 1px solid rgba(245, 158, 11, 0.36) !important;
            color: var(--primary-text) !important;
        }}
        [data-testid="stAppViewContainer"] [data-testid="stAlert"]:has([data-testid="stAlertContentError"]),
        [data-testid="stAppViewContainer"] [data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) {{
            background-color: rgba(239, 68, 68, 0.12) !important;
            border: 1px solid rgba(239, 68, 68, 0.36) !important;
            color: var(--primary-text) !important;
        }}
        [data-testid="stAppViewContainer"] [data-testid="stAlert"] *,
        [data-testid="stAppViewContainer"] [data-testid="stAlertContainer"] * {{
            color: var(--primary-text) !important;
        }}
        [data-testid="stAppViewContainer"] .stCaption,
        [data-testid="stAppViewContainer"] [data-testid="stCaptionContainer"] p {{
            color: var(--muted-text) !important;
            font-size: 12.5px !important;
            line-height: 1.45 !important;
        }}
        [data-testid="stDataFrame"] [role="columnheader"],
        [data-testid="stDataFrame"] th {{
            font-size: 12.5px !important;
            min-height: 36px !important;
        }}
        #vg-tooltip-element.vg-tooltip {{
            border-radius: 10px !important;
            padding: 8px 12px !important;
            font-family: 'Inter', system-ui, sans-serif !important;
            font-size: 12.5px !important;
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35) !important;
            border: 1px solid var(--border-subtle) !important;
        }}
        .stApp[data-theme="dark"] ~ #vg-tooltip-element.vg-tooltip,
        [data-theme="dark"] #vg-tooltip-element.vg-tooltip {{
            background: #181828 !important;
            color: #ECECF6 !important;
            border-color: #34345A !important;
        }}
        .stApp[data-theme="light"] ~ #vg-tooltip-element.vg-tooltip,
        [data-theme="light"] #vg-tooltip-element.vg-tooltip {{
            background: #FFFFFF !important;
            color: #0F172A !important;
            border-color: #CBD5E1 !important;
        }}

        /* Shared Empty / Status Cards (Analyze Group, Live Camera, Emotion) */
        .live-empty-results-card {{
            background: #14141F !important;
            border: 1px dashed #34345A !important;
            border-radius: 16px !important;
            padding: 24px 18px !important;
            text-align: center !important;
            display: flex !important;
            flex-direction: column !important;
            align-items: center !important;
            justify-content: center !important;
            box-sizing: border-box !important;
            width: 100% !important;
            min-height: 220px !important;
        }}
        .empty-icon-circle {{
            width: 56px !important;
            height: 56px !important;
            border-radius: 50% !important;
            background: rgba(106, 89, 230, 0.15) !important;
            border: 1px solid rgba(139, 124, 246, 0.30) !important;
            display: flex !important;
            align-items: center !important;
            justify-content: center !important;
            margin-bottom: 14px !important;
        }}
        .empty-icon-circle.error-circle {{
            background: rgba(239, 68, 68, 0.15) !important;
            border-color: rgba(239, 68, 68, 0.30) !important;
        }}
        .empty-results-title {{
            font-family: 'Space Grotesk', sans-serif !important;
            font-size: 16px !important;
            font-weight: 650 !important;
            color: #ECECF6 !important;
            margin-bottom: 6px !important;
        }}
        .empty-results-desc {{
            font-size: 13.5px !important;
            color: #A9A9C6 !important;
            line-height: 1.5 !important;
            max-width: 320px !important;
        }}
        .live-empty-results-card.analysing-card {{
            border: 1px solid rgba(139, 124, 246, 0.45) !important;
        }}
        .live-empty-results-card.camera-unavailable-card {{
            border: 1px solid rgba(239, 68, 68, 0.45) !important;
        }}
        .stApp[data-theme="light"] .live-empty-results-card,
        [data-theme="light"] .live-empty-results-card {{
            background: #FFFFFF !important;
            border-color: #CBD5E1 !important;
            color: #0F172A !important;
        }}
        .stApp[data-theme="light"] .empty-icon-circle,
        [data-theme="light"] .empty-icon-circle {{
            background: #F5F3FF !important;
            border-color: rgba(124, 58, 237, 0.25) !important;
        }}
        .stApp[data-theme="light"] .empty-results-title,
        [data-theme="light"] .empty-results-title {{
            color: #0F172A !important;
        }}
        .stApp[data-theme="light"] .empty-results-desc,
        [data-theme="light"] .empty-results-desc {{
            color: #475569 !important;
        }}

        /* Keyboard Focus Ring & Accessibility (A7) */
        button:focus-visible,
        a:focus-visible,
        summary:focus-visible,
        [role="tab"]:focus-visible,
        [role="button"]:focus-visible,
        input:focus-visible,
        select:focus-visible,
        [data-baseweb="select"] > div:focus-within {{
            outline: 2px solid #A78BFA !important;
            outline-offset: 2px !important;
        }}
        div[data-testid="stCheckbox"] label:has(input:focus-visible) {{
            outline: 2px solid #A78BFA !important;
            outline-offset: 3px !important;
            border-radius: 6px !important;
        }}

        /* Prevent duplicate camera capture clicks while analysing (F1/A3) */
        body:has(.av-processing-lock) [data-testid="stCameraInput"] button[data-testid="stCameraInputButton"] {{
            pointer-events: none !important;
            opacity: 0.60 !important;
            cursor: wait !important;
        }}

        /* Upload Component One-Row Alignment & Tooltip Support (A6) */
        [data-testid="stFileUploaderDropzone"]:has([data-testid="stFileChip"])::before,
        [data-testid="stFileUploaderDropzone"]:has([data-testid="stFileChip"]) span:has(button)::before,
        [data-testid="stFileUploaderDropzone"]:has([data-testid="stFileChip"]) [data-testid="stFileUploaderDropzoneInstructions"] {{
            display: none !important;
        }}
        [data-testid="stFileUploader"] [data-testid="stFileChips"] {{
            display: flex !important;
            flex-direction: row !important;
            flex-wrap: nowrap !important;
            align-items: center !important;
            justify-content: flex-start !important;
            gap: 10px !important;
            width: 100% !important;
            box-sizing: border-box !important;
        }}
        [data-testid="stFileUploader"] [data-testid="stFileChips"] > div:has([data-testid="stFileChip"]) {{
            flex: 1 1 auto !important;
            min-width: 0 !important;
        }}
        [data-testid="stFileUploader"] [data-testid="stFileUploaderFile"],
        [data-testid="stFileUploader"] [data-testid="stFileChip"] {{
            display: flex !important;
            flex-direction: row !important;
            flex-wrap: nowrap !important;
            align-items: center !important;
            justify-content: space-between !important;
            gap: 12px !important;
            padding: 10px 14px !important;
            min-height: 54px !important;
            width: 100% !important;
            box-sizing: border-box !important;
            border: 1px solid rgba(155, 120, 255, 0.35) !important;
            border-radius: 10px !important;
        }}
        [data-testid="stFileUploader"] [data-testid="stFileUploaderFileData"],
        [data-testid="stFileUploader"] [data-testid="stFileChip"] > div:nth-child(2) {{
            display: flex !important;
            flex-direction: row !important;
            align-items: center !important;
            justify-content: space-between !important;
            gap: 12px !important;
            min-width: 0 !important;
            flex: 1 1 auto !important;
            line-height: 1.3 !important;
        }}
        [data-testid="stFileUploader"] [data-testid="stFileUploaderFileName"],
        [data-testid="stFileUploader"] [data-testid="stFileChipName"] {{
            min-width: 0 !important;
            flex: 1 1 auto !important;
            overflow: hidden !important;
            text-overflow: ellipsis !important;
            white-space: nowrap !important;
        }}
        [data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] small,
        [data-testid="stFileUploader"] [data-testid="stFileChip"] > div:nth-child(2) > div:last-child {{
            flex-shrink: 0 !important;
            white-space: nowrap !important;
            color: var(--text-muted, var(--muted-text)) !important;
            font-size: 12.5px !important;
        }}
        [data-testid="stFileUploader"] [data-testid="stFileUploaderDeleteBtn"],
        [data-testid="stFileUploader"] [data-testid="stFileChipDeleteBtn"] {{
            flex-shrink: 0 !important;
            display: inline-flex !important;
            align-items: center !important;
            justify-content: center !important;
            align-self: center !important;
            width: 28px !important;
            height: 28px !important;
            margin: 0 !important;
            padding: 0 !important;
        }}
        [data-testid="stFileUploader"] [data-testid="stFileUploaderDeleteBtn"] button,
        [data-testid="stFileUploader"] [data-testid="stFileChipDeleteBtn"] button {{
            position: relative !important;
            width: 28px !important;
            height: 28px !important;
            min-width: 28px !important;
            min-height: 28px !important;
            padding: 0 !important;
            margin: 0 !important;
            border-radius: 999px !important;
            display: inline-flex !important;
            align-items: center !important;
            justify-content: center !important;
            background: #7C3AED !important;
            background-color: #7C3AED !important;
            border: 1px solid #6D28D9 !important;
            color: #FFFFFF !important;
            -webkit-text-fill-color: #FFFFFF !important;
            box-shadow: none !important;
            opacity: 1 !important;
            line-height: 1 !important;
        }}
        [data-testid="stFileUploader"] [data-testid="stFileUploaderDeleteBtn"] button:hover,
        [data-testid="stFileUploader"] [data-testid="stFileChipDeleteBtn"] button:hover {{
            background: #6D28D9 !important;
            background-color: #6D28D9 !important;
            border-color: #5B21B6 !important;
        }}
        [data-testid="stFileUploader"] [data-testid="stFileUploaderDeleteBtn"] button svg,
        [data-testid="stFileUploader"] [data-testid="stFileChipDeleteBtn"] button svg {{
            display: none !important;
        }}
        [data-testid="stFileUploader"] [data-testid="stFileUploaderDeleteBtn"] button::before,
        [data-testid="stFileUploader"] [data-testid="stFileChipDeleteBtn"] button::before {{
            content: "" !important;
            display: block !important;
            width: 12px !important;
            height: 12px !important;
            flex-shrink: 0 !important;
            background-color: #FFFFFF !important;
            -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2.75' stroke-linecap='round' stroke-linejoin='round'%3E%3Cline x1='18' y1='6' x2='6' y2='18'/%3E%3Cline x1='6' y1='6' x2='18' y2='18'/%3E%3C/svg%3E") !important;
            mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2.75' stroke-linecap='round' stroke-linejoin='round'%3E%3Cline x1='18' y1='6' x2='6' y2='18'/%3E%3Cline x1='6' y1='6' x2='18' y2='18'/%3E%3C/svg%3E") !important;
            -webkit-mask-size: contain !important;
            mask-size: contain !important;
            -webkit-mask-repeat: no-repeat !important;
            mask-repeat: no-repeat !important;
            -webkit-mask-position: center !important;
            mask-position: center !important;
        }}
        [data-testid="stFileUploader"] button[data-testid="stBaseButton-borderlessIcon"],
        [data-testid="stFileUploader"] button[aria-label="Add files"] {{
            flex: 0 0 auto !important;
            width: 38px !important;
            height: 38px !important;
            min-width: 38px !important;
            min-height: 38px !important;
            padding: 0 !important;
            margin: 0 !important;
            border-radius: 10px !important;
            display: inline-flex !important;
            align-items: center !important;
            justify-content: center !important;
            align-self: center !important;
            background: #7C3AED !important;
            background-color: #7C3AED !important;
            border: 1px solid #6D28D9 !important;
            color: #FFFFFF !important;
            -webkit-text-fill-color: #FFFFFF !important;
            box-shadow: 0 2px 6px rgba(109, 40, 217, 0.25) !important;
            opacity: 1 !important;
        }}
        [data-testid="stFileUploader"] button[data-testid="stBaseButton-borderlessIcon"]:hover,
        [data-testid="stFileUploader"] button[aria-label="Add files"]:hover {{
            background: #6D28D9 !important;
            background-color: #6D28D9 !important;
            border-color: #5B21B6 !important;
        }}
        [data-testid="stFileUploader"] button[data-testid="stBaseButton-borderlessIcon"] *,
        [data-testid="stFileUploader"] button[data-testid="stBaseButton-borderlessIcon"] [data-testid="stIconMaterial"],
        [data-testid="stFileUploader"] button[data-testid="stBaseButton-borderlessIcon"] svg,
        [data-testid="stFileUploader"] button[data-testid="stBaseButton-borderlessIcon"] svg *,
        [data-testid="stFileUploader"] button[aria-label="Add files"] *,
        [data-testid="stFileUploader"] button[aria-label="Add files"] [data-testid="stIconMaterial"],
        [data-testid="stFileUploader"] button[aria-label="Add files"] svg {{
            color: #FFFFFF !important;
            -webkit-text-fill-color: #FFFFFF !important;
            fill: currentColor !important;
            opacity: 1 !important;
            margin: 0 !important;
            display: inline-flex !important;
            align-items: center !important;
            justify-content: center !important;
            font-size: 20px !important;
            line-height: 1 !important;
        }}

        /* Explicit State Banner & Pill (A2) */
        .av-state-strip {{
            display: flex !important;
            align-items: center !important;
            justify-content: space-between !important;
            gap: 10px !important;
            padding: 10px 14px !important;
            border-radius: 12px !important;
            border: 1px solid var(--border-color) !important;
            background: var(--card-bg) !important;
            margin: 8px 0 12px 0 !important;
            box-sizing: border-box !important;
        }}
        .av-state-strip-label {{
            font-size: 13px !important;
            color: var(--secondary-text) !important;
            font-weight: 500 !important;
        }}
        .av-state-pill {{
            display: inline-flex !important;
            align-items: center !important;
            gap: 6px !important;
            padding: 3px 11px !important;
            border-radius: 999px !important;
            font-size: 12.5px !important;
            font-weight: 600 !important;
            white-space: nowrap !important;
            border: 1px solid rgba(139, 92, 246, 0.35) !important;
            background: rgba(139, 92, 246, 0.14) !important;
            color: #C4B5FD !important;
        }}
        .av-state-pill.tone-waiting {{ border-color: #34345A !important; background: #1A1A2C !important; color: #A9A9C6 !important; }}
        .av-state-pill.tone-uploaded {{ border-color: rgba(56, 189, 248, 0.40) !important; background: rgba(56, 189, 248, 0.12) !important; color: #7DD3FC !important; }}
        .av-state-pill.tone-working {{ border-color: rgba(139, 92, 246, 0.45) !important; background: rgba(139, 92, 246, 0.18) !important; color: #DDD6FE !important; }}
        .av-state-pill.tone-ready {{ border-color: rgba(16, 185, 129, 0.40) !important; background: rgba(16, 185, 129, 0.14) !important; color: #34D399 !important; }}
        .av-state-pill.tone-error {{ border-color: rgba(239, 68, 68, 0.45) !important; background: rgba(239, 68, 68, 0.15) !important; color: #FCA5A5 !important; }}
        .stApp[data-theme="light"] .av-state-pill.tone-waiting {{ background: #F1F5F9 !important; border-color: #CBD5E1 !important; color: #475569 !important; }}
        .stApp[data-theme="light"] .av-state-pill.tone-uploaded {{ background: #EFF6FF !important; border-color: #93C5FD !important; color: #1D4ED8 !important; }}
        .stApp[data-theme="light"] .av-state-pill.tone-working {{ background: #F5F3FF !important; border-color: #C4B5FD !important; color: #6D28D9 !important; }}
        .stApp[data-theme="light"] .av-state-pill.tone-ready {{ background: #ECFDF5 !important; border-color: #6EE7B7 !important; color: #047857 !important; }}
        .stApp[data-theme="light"] .av-state-pill.tone-error {{ background: #FEF2F2 !important; border-color: #FCA5A5 !important; color: #B91C1C !important; }}

        /* Global Skeleton Cards (A2/A3) */
        @keyframes av-shimmer {{
            0% {{ background-position: 200% 0; }}
            100% {{ background-position: -200% 0; }}
        }}
        .av-skel-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(min(100%, 280px), 1fr));
            gap: 14px;
            width: 100%;
            margin-top: 10px;
        }}
        .av-skel-card {{
            background: var(--card-bg, #14141F);
            border: 1px solid var(--border-color, #26263D);
            border-radius: 16px;
            padding: 18px;
            box-sizing: border-box;
            width: 100%;
        }}
        .av-skel {{
            border-radius: 8px;
            background: linear-gradient(90deg, #1E1E32 25%, #2D2D4C 50%, #1E1E32 75%);
            background-size: 200% 100%;
            animation: av-shimmer 1.4s ease-in-out infinite;
        }}
        .stApp[data-theme="light"] .av-skel {{
            background: linear-gradient(90deg, #E2E8F0 25%, #F1F5F9 50%, #E2E8F0 75%);
            background-size: 200% 100%;
        }}
        @media (prefers-reduced-motion: reduce) {{
            .av-skel {{
                animation: none !important;
                background-position: 0 0 !important;
            }}
        }}
        .av-skel-top {{ display: flex; flex-direction: column; gap: 10px; margin-bottom: 18px; }}
        .av-skel-pill {{ width: 130px; height: 14px; }}
        .av-skel-hero {{ width: 180px; height: 36px; border-radius: 10px; }}
        .av-skel-bars {{ display: flex; flex-direction: column; gap: 12px; }}
        .av-skel-bar-row {{ display: flex; align-items: center; gap: 12px; }}
        .av-skel-label {{ width: 72px; height: 12px; flex-shrink: 0; }}
        .av-skel-track {{ flex: 1 1 auto; height: 10px; }}
        .av-skel-pct {{ width: 42px; height: 12px; flex-shrink: 0; }}
        .av-skel-caption {{ margin-top: 14px; font-size: 12.5px; color: var(--muted-text, #A0A0C2); }}
        .av-skel-row {{ display: flex; align-items: center; gap: 14px; }}
        .av-skel-thumb {{ width: 76px; height: 76px; border-radius: 10px; flex-shrink: 0; }}
        .av-skel-avatar {{ width: 56px; height: 56px; border-radius: 50%; flex-shrink: 0; }}
        .av-skel-media {{ width: 100%; height: 220px; border-radius: 12px; margin-top: 14px; }}
        .av-skel-lines {{ flex: 1 1 auto; display: flex; flex-direction: column; gap: 10px; }}
        .av-skel-line-lg {{ width: 85%; height: 16px; }}
        .av-skel-line-md {{ width: 65%; height: 13px; }}
        .av-skel-line-sm {{ width: 45%; height: 12px; }}

        /* Export Download Button Alignment (A4/A5) */
        .st-key-single_export_row [data-testid="stDownloadButton"],
        .st-key-group_export_row [data-testid="stDownloadButton"],
        .st-key-single_export_row [data-testid="stDownloadButton"] button,
        .st-key-group_export_row [data-testid="stDownloadButton"] button {{
            width: 100% !important;
            min-height: 42px !important;
            white-space: nowrap !important;
        }}

        .section-title-image {{
            color: var(--accent-purple) !important;
            border-left: 4px solid var(--accent-color) !important;
            padding-left: 14px !important;
        }}

        /* 11. Live Camera Page Professional SaaS Layout */
        .camera-page-header {{
            margin-bottom: 20px !important;
            width: 100% !important;
        }}

        .camera-title-row {{
            display: flex !important;
            align-items: center !important;
            gap: 14px !important;
            margin-bottom: 8px !important;
        }}

        .camera-title-icon-badge {{
            width: 44px !important;
            height: 44px !important;
            min-width: 44px !important;
            min-height: 44px !important;
            max-width: 44px !important;
            max-height: 44px !important;
            border-radius: 12px !important;
            background: rgba(124, 58, 237, 0.18) !important;
            border: 1px solid rgba(167, 139, 250, 0.30) !important;
            display: flex !important;
            align-items: center !important;
            justify-content: center !important;
            flex-shrink: 0 !important;
        }}

        .camera-title-svg {{
            width: 22px !important;
            height: 22px !important;
            max-width: 22px !important;
            max-height: 22px !important;
            color: #A78BFA !important;
            display: block !important;
            flex-shrink: 0 !important;
        }}

        .camera-header-title {{
            font-size: 32px !important;
            font-weight: 800 !important;
            color: #FFFFFF !important;
            letter-spacing: -0.02em !important;
            margin: 0 !important;
            line-height: 1.2 !important;
        }}

        .camera-header-desc {{
            font-size: 14.5px !important;
            color: #A1A1AA !important;
            line-height: 1.55 !important;
            margin: 0 0 16px 0 !important;
            width: 100% !important;
            max-width: 100% !important;
        }}

        .camera-security-note {{
            display: flex !important;
            align-items: center !important;
            gap: 10px !important;
            padding: 12px 18px !important;
            border-radius: 12px !important;
            background: #18152B !important;
            border: 1px solid rgba(139, 92, 246, 0.22) !important;
            color: #C4B5FD !important;
            font-size: 13.5px !important;
            margin-bottom: 22px !important;
            width: 100% !important;
            box-sizing: border-box !important;
        }}

        .camera-security-note svg {{
            color: #A78BFA !important;
            flex-shrink: 0 !important;
        }}

        /* Live Camera Cards (Live Stream 2-Column SaaS Layout) */
        .stApp .st-key-live-camera-stream-card,
        .stApp .st-key-live-camera-controls-card {{
            width: 100% !important;
            max-width: 100% !important;
            height: 100% !important;
            min-height: 520px !important;
            display: flex !important;
            flex-direction: column !important;
            padding: 24px !important;
            box-sizing: border-box !important;
            background: #1A1730 !important;
            border: 1px solid #2B2745 !important;
            border-radius: 16px !important;
        }}

        .stApp [data-testid="stHorizontalBlock"]:has(.st-key-live-camera-stream-card) {{
            align-items: stretch !important;
        }}
        .stApp [data-testid="stHorizontalBlock"]:has(.st-key-live-camera-stream-card) > div {{
            display: flex !important;
            flex-direction: column !important;
        }}
        .stApp [data-testid="stHorizontalBlock"]:has(.st-key-live-camera-stream-card) > div > div {{
            flex: 1 1 auto !important;
            display: flex !important;
            flex-direction: column !important;
        }}

        .stApp .st-key-live-camera-snapshot-card {{
            width: 100% !important;
            max-width: 100% !important;
            padding: 20px 24px !important;
            box-sizing: border-box !important;
            background: #1A1730 !important;
            border: 1px solid #2B2745 !important;
            border-radius: 16px !important;
        }}

        .live-camera-card-header {{
            display: flex !important;
            align-items: center !important;
            gap: 10px !important;
            margin-bottom: 16px !important;
        }}

        .live-camera-card-title {{
            font-size: 16px !important;
            font-weight: 600 !important;
            color: #F5F5FA !important;
            line-height: 1.4 !important;
            margin: 0 !important;
        }}

        .live-card-header {{
            display: flex !important;
            align-items: center !important;
            gap: 10px !important;
            margin-bottom: 18px !important;
            min-width: 0 !important;
        }}

        .live-stream-header-row {{
            display: flex !important;
            align-items: center !important;
            justify-content: space-between !important;
            width: 100% !important;
            min-width: 0 !important;
        }}

        .live-stream-header-left {{
            display: flex !important;
            align-items: center !important;
            gap: 10px !important;
            min-width: 0 !important;
            flex: 1 1 auto !important;
        }}

        .live-stream-header-right {{
            display: flex !important;
            align-items: center !important;
            margin-left: auto !important;
            flex-shrink: 0 !important;
        }}

        .live-card-title {{
            font-size: 16px !important;
            font-weight: 600 !important;
            color: #F5F5FA !important;
            line-height: 1.4 !important;
            margin: 0 !important;
            white-space: nowrap !important;
        }}

        /* Status Pill */
        .live-status-pill {{
            display: inline-flex !important;
            align-items: center !important;
            gap: 7px !important;
            padding: 3px 12px !important;
            border-radius: 9999px !important;
            background: rgba(30, 35, 55, 0.7) !important;
            border: 1px solid rgba(255, 255, 255, 0.12) !important;
            font-size: 12px !important;
            font-weight: 500 !important;
        }}

        .live-status-pill.status-live {{
            background: rgba(16, 185, 129, 0.14) !important;
            border-color: rgba(16, 185, 129, 0.35) !important;
            color: #6EE7B7 !important;
        }}

        .live-status-pill.status-processing {{
            background: rgba(139, 92, 246, 0.14) !important;
            border-color: rgba(139, 92, 246, 0.35) !important;
            color: #C4B5FD !important;
        }}

        .live-status-pill.status-connecting,
        .live-status-pill.status-initializing,
        .live-status-pill.status-waiting {{
            background: rgba(245, 158, 11, 0.14) !important;
            border-color: rgba(245, 158, 11, 0.35) !important;
            color: #FCD34D !important;
        }}

        .live-status-pill.status-error {{
            background: rgba(239, 68, 68, 0.14) !important;
            border-color: rgba(239, 68, 68, 0.35) !important;
            color: #FCA5A5 !important;
        }}

        .live-status-pill.status-stopped,
        .live-status-pill.status-not-started {{
            background: rgba(148, 163, 184, 0.12) !important;
            border-color: rgba(148, 163, 184, 0.25) !important;
            color: #94A3B8 !important;
        }}

        .camera-metrics-bar {{
            display: flex !important;
            align-items: center !important;
            flex-wrap: wrap !important;
            gap: 8px !important;
            font-size: 13px !important;
            color: #94A3B8 !important;
            margin-bottom: 14px !important;
            min-height: 24px !important;
            line-height: 1.4 !important;
        }}

        .camera-metrics-bar strong {{
            color: #F5F5FA !important;
            font-weight: 600 !important;
        }}

        .camera-metrics-bar .metric-sep {{
            color: rgba(255, 255, 255, 0.2) !important;
        }}

        .live-status-pill .status-dot {{
            width: 7px !important;
            height: 7px !important;
            min-width: 7px !important;
            min-height: 7px !important;
            border-radius: 50% !important;
            display: inline-block !important;
        }}

        /* Framed Preview Tile with Corner Brackets */
        .live-preview-tile {{
            position: relative !important;
            width: 100% !important;
            height: 350px !important;
            min-height: 350px !important;
            background: radial-gradient(circle at center, #2A1F5E 0%, #1A1730 100%) !important;
            border: 1.5px solid #6C54F0 !important;
            border-radius: 16px !important;
            display: flex !important;
            align-items: center !important;
            justify-content: center !important;
            box-sizing: border-box !important;
            overflow: hidden !important;
        }}

        .corner-bracket {{
            position: absolute !important;
            width: 20px !important;
            height: 20px !important;
            pointer-events: none !important;
        }}

        .corner-bracket-tl {{
            top: 14px !important;
            left: 14px !important;
            border-top: 2.5px solid #8B5CF6 !important;
            border-left: 2.5px solid #8B5CF6 !important;
        }}

        .corner-bracket-tr {{
            top: 14px !important;
            right: 14px !important;
            border-top: 2.5px solid #8B5CF6 !important;
            border-right: 2.5px solid #8B5CF6 !important;
        }}

        .corner-bracket-bl {{
            bottom: 14px !important;
            left: 14px !important;
            border-bottom: 2.5px solid #8B5CF6 !important;
            border-left: 2.5px solid #8B5CF6 !important;
        }}

        .corner-bracket-br {{
            bottom: 14px !important;
            right: 14px !important;
            border-bottom: 2.5px solid #8B5CF6 !important;
            border-right: 2.5px solid #8B5CF6 !important;
        }}

        .preview-tile-center {{
            display: flex !important;
            flex-direction: column !important;
            align-items: center !important;
            text-align: center !important;
            padding: 20px !important;
        }}

        .preview-tile-icon {{
            width: 48px !important;
            height: 48px !important;
            color: #8B5CF6 !important;
            margin-bottom: 14px !important;
            stroke: #8B5CF6 !important;
        }}

        .preview-tile-title {{
            font-size: 18px !important;
            font-weight: 700 !important;
            color: #F5F5FA !important;
            margin-bottom: 6px !important;
            line-height: 1.3 !important;
        }}

        .preview-tile-hint {{
            font-size: 13.5px !important;
            color: #94A3B8 !important;
            line-height: 1.4 !important;
        }}

        .preview-tile-hint strong {{
            color: #F5F5FA !important;
            font-weight: 700 !important;
        }}

        /* Controls Card Styling */
        .controls-divider {{
            height: 1px !important;
            background: rgba(255, 255, 255, 0.08) !important;
            margin: 20px 0 !important;
        }}

        .live-stop-hint {{
            font-size: 12.5px !important;
            color: #94A3B8 !important;
            margin-top: 10px !important;
            text-align: center !important;
        }}

        /* Amber Warning Box */
        .camera-unavailable-alert {{
            display: none;
            background: rgba(245, 158, 11, 0.08) !important;
            border: 1px solid rgba(245, 158, 11, 0.3) !important;
            border-radius: 10px !important;
            padding: 14px 16px !important;
            margin-top: 16px !important;
            gap: 12px !important;
            align-items: flex-start !important;
            color: #FCD34D !important;
            font-size: 13px !important;
            line-height: 1.5 !important;
        }}

        .camera-unavailable-alert.is-visible {{
            display: flex !important;
        }}

        .camera-unavailable-alert .alert-warn-svg {{
            width: 20px !important;
            height: 20px !important;
            min-width: 20px !important;
            color: #F59E0B !important;
            margin-top: 2px !important;
            flex-shrink: 0 !important;
        }}

        /* Controls Buttons */
        .stApp .st-key-live_start_btn button {{
            height: 44px !important;
            min-height: 44px !important;
            background: #7651E8 !important;
            border: 1px solid #7651E8 !important;
            color: #FFFFFF !important;
            font-weight: 600 !important;
            font-size: 14px !important;
            border-radius: 10px !important;
            width: 100% !important;
        }}

        .stApp .st-key-live_start_btn button:hover {{
            background: #6425D9 !important;
            border-color: #6425D9 !important;
        }}

        .stApp .st-key-live_stop_btn button,
        .stApp .st-key-live_stop_btn [data-testid="baseButton-secondary"] {{
            height: 44px !important;
            min-height: 44px !important;
            background: rgba(239, 68, 68, 0.15) !important;
            border: 1px solid rgba(239, 68, 68, 0.6) !important;
            color: #FCA5A5 !important;
            font-weight: 600 !important;
            font-size: 14px !important;
            border-radius: 10px !important;
            width: 100% !important;
        }}

        .stApp .st-key-live_stop_btn button:hover,
        .stApp .st-key-live_stop_btn [data-testid="baseButton-secondary"]:hover {{
            background: rgba(239, 68, 68, 0.25) !important;
            border-color: rgba(239, 68, 68, 0.9) !important;
            color: #FECACA !important;
        }}

        /* Device Selector Widget inside Controls card */
        .device-select-container {{
            margin-top: 14px !important;
            padding: 12px 14px !important;
            background: #0B0D17 !important;
            border: 1px solid rgba(139, 92, 246, 0.35) !important;
            border-radius: 10px !important;
        }}

        .device-select-label {{
            display: block !important;
            font-size: 12px !important;
            font-weight: 600 !important;
            color: #A78BFA !important;
            margin-bottom: 6px !important;
            text-transform: uppercase !important;
            letter-spacing: 0.04em !important;
        }}

        .device-select-dropdown {{
            width: 100% !important;
            height: 38px !important;
            background: #161927 !important;
            color: #F5F5FA !important;
            border: 1px solid rgba(255, 255, 255, 0.15) !important;
            border-radius: 8px !important;
            padding: 0 10px !important;
            font-size: 13.5px !important;
            outline: none !important;
        }}

        .device-select-help {{
            font-size: 11.5px !important;
            color: #94A3B8 !important;
            margin-top: 6px !important;
        }}

        .stApp .st-key-live_stop_btn button:hover {{
            background: rgba(239, 68, 68, 0.25) !important;
            border-color: rgba(239, 68, 68, 0.8) !important;
        }}

        .stApp .st-key-live_select_device_btn button,
        .stApp .st-key-live_select_device_btn button[data-testid*="Button"],
        .stApp .st-key-live_select_device_btn div[data-testid="stButton"] > button {{
            height: 44px !important;
            min-height: 44px !important;
            background: transparent !important;
            border: 1px solid #5D5690 !important;
            color: #FFFFFF !important;
            font-weight: 500 !important;
            font-size: 14px !important;
            border-radius: 10px !important;
            width: 100% !important;
            transition: all 0.15s ease !important;
        }}

        .stApp .st-key-live_select_device_btn button:hover,
        .stApp .st-key-live_select_device_btn button[data-testid*="Button"]:hover,
        .stApp .st-key-live_select_device_btn div[data-testid="stButton"] > button:hover {{
            background: rgba(118, 81, 232, 0.12) !important;
            border-color: #7651E8 !important;
            color: #FFFFFF !important;
        }}

        /* Responsive stack for narrow screens */
        @media (max-width: 991px) {{
            .stApp [data-testid="stHorizontalBlock"]:has(.st-key-live-camera-stream-card) {{
                flex-direction: column !important;
                gap: 20px !important;
            }}
            .stApp [data-testid="stHorizontalBlock"]:has(.st-key-live-camera-stream-card) > div {{
                width: 100% !important;
                max-width: 100% !important;
                flex: 1 1 100% !important;
            }}
        }}

        /* Camera Input container & video (Snapshot fallback) */
        .stApp .st-key-live-camera-snapshot-card [data-testid="stCameraInput"] {{
            width: 100% !important;
            padding: 0 !important;
            background: transparent !important;
            border: none !important;
        }}

        .stApp .st-key-live-camera-snapshot-card [data-testid="stCameraInput"] div {{
            background: transparent !important;
        }}

        .stApp .st-key-live-camera-snapshot-card [data-testid="stCameraInput"] video,
        .stApp .st-key-live-camera-snapshot-card [data-testid="stCameraInput"] img {{
            display: block !important;
            width: 100% !important;
            max-width: 100% !important;
            aspect-ratio: 16/9 !important;
            height: auto !important;
            max-height: 48vh !important;
            object-fit: contain !important;
            margin: 0 auto !important;
            border-radius: 12px !important;
            border: 1px solid #2B2745 !important;
            background: #0C0B1C !important;
        }}

        .stApp .st-key-live-camera-snapshot-card [data-testid="stCameraInput"] button {{
            display: block !important;
            width: 100% !important;
            max-width: 220px !important;
            height: 44px !important;
            min-height: 44px !important;
            margin: 16px auto 0 auto !important;
            color: #FFFFFF !important;
            background: #6D4AE0 !important;
            border: 1px solid #6D4AE0 !important;
            border-radius: 10px !important;
            font-size: 14px !important;
            font-weight: 600 !important;
            cursor: pointer !important;
            transition: background 0.15s ease, border-color 0.15s ease, transform 0.1s ease !important;
        }}

        .stApp .st-key-live-camera-snapshot-card [data-testid="stCameraInput"] button:hover {{
            background: #7C5CE8 !important;
            border-color: #7C5CE8 !important;
        }}

        /* WebRTC Streamer container rules */
        .stApp .st-key-live-camera-stream-card .stElementContainer:has(iframe[title*="streamlit_webrtc"]) {{
            display: block !important;
            width: 100% !important;
            max-width: 100% !important;
            margin: 0 auto !important;
            box-sizing: border-box !important;
            background: transparent !important;
            border: none !important;
            border-radius: 16px !important;
            overflow: hidden !important;
        }}

        .stApp .st-key-live-camera-stream-card iframe[title*="streamlit_webrtc"] {{
            border-radius: 16px !important;
            border: 1.5px solid rgba(139, 92, 246, 0.45) !important;
            background: #0B0D17 !important;
            width: 100% !important;
            max-width: 100% !important;
            box-sizing: border-box !important;
        }}

        /* 10. Analyze Page Professional SaaS Layout */
        .analyze-page-header {{
            margin-bottom: 24px !important;
        }}

        .analyze-title-row {{
            display: flex !important;
            align-items: center !important;
            gap: 12px !important;
            margin-bottom: 8px !important;
        }}

        .analyze-title-icon-badge {{
            width: 38px !important;
            height: 38px !important;
            min-width: 38px !important;
            min-height: 38px !important;
            max-width: 38px !important;
            max-height: 38px !important;
            border-radius: 50% !important;
            background: rgba(118, 81, 232, 0.22) !important;
            border: 1px solid rgba(155, 120, 255, 0.40) !important;
            display: flex !important;
            align-items: center !important;
            justify-content: center !important;
            flex-shrink: 0 !important;
        }}

        .analyze-search-svg {{
            width: 18px !important;
            height: 18px !important;
            max-width: 18px !important;
            max-height: 18px !important;
            color: var(--accent-purple) !important;
            display: block !important;
            flex-shrink: 0 !important;
        }}

        .analyze-header-title {{
            font-size: 32px !important;
            font-weight: 800 !important;
            color: var(--primary-text) !important;
            letter-spacing: -0.02em !important;
            margin: 0 !important;
            line-height: 1.2 !important;
        }}

        .analyze-header-desc {{
            font-size: 14.5px !important;
            color: var(--secondary-text) !important;
            line-height: 1.55 !important;
            margin: 0 !important;
            max-width: 820px !important;
        }}

        /* Analyze Upload Card Container (Shared across SaaS, Single Person & Group Analysis) */
        [data-testid*="st-key-saas-upload-card"],
        [data-testid*="st-key-single-upload-card"],
        [data-testid*="st-key-group-upload-card"] {{
            background: var(--card-bg) !important;
            border: 1px solid var(--border-color) !important;
            border-radius: 16px !important;
            padding: 24px 28px !important;
            margin-bottom: 20px !important;
        }}

        .analyze-upload-card-header {{
            display: flex !important;
            align-items: center !important;
            gap: 10px !important;
            margin-bottom: 18px !important;
        }}

        .analyze-card-svg {{
            width: 20px !important;
            height: 20px !important;
            max-width: 20px !important;
            max-height: 20px !important;
            color: var(--accent-purple) !important;
            display: block !important;
            flex-shrink: 0 !important;
        }}

        .analyze-upload-card-title {{
            font-size: 17px !important;
            font-weight: 700 !important;
            color: var(--primary-text) !important;
        }}

        /* Dropzone Inner Container */
        [data-testid*="st-key-saas-upload-card"] [data-testid="stFileUploaderDropzone"],
        [data-testid*="st-key-single-upload-card"] [data-testid="stFileUploaderDropzone"],
        [data-testid*="st-key-group-upload-card"] [data-testid="stFileUploaderDropzone"] {{
            position: relative !important;
            display: flex !important;
            flex-direction: column !important;
            align-items: center !important;
            justify-content: center !important;
            border: 1.5px dashed rgba(155, 120, 255, 0.45) !important;
            border-radius: var(--radius-card-sm) !important;
            background: var(--dropzone-bg, rgba(11, 13, 23, 0.55)) !important;
            padding: 44px 20px 32px 20px !important;
            min-height: 270px !important;
            gap: 12px !important;
            cursor: pointer !important;
            transition: all 0.2s ease !important;
        }}

        [data-testid*="st-key-saas-upload-card"] [data-testid="stFileUploaderDropzone"]:hover,
        [data-testid*="st-key-single-upload-card"] [data-testid="stFileUploaderDropzone"]:hover,
        [data-testid*="st-key-group-upload-card"] [data-testid="stFileUploaderDropzone"]:hover {{
            border-color: #9B78FF !important;
            background: rgba(118, 81, 232, 0.06) !important;
        }}

        /* Large Centered Image Icon in Dropzone */
        [data-testid*="st-key-saas-upload-card"] [data-testid="stFileUploaderDropzone"]::before,
        [data-testid*="st-key-single-upload-card"] [data-testid="stFileUploaderDropzone"]::before,
        [data-testid*="st-key-group-upload-card"] [data-testid="stFileUploaderDropzone"]::before {{
            content: "" !important;
            display: block !important;
            width: 54px !important;
            height: 54px !important;
            background: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='54' height='54' viewBox='0 0 24 24' fill='none' stroke='%239B78FF' stroke-width='1.7' stroke-linecap='round' stroke-linejoin='round'%3E%3Crect width='18' height='18' x='3' y='3' rx='3'/%3E%3Ccircle cx='9' cy='9' r='2'/%3E%3Cpath d='m21 15-3.086-3.086a2 2 0 0 0-2.828 0L6 21'/%3E%3C/svg%3E") no-repeat center center !important;
            background-size: contain !important;
            order: 1 !important;
            margin-bottom: 2px !important;
        }}

        /* "Drag and drop your image here" heading */
        [data-testid*="st-key-saas-upload-card"] [data-testid="stFileUploaderDropzone"] span:has(button)::before,
        [data-testid*="st-key-single-upload-card"] [data-testid="stFileUploaderDropzone"] span:has(button)::before,
        [data-testid*="st-key-group-upload-card"] [data-testid="stFileUploaderDropzone"] span:has(button)::before {{
            content: "Drag and drop your image here" !important;
            display: block !important;
            font-size: 20px !important;
            font-weight: 700 !important;
            color: var(--primary-text) !important;
            margin-bottom: 18px !important;
            text-align: center !important;
            letter-spacing: -0.01em !important;
        }}

        [data-testid*="st-key-saas-upload-card"] [data-testid="stFileUploaderDropzone"] span:has(button),
        [data-testid*="st-key-single-upload-card"] [data-testid="stFileUploaderDropzone"] span:has(button),
        [data-testid*="st-key-group-upload-card"] [data-testid="stFileUploaderDropzone"] span:has(button) {{
            display: flex !important;
            flex-direction: column !important;
            align-items: center !important;
            order: 2 !important;
        }}

        /* Purple Upload Image Button inside Dropzone */
        [data-testid*="st-key-saas-upload-card"] [data-testid="stFileUploaderDropzone"] button,
        [data-testid*="st-key-single-upload-card"] [data-testid="stFileUploaderDropzone"] button,
        [data-testid*="st-key-group-upload-card"] [data-testid="stFileUploaderDropzone"] button {{
            background: linear-gradient(135deg, #7651e8 0%, #6842e4 100%) !important;
            background-color: #7651e8 !important;
            border: 1px solid #9b78ff !important;
            border-radius: 10px !important;
            color: #ffffff !important;
            padding: 10px 24px !important;
            height: 44px !important;
            box-shadow: 0 4px 16px rgba(118, 81, 232, 0.45) !important;
            cursor: pointer !important;
            display: inline-flex !important;
            align-items: center !important;
            justify-content: center !important;
            transition: all 0.2s ease !important;
        }}

        [data-testid*="st-key-saas-upload-card"] [data-testid="stFileUploaderDropzone"] button:hover,
        [data-testid*="st-key-single-upload-card"] [data-testid="stFileUploaderDropzone"] button:hover,
        [data-testid*="st-key-group-upload-card"] [data-testid="stFileUploaderDropzone"] button:hover {{
            background: linear-gradient(135deg, #8764f2 0%, #6842e4 100%) !important;
            border-color: #b399ff !important;
            box-shadow: 0 6px 22px rgba(118, 81, 232, 0.6) !important;
            transform: translateY(-1px) !important;
            color: #ffffff !important;
        }}

        [data-testid*="st-key-saas-upload-card"] [data-testid="stFileUploaderDropzone"] button [data-testid="stMarkdownContainer"] p,
        [data-testid*="st-key-single-upload-card"] [data-testid="stFileUploaderDropzone"] button [data-testid="stMarkdownContainer"] p,
        [data-testid*="st-key-group-upload-card"] [data-testid="stFileUploaderDropzone"] button [data-testid="stMarkdownContainer"] p {{
            font-size: 0 !important;
            margin: 0 !important;
        }}

        [data-testid*="st-key-saas-upload-card"] [data-testid="stFileUploaderDropzone"] button [data-testid="stMarkdownContainer"] p::before,
        [data-testid*="st-key-single-upload-card"] [data-testid="stFileUploaderDropzone"] button [data-testid="stMarkdownContainer"] p::before,
        [data-testid*="st-key-group-upload-card"] [data-testid="stFileUploaderDropzone"] button [data-testid="stMarkdownContainer"] p::before {{
            content: "Upload Image" !important;
            font-size: 15px !important;
            font-weight: 650 !important;
            color: #ffffff !important;
            display: inline-block !important;
        }}

        /* Caption inside Dropzone */
        [data-testid*="st-key-saas-upload-card"] [data-testid="stFileUploaderDropzoneInstructions"],
        [data-testid*="st-key-single-upload-card"] [data-testid="stFileUploaderDropzoneInstructions"],
        [data-testid*="st-key-group-upload-card"] [data-testid="stFileUploaderDropzoneInstructions"] {{
            order: 3 !important;
            margin-top: 6px !important;
            text-align: center !important;
        }}

        [data-testid*="st-key-saas-upload-card"] [data-testid="stFileUploaderDropzoneInstructions"] span,
        [data-testid*="st-key-single-upload-card"] [data-testid="stFileUploaderDropzoneInstructions"] span,
        [data-testid*="st-key-group-upload-card"] [data-testid="stFileUploaderDropzoneInstructions"] span {{
            font-size: 0 !important;
        }}

        [data-testid*="st-key-saas-upload-card"] [data-testid="stFileUploaderDropzoneInstructions"] span::before,
        [data-testid*="st-key-single-upload-card"] [data-testid="stFileUploaderDropzoneInstructions"] span::before,
        [data-testid*="st-key-group-upload-card"] [data-testid="stFileUploaderDropzoneInstructions"] span::before {{
            content: "Supports JPG, PNG, WEBP   |   Maximum file size: 16 MB" !important;
            font-size: 13.5px !important;
            color: var(--secondary-text) !important;
            display: inline-block !important;
        }}

        /* Clean State When File is Uploaded */
        [data-testid="stFileUploaderDropzone"]:has([data-testid*="stFileUploaderFile"])::before,
        [data-testid="stFileUploaderDropzone"]:has(ul)::before {{
            display: none !important;
        }}

        [data-testid="stFileUploaderDropzone"]:has([data-testid*="stFileUploaderFile"]) span:has(button)::before,
        [data-testid="stFileUploaderDropzone"]:has(ul) span:has(button)::before {{
            display: none !important;
        }}

        [data-testid="stFileUploaderDropzone"]:has([data-testid*="stFileUploaderFile"]) [data-testid="stFileUploaderDropzoneInstructions"],
        [data-testid="stFileUploaderDropzone"]:has(ul) [data-testid="stFileUploaderDropzoneInstructions"] {{
            display: none !important;
        }}

        [data-testid*="stFileUploaderFile"] {{
            background: rgba(26, 31, 48, 0.95) !important;
            border: 1px solid rgba(155, 120, 255, 0.35) !important;
            border-radius: 10px !important;
            color: var(--primary-text) !important;
        }}

        /* Checkbox Styling */
        div[data-testid="stCheckbox"]:has(input[type="checkbox"]) {{
            margin: 12px 0 20px 2px !important;
        }}

        div[data-testid="stCheckbox"] label span[data-testid="stMarkdownContainer"] p {{
            font-size: 14.5px !important;
            color: var(--primary-text) !important;
            font-weight: 500 !important;
        }}

        /* Analyze Action Button (Single Person & Group Analysis) */
        div[data-testid*="st-key-btn_run_single_analysis"] button,
        div.st-key-btn_run_single_analysis button,
        button[key="btn_run_single_analysis"],
        div[data-testid*="st-key-btn_run_group_analysis"] button,
        div.st-key-btn_run_group_analysis button,
        button[key="btn_run_group_analysis"] {{
            height: 48px !important;
            border-radius: 12px !important;
            font-size: 16px !important;
            font-weight: 700 !important;
            background: linear-gradient(135deg, #7651e8 0%, #5f37db 100%) !important;
            background-color: #7651e8 !important;
            border: 1px solid #9b78ff !important;
            color: #ffffff !important;
            box-shadow: 0 4px 18px rgba(118, 81, 232, 0.4) !important;
            transition: all 0.2s ease !important;
            display: flex !important;
            align-items: center !important;
            justify-content: center !important;
            gap: 10px !important;
            width: 100% !important;
        }}

        div[data-testid*="st-key-btn_run_single_analysis"] button:not(:disabled):hover,
        div.st-key-btn_run_single_analysis button:not(:disabled):hover,
        button[key="btn_run_single_analysis"]:not(:disabled):hover,
        div[data-testid*="st-key-btn_run_group_analysis"] button:not(:disabled):hover,
        div.st-key-btn_run_group_analysis button:not(:disabled):hover,
        button[key="btn_run_group_analysis"]:not(:disabled):hover {{
            background: linear-gradient(135deg, #8764f2 0%, #6842e4 100%) !important;
            border-color: #b399ff !important;
            box-shadow: 0 6px 24px rgba(118, 81, 232, 0.6) !important;
            transform: translateY(-1px) !important;
            color: #ffffff !important;
        }}

        div[data-testid*="st-key-btn_run_single_analysis"] button:disabled,
        div.st-key-btn_run_single_analysis button:disabled,
        button[key="btn_run_single_analysis"]:disabled,
        div[data-testid*="st-key-btn_run_group_analysis"] button:disabled,
        div.st-key-btn_run_group_analysis button:disabled,
        button[key="btn_run_group_analysis"]:disabled {{
            background: linear-gradient(135deg, rgba(118, 81, 232, 0.5) 0%, rgba(95, 55, 219, 0.5) 100%) !important;
            background-color: rgba(118, 81, 232, 0.5) !important;
            border: 1px solid rgba(155, 120, 255, 0.3) !important;
            color: rgba(255, 255, 255, 0.65) !important;
            box-shadow: none !important;
            cursor: not-allowed !important;
            opacity: 0.7 !important;
        }}

        /* Back to Analyze Navigation Buttons */
        .st-key-single_back_btn,
        .st-key-group_back_btn {{
            margin-bottom: 14px !important;
        }}
        div[data-testid*="st-key-single_back_btn"] button,
        div.st-key-single_back_btn button,
        button[key="single_back_btn"],
        div[data-testid*="st-key-group_back_btn"] button,
        div.st-key-group_back_btn button,
        button[key="group_back_btn"],
        .st-key-single_back_btn div[data-testid="stButton"] > button,
        .st-key-group_back_btn div[data-testid="stButton"] > button {{
            height: 38px !important;
            min-height: 38px !important;
            padding: 0 18px !important;
            border-radius: 9px !important;
            background: var(--back-btn-bg, rgba(255, 255, 255, 0.05)) !important;
            border: 1px solid var(--back-btn-border, var(--border-color, #2A303C)) !important;
            color: var(--secondary-text, #C7CAD9) !important;
            font-size: 14px !important;
            font-weight: 500 !important;
            width: auto !important;
            display: inline-flex !important;
            align-items: center !important;
            gap: 8px !important;
            transition: all 0.18s ease !important;
            cursor: pointer !important;
        }}
        div[data-testid*="st-key-single_back_btn"] button:hover,
        div.st-key-single_back_btn button:hover,
        button[key="single_back_btn"]:hover,
        div[data-testid*="st-key-group_back_btn"] button:hover,
        div.st-key-group_back_btn button:hover,
        button[key="group_back_btn"]:hover,
        .st-key-single_back_btn div[data-testid="stButton"] > button:hover,
        .st-key-group_back_btn div[data-testid="stButton"] > button:hover {{
            background: var(--back-btn-hover-bg, #232936) !important;
            border-color: var(--accent-purple, #8B5CF6) !important;
            color: var(--back-btn-hover-text, #FFFFFF) !important;
        }}

        /* Analyze Hub Cards & Shared Wave Suppression (Card buttons use unified rule above) */
        .analyze-hero-wave {{
            display: none !important;
        }}
        .hub-card-badge {{
            width: 48px;
            height: 48px;
            border-radius: 12px;
            background: rgba(118, 81, 232, 0.16);
            border: 1px solid rgba(155, 120, 255, 0.35);
            color: #A78BFA;
            display: flex;
            align-items: center;
            justify-content: center;
            margin-bottom: 18px;
        }}
        .hub-card-badge svg {{
            width: 24px;
            height: 24px;
            display: block;
        }}
        .hub-card-title {{
            font-size: 20px;
            font-weight: 700;
            color: var(--primary-text, #F5F5FA);
            margin-bottom: 8px;
        }}
        .hub-card-desc {{
            font-size: 14.5px;
            line-height: 1.5;
            color: var(--secondary-text, #B5B8CA);
            margin-bottom: 24px;
            flex-grow: 1;
        }}

        /* ============================================================
           Professional Image Analysis Loading State & Animation
           ============================================================ */
        .saas-loading-card {{
            position: relative !important;
            background: var(--card-bg) !important;
            border: 1px solid var(--border-color) !important;
            border-radius: 16px !important;
            padding: 38px 32px 32px 32px !important;
            margin: 20px 0 28px 0 !important;
            display: flex !important;
            flex-direction: column !important;
            align-items: center !important;
            text-align: center !important;
            overflow: hidden !important;
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.35) !important;
        }}

        .saas-loading-glow {{
            position: absolute !important;
            top: -80px !important;
            left: 50% !important;
            transform: translateX(-50%) !important;
            width: 360px !important;
            height: 240px !important;
            background: radial-gradient(circle, rgba(139, 92, 246, 0.25) 0%, transparent 70%) !important;
            pointer-events: none !important;
            border-radius: 50% !important;
        }}

        .saas-loading-spinner-wrap {{
            position: relative !important;
            width: 68px !important;
            height: 68px !important;
            margin-bottom: 22px !important;
            display: flex !important;
            align-items: center !important;
            justify-content: center !important;
        }}

        .saas-loading-spinner {{
            width: 60px !important;
            height: 60px !important;
            border: 3.5px solid rgba(139, 92, 246, 0.15) !important;
            border-top: 3.5px solid #8B5CF6 !important;
            border-right: 3.5px solid #A78BFA !important;
            border-radius: 50% !important;
            animation: saas-loading-spin 0.9s cubic-bezier(0.5, 0.1, 0.5, 0.9) infinite !important;
            filter: drop-shadow(0 0 12px rgba(139, 92, 246, 0.4)) !important;
        }}

        @keyframes saas-loading-spin {{
            0% {{ transform: rotate(0deg); }}
            100% {{ transform: rotate(360deg); }}
        }}

        .saas-loading-title {{
            font-size: 24px !important;
            font-weight: 700 !important;
            color: var(--primary-text) !important;
            margin: 0 0 8px 0 !important;
            letter-spacing: -0.015em !important;
            line-height: 1.25 !important;
        }}

        .saas-loading-subtitle {{
            font-size: 14.5px !important;
            color: var(--secondary-text) !important;
            margin: 0 0 24px 0 !important;
            max-width: 480px !important;
            line-height: 1.5 !important;
        }}

        .saas-loading-stages {{
            display: flex !important;
            flex-direction: column !important;
            gap: 12px !important;
            width: 100% !important;
            max-width: 440px !important;
            background: rgba(11, 13, 23, 0.55) !important;
            border: 1px solid rgba(255, 255, 255, 0.08) !important;
            border-radius: 12px !important;
            padding: 18px 22px !important;
            box-sizing: border-box !important;
            text-align: left !important;
        }}

        .saas-stage-item {{
            display: flex !important;
            align-items: center !important;
            gap: 12px !important;
            font-size: 14px !important;
            font-weight: 500 !important;
            transition: all 0.2s ease !important;
        }}

        .saas-stage-item.stage-completed {{
            color: #10B981 !important;
        }}

        .saas-stage-item.stage-active {{
            color: #C4B5FD !important;
            font-weight: 600 !important;
        }}

        .saas-stage-item.stage-pending {{
            color: #64748B !important;
        }}

        .saas-stage-status-icon {{
            display: inline-flex !important;
            align-items: center !important;
            justify-content: center !important;
            width: 20px !important;
            height: 20px !important;
            border-radius: 50% !important;
            background: rgba(16, 185, 129, 0.15) !important;
            border: 1px solid rgba(16, 185, 129, 0.35) !important;
            color: #10B981 !important;
            font-size: 11px !important;
            font-weight: 800 !important;
            flex-shrink: 0 !important;
        }}

        .saas-stage-spinner {{
            display: inline-block !important;
            width: 15px !important;
            height: 15px !important;
            margin: 2.5px !important;
            border: 2px solid rgba(167, 139, 250, 0.25) !important;
            border-top: 2px solid #A78BFA !important;
            border-radius: 50% !important;
            animation: saas-loading-spin 0.75s linear infinite !important;
            flex-shrink: 0 !important;
        }}

        .saas-stage-dot {{
            display: inline-block !important;
            width: 6px !important;
            height: 6px !important;
            margin: 7px !important;
            border-radius: 50% !important;
            background: #475569 !important;
            flex-shrink: 0 !important;
        }}

        .saas-stage-label {{
            flex: 1 1 auto !important;
        }}

        /* Analyze button loading state */
        body:has(.saas-loading-card) div[data-testid*="st-key-btn_run_single_analysis"] button,
        body:has(.saas-loading-card) div.st-key-btn_run_single_analysis button,
        body:has(.saas-loading-card) div[data-testid*="st-key-btn_run_group_analysis"] button,
        body:has(.saas-loading-card) div.st-key-btn_run_group_analysis button {{
            pointer-events: none !important;
            opacity: 0.8 !important;
            cursor: not-allowed !important;
            background: #5B21B6 !important;
            border-color: #7C3AED !important;
        }}

        body:has(.saas-loading-card) div[data-testid*="st-key-btn_run_single_analysis"] button [data-testid="stMarkdownContainer"] p,
        body:has(.saas-loading-card) div.st-key-btn_run_single_analysis button [data-testid="stMarkdownContainer"] p,
        body:has(.saas-loading-card) div[data-testid*="st-key-btn_run_group_analysis"] button [data-testid="stMarkdownContainer"] p,
        body:has(.saas-loading-card) div.st-key-btn_run_group_analysis button [data-testid="stMarkdownContainer"] p {{
            visibility: hidden !important;
            position: relative !important;
        }}

        body:has(.saas-loading-card) div[data-testid*="st-key-btn_run_single_analysis"] button [data-testid="stMarkdownContainer"] p::after,
        body:has(.saas-loading-card) div.st-key-btn_run_single_analysis button [data-testid="stMarkdownContainer"] p::after,
        body:has(.saas-loading-card) div[data-testid*="st-key-btn_run_group_analysis"] button [data-testid="stMarkdownContainer"] p::after,
        body:has(.saas-loading-card) div.st-key-btn_run_group_analysis button [data-testid="stMarkdownContainer"] p::after {{
            content: "Analyzing..." !important;
            visibility: visible !important;
            position: absolute !important;
            left: 50% !important;
            top: 50% !important;
            transform: translate(-50%, -50%) !important;
            white-space: nowrap !important;
            font-size: 15px !important;
            font-weight: 700 !important;
            color: #FFFFFF !important;
        }}

        body:has(.saas-loading-card) div[data-testid*="st-key-btn_run_single_analysis"] button::before,
        body:has(.saas-loading-card) div.st-key-btn_run_single_analysis button::before,
        body:has(.saas-loading-card) div[data-testid*="st-key-btn_run_group_analysis"] button::before,
        body:has(.saas-loading-card) div.st-key-btn_run_group_analysis button::before {{
            content: "" !important;
            display: inline-block !important;
            width: 14px !important;
            height: 14px !important;
            border: 2px solid rgba(255, 255, 255, 0.3) !important;
            border-top-color: #FFFFFF !important;
            border-radius: 50% !important;
            animation: saas-loading-spin 0.75s linear infinite !important;
            margin-right: 8px !important;
            vertical-align: middle !important;
        }}

        .stApp[data-theme="light"] .saas-loading-card {{
            background: #FFFFFF !important;
            border-color: #E2E8F0 !important;
            box-shadow: 0 4px 20px rgba(0, 0, 0, 0.08) !important;
        }}

        .stApp[data-theme="light"] .saas-loading-stages {{
            background: #F8FAFC !important;
            border-color: #E2E8F0 !important;
        }}

        .stApp[data-theme="light"] .saas-stage-item.stage-active {{
            color: #7C3AED !important;
        }}

        .stApp[data-theme="light"] .saas-stage-item.stage-pending {{
            color: #94A3B8 !important;
        }}

        .stApp[data-theme="light"] .saas-stage-dot {{
            background: #CBD5E1 !important;
        }}

        /* ============================================================
           11. Facial Emotion Detection Professional SaaS Layout
           ============================================================ */
        .emotion-page-header {{
            margin-bottom: 22px !important;
        }}

        .emotion-title-row {{
            display: flex !important;
            align-items: center !important;
            gap: 14px !important;
            margin-bottom: 6px !important;
        }}

        .emotion-title-icon-badge {{
            width: 44px !important;
            height: 44px !important;
            min-width: 44px !important;
            min-height: 44px !important;
            border-radius: 50% !important;
            background: rgba(139, 92, 246, 0.16) !important;
            border: 1.5px solid rgba(139, 92, 246, 0.40) !important;
            display: flex !important;
            align-items: center !important;
            justify-content: center !important;
            flex-shrink: 0 !important;
            color: #8B5CF6 !important;
        }}

        .emotion-title-svg {{
            width: 24px !important;
            height: 24px !important;
            color: #8B5CF6 !important;
            display: block !important;
        }}

        .emotion-header-title {{
            font-size: 28px !important;
            font-weight: 800 !important;
            color: var(--primary-text) !important;
            letter-spacing: -0.02em !important;
            margin: 0 !important;
            line-height: 1.2 !important;
        }}

        .emotion-header-desc {{
            font-size: 14.5px !important;
            color: var(--secondary-text) !important;
            line-height: 1.5 !important;
            margin: 4px 0 0 0 !important;
        }}

        /* Emotion tabs now share the clean underline tab style with live-camera-tabs */

        /* Upload Dropzone Container (Left Column Card) */
        :is(.st-key-emotion-upload-zone, [data-testid*="st-key-emotion-upload-zone"]) [data-testid="stFileUploaderDropzone"] {{
            position: relative !important;
            display: flex !important;
            flex-direction: column !important;
            align-items: center !important;
            justify-content: center !important;
            border: 1.5px dashed rgba(139, 92, 246, 0.45) !important;
            border-radius: 14px !important;
            background: var(--card-bg) !important;
            padding: 34px 20px 22px 20px !important;
            min-height: 255px !important;
            height: 100% !important;
            gap: 10px !important;
            cursor: pointer !important;
            transition: all 0.2s ease !important;
            box-sizing: border-box !important;
        }}

        :is(.st-key-emotion-upload-zone, [data-testid*="st-key-emotion-upload-zone"]) [data-testid="stFileUploaderDropzone"]:hover {{
            border-color: #8B5CF6 !important;
            background: rgba(139, 92, 246, 0.05) !important;
        }}

        /* Cloud Upload Icon */
        :is(.st-key-emotion-upload-zone, [data-testid*="st-key-emotion-upload-zone"]) [data-testid="stFileUploaderDropzone"]::before {{
            content: "" !important;
            display: block !important;
            width: 44px !important;
            height: 44px !important;
            background: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='44' height='44' viewBox='0 0 24 24' fill='none' stroke='%238B5CF6' stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M4 14.899A7 7 0 1 1 15.71 8h1.79a4.5 4.5 0 0 1 2.5 8.242'/%3E%3Cpath d='M12 12v9'/%3E%3Cpath d='m16 16-4-4-4 4'/%3E%3C/svg%3E") no-repeat center center !important;
            background-size: contain !important;
            order: 1 !important;
            margin-bottom: 2px !important;
        }}

        /* Drag & drop text */
        :is(.st-key-emotion-upload-zone, [data-testid*="st-key-emotion-upload-zone"]) [data-testid="stFileUploaderDropzone"] span:has(button)::before {{
            content: "Drag & drop an image here\\A or click to upload" !important;
            white-space: pre-wrap !important;
            display: block !important;
            font-size: 16px !important;
            font-weight: 700 !important;
            color: var(--primary-text) !important;
            margin-bottom: 14px !important;
            text-align: center !important;
            line-height: 1.4 !important;
        }}

        :is(.st-key-emotion-upload-zone, [data-testid*="st-key-emotion-upload-zone"]) [data-testid="stFileUploaderDropzone"] span:has(button) {{
            display: flex !important;
            flex-direction: column !important;
            align-items: center !important;
            order: 2 !important;
        }}

        /* Choose Image Button */
        :is(.st-key-emotion-upload-zone, [data-testid*="st-key-emotion-upload-zone"]) [data-testid="stFileUploaderDropzone"] button {{
            background: var(--card-bg) !important;
            border: 1.5px solid #8B5CF6 !important;
            border-radius: 8px !important;
            color: #8B5CF6 !important;
            padding: 8px 22px !important;
            height: 40px !important;
            box-shadow: 0 2px 8px rgba(100, 37, 217, 0.08) !important;
            cursor: pointer !important;
            display: inline-flex !important;
            align-items: center !important;
            justify-content: center !important;
            transition: all 0.2s ease !important;
        }}

        :is(.st-key-emotion-upload-zone, [data-testid*="st-key-emotion-upload-zone"]) [data-testid="stFileUploaderDropzone"] button:hover {{
            background: rgba(139, 92, 246, 0.1) !important;
            border-color: #6425D9 !important;
            color: #6425D9 !important;
        }}

        :is(.st-key-emotion-upload-zone, [data-testid*="st-key-emotion-upload-zone"]) [data-testid="stFileUploaderDropzone"] button [data-testid="stMarkdownContainer"] {{
            display: inline-flex !important;
            align-items: center !important;
            justify-content: center !important;
            gap: 8px !important;
        }}

        :is(.st-key-emotion-upload-zone, [data-testid*="st-key-emotion-upload-zone"]) [data-testid="stFileUploaderDropzone"] button [data-testid="stMarkdownContainer"]::before {{
            content: "" !important;
            display: inline-block !important;
            width: 17px !important;
            height: 17px !important;
            background: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='17' height='17' viewBox='0 0 24 24' fill='none' stroke='%238B5CF6' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Crect width='18' height='18' x='3' y='3' rx='2' ry='2'/%3E%3Ccircle cx='8.5' cy='8.5' r='1.5'/%3E%3Cpolyline points='21 15 16 10 5 21'/%3E%3C/svg%3E") no-repeat center center !important;
            background-size: contain !important;
        }}

        :is(.st-key-emotion-upload-zone, [data-testid*="st-key-emotion-upload-zone"]) [data-testid="stFileUploaderDropzone"] button [data-testid="stMarkdownContainer"] p {{
            font-size: 0 !important;
            margin: 0 !important;
            line-height: 1 !important;
        }}

        :is(.st-key-emotion-upload-zone, [data-testid*="st-key-emotion-upload-zone"]) [data-testid="stFileUploaderDropzone"] button [data-testid="stMarkdownContainer"] p::before {{
            content: "Choose Image" !important;
            font-size: 14px !important;
            font-weight: 650 !important;
            color: #8B5CF6 !important;
            display: inline-block !important;
        }}

        /* Caption inside Emotion Dropzone */
        :is(.st-key-emotion-upload-zone, [data-testid*="st-key-emotion-upload-zone"]) [data-testid="stFileUploaderDropzoneInstructions"] {{
            order: 3 !important;
            margin-top: 4px !important;
            text-align: center !important;
        }}

        :is(.st-key-emotion-upload-zone, [data-testid*="st-key-emotion-upload-zone"]) [data-testid="stFileUploaderDropzoneInstructions"] span {{
            font-size: 0 !important;
        }}

        :is(.st-key-emotion-upload-zone, [data-testid*="st-key-emotion-upload-zone"]) [data-testid="stFileUploaderDropzoneInstructions"] span::before {{
            content: "Supported formats: JPG, JPEG, PNG" !important;
            font-size: 13px !important;
            color: var(--secondary-text) !important;
            display: inline-block !important;
        }}

        /* Clean State When File is Uploaded in Emotion Dropzone */
        :is(.st-key-emotion-upload-zone, [data-testid*="st-key-emotion-upload-zone"]) [data-testid="stFileUploaderDropzone"]:has([data-testid*="stFileChip"])::before,
        :is(.st-key-emotion-upload-zone, [data-testid*="st-key-emotion-upload-zone"]) [data-testid="stFileUploaderDropzone"]:has(.stFileChip)::before,
        :is(.st-key-emotion-upload-zone, [data-testid*="st-key-emotion-upload-zone"]) [data-testid="stFileUploaderDropzone"]:has([data-testid*="stFileUploaderFile"])::before,
        :is(.st-key-emotion-upload-zone, [data-testid*="st-key-emotion-upload-zone"]) [data-testid="stFileUploaderDropzone"]:has(ul)::before {{
            display: none !important;
        }}

        :is(.st-key-emotion-upload-zone, [data-testid*="st-key-emotion-upload-zone"]) [data-testid="stFileUploaderDropzone"]:has([data-testid*="stFileChip"]) span:has(button)::before,
        :is(.st-key-emotion-upload-zone, [data-testid*="st-key-emotion-upload-zone"]) [data-testid="stFileUploaderDropzone"]:has(.stFileChip) span:has(button)::before,
        :is(.st-key-emotion-upload-zone, [data-testid*="st-key-emotion-upload-zone"]) [data-testid="stFileUploaderDropzone"]:has([data-testid*="stFileUploaderFile"]) span:has(button)::before,
        :is(.st-key-emotion-upload-zone, [data-testid*="st-key-emotion-upload-zone"]) [data-testid="stFileUploaderDropzone"]:has(ul) span:has(button)::before {{
            display: none !important;
        }}

        :is(.st-key-emotion-upload-zone, [data-testid*="st-key-emotion-upload-zone"]) [data-testid="stFileUploaderDropzone"]:has([data-testid*="stFileChip"]) [data-testid="stFileUploaderDropzoneInstructions"],
        :is(.st-key-emotion-upload-zone, [data-testid*="st-key-emotion-upload-zone"]) [data-testid="stFileUploaderDropzone"]:has(.stFileChip) [data-testid="stFileUploaderDropzoneInstructions"],
        :is(.st-key-emotion-upload-zone, [data-testid*="st-key-emotion-upload-zone"]) [data-testid="stFileUploaderDropzone"]:has([data-testid*="stFileUploaderFile"]) [data-testid="stFileUploaderDropzoneInstructions"],
        :is(.st-key-emotion-upload-zone, [data-testid*="st-key-emotion-upload-zone"]) [data-testid="stFileUploaderDropzone"]:has(ul) [data-testid="stFileUploaderDropzoneInstructions"] {{
            display: none !important;
        }}

        /* Preview Card (Right Column) */
        .emotion-preview-card {{
            background: var(--card-bg) !important;
            border: 1px solid var(--border-color) !important;
            border-radius: 14px !important;
            padding: 18px 20px !important;
            min-height: 240px !important;
            box-sizing: border-box !important;
            display: flex !important;
            flex-direction: column !important;
        }}

        .emotion-card-header {{
            display: flex !important;
            align-items: center !important;
            gap: 10px !important;
            margin-bottom: 12px !important;
        }}

        .emotion-card-icon {{
            width: 19px !important;
            height: 19px !important;
            color: #8B5CF6 !important;
            flex-shrink: 0 !important;
        }}

        .emotion-card-title {{
            font-size: 16px !important;
            font-weight: 700 !important;
            color: var(--primary-text) !important;
        }}

        .emotion-preview-frame {{
            border-radius: 10px !important;
            overflow: hidden !important;
            width: 100% !important;
            flex: 1 !important;
            display: flex !important;
            align-items: center !important;
            justify-content: center !important;
            background: rgba(0, 0, 0, 0.04) !important;
            min-height: 170px !important;
        }}

        .emotion-preview-frame img {{
            max-width: 100% !important;
            max-height: 200px !important;
            object-fit: contain !important;
            border-radius: 8px !important;
            display: block !important;
            margin: 0 auto !important;
        }}

        .emotion-preview-empty {{
            display: flex !important;
            flex-direction: column !important;
            align-items: center !important;
            justify-content: center !important;
            color: var(--secondary-text) !important;
            font-size: 13.5px !important;
            text-align: center !important;
            padding: 30px 10px !important;
            gap: 8px !important;
        }}

        /* Horizontal Result Summary Card */
        .emotion-summary-card {{
            background: var(--card-bg) !important;
            border: 1px solid var(--border-color) !important;
            border-radius: 16px !important;
            padding: 18px 28px !important;
            margin: 22px 0 20px 0 !important;
            display: grid !important;
            grid-template-columns: 1.4fr 1px 1.2fr 1px 1.1fr !important;
            align-items: center !important;
            gap: 20px !important;
            box-shadow: 0 4px 18px rgba(0, 0, 0, 0.04) !important;
        }}

        .emotion-summary-divider {{
            width: 1px !important;
            height: 48px !important;
            background-color: var(--border-color) !important;
        }}

        .emotion-section-result {{
            display: flex !important;
            align-items: center !important;
            gap: 16px !important;
        }}

        .emotion-result-badge {{
            width: 44px !important;
            height: 44px !important;
            min-width: 44px !important;
            min-height: 44px !important;
            border-radius: 50% !important;
            background: rgba(139, 92, 246, 0.16) !important;
            border: 1.5px solid rgba(139, 92, 246, 0.35) !important;
            display: flex !important;
            align-items: center !important;
            justify-content: center !important;
            color: #8B5CF6 !important;
            flex-shrink: 0 !important;
        }}

        .emotion-result-crop-frame {{
            width: 48px !important;
            height: 48px !important;
            min-width: 48px !important;
            min-height: 48px !important;
            border-radius: 50% !important;
            overflow: hidden !important;
            border: 1.5px solid rgba(139, 92, 246, 0.45) !important;
            flex-shrink: 0 !important;
            display: flex !important;
            align-items: center !important;
            justify-content: center !important;
            background: rgba(139, 92, 246, 0.12) !important;
        }}

        .emotion-result-thumb {{
            width: 100% !important;
            height: 100% !important;
            object-fit: cover !important;
            display: block !important;
        }}

        /* Multi-Face Selection Cards */
        .emotion-face-select-title {{
            font-size: 15px !important;
            font-weight: 600 !important;
            color: var(--primary-text) !important;
            margin: 22px 0 10px 0 !important;
        }}

        .emotion-face-card {{
            background: var(--card-bg) !important;
            border: 1px solid var(--border-color) !important;
            border-radius: 12px !important;
            padding: 12px 14px !important;
            display: flex !important;
            flex-direction: row !important;
            align-items: center !important;
            gap: 12px !important;
            transition: border-color 0.15s ease, background 0.15s ease, box-shadow 0.15s ease !important;
            cursor: pointer !important;
            width: 100% !important;
            box-sizing: border-box !important;
            min-height: 84px !important;
            height: 84px !important;
        }}

        .emotion-face-card:hover {{
            border-color: rgba(139, 92, 246, 0.45) !important;
            background: rgba(139, 92, 246, 0.04) !important;
        }}

        .emotion-face-card.selected {{
            background: rgba(139, 92, 246, 0.10) !important;
            border: 1.5px solid #8B5CF6 !important;
            box-shadow: 0 0 14px rgba(139, 92, 246, 0.22) !important;
        }}

        .emotion-thumb-wrapper {{
            position: relative !important;
            width: 48px !important;
            height: 48px !important;
            min-width: 48px !important;
            min-height: 48px !important;
            flex-shrink: 0 !important;
        }}

        .emotion-face-thumb {{
            width: 48px !important;
            height: 48px !important;
            border-radius: 50% !important;
            object-fit: cover !important;
            display: block !important;
            border: 1.5px solid rgba(255, 255, 255, 0.15) !important;
        }}

        .emotion-face-card.selected .emotion-face-thumb {{
            border-color: #8B5CF6 !important;
        }}

        .emotion-thumb-badge {{
            position: absolute !important;
            top: -3px !important;
            left: -3px !important;
            width: 20px !important;
            height: 20px !important;
            border-radius: 50% !important;
            display: flex !important;
            align-items: center !important;
            justify-content: center !important;
            font-size: 11px !important;
            font-weight: 700 !important;
            color: #FFFFFF !important;
            background: #9C97B8 !important;
            box-shadow: 0 1px 4px rgba(0, 0, 0, 0.3) !important;
            line-height: 1 !important;
        }}

        .emotion-thumb-badge.selected {{
            background: #8B5CF6 !important;
            box-shadow: 0 0 8px rgba(139, 92, 246, 0.6) !important;
        }}

        .emotion-card-body {{
            display: flex !important;
            flex-direction: column !important;
            justify-content: center !important;
            min-width: 0 !important;
            flex: 1 !important;
        }}

        .emotion-card-name {{
            font-size: 14px !important;
            font-weight: 700 !important;
            color: var(--primary-text) !important;
            line-height: 1.2 !important;
            margin-bottom: 2px !important;
        }}

        .emotion-card-sub {{
            font-size: 12.5px !important;
            font-weight: 500 !important;
            color: var(--secondary-text) !important;
            line-height: 1.2 !important;
        }}

        .emotion-face-card.selected .emotion-card-sub {{
            color: #A78BFA !important;
        }}

        .emotion-low-conf-tag {{
            display: inline-flex !important;
            align-items: center !important;
            margin-top: 4px !important;
            padding: 2px 8px !important;
            border-radius: 9999px !important;
            font-size: 10px !important;
            font-weight: 600 !important;
            background: rgba(245, 158, 11, 0.16) !important;
            color: #FBBF24 !important;
            border: 1px solid rgba(245, 158, 11, 0.30) !important;
            width: fit-content !important;
            line-height: 1.2 !important;
        }}

        .emotion-face-helper-text {{
            display: flex !important;
            align-items: center !important;
            gap: 6px !important;
            font-size: 12px !important;
            color: var(--secondary-text) !important;
            margin: 8px 0 16px 0 !important;
        }}

        .emotion-face-helper-text svg {{
            width: 14px !important;
            height: 14px !important;
            flex-shrink: 0 !important;
            color: var(--secondary-text) !important;
        }}

        /* Full-width responsive button styling for face selector columns */
        .stButton > button {{
            width: 100% !important;
            min-width: 0 !important;
            white-space: normal !important;
            writing-mode: horizontal-tb !important;
            min-height: 44px !important;
        }}

        [data-testid="stColumn"] [data-testid="stImage"] {{
            display: flex !important;
            justify-content: center !important;
            margin-bottom: 8px !important;
        }}

        [data-testid="stColumn"] [data-testid="stImage"] img {{
            border-radius: 50% !important;
            border: 2px solid rgba(139, 92, 246, 0.45) !important;
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.25) !important;
        }}

        .emotion-low-conf-tag {{
            display: inline-flex !important;
            align-items: center !important;
            justify-content: center !important;
            margin: 6px auto 0 auto !important;
            padding: 3px 10px !important;
            border-radius: 9999px !important;
            font-size: 11px !important;
            font-weight: 600 !important;
            background: rgba(245, 158, 11, 0.16) !important;
            color: #FBBF24 !important;
            border: 1px solid rgba(245, 158, 11, 0.35) !important;
            width: fit-content !important;
            line-height: 1.2 !important;
            text-align: center !important;
        }}

        .emotion-section-title {{
            font-size: 18px !important;
            font-weight: 800 !important;
            color: var(--primary-text) !important;
            margin-bottom: 2px !important;
        }}

        .emotion-section-subtitle {{
            font-size: 14px !important;
            color: var(--secondary-text) !important;
        }}

        .emotion-stat-label {{
            font-size: 13.5px !important;
            color: var(--secondary-text) !important;
            margin-bottom: 6px !important;
            font-weight: 500 !important;
        }}

        .emotion-predicted-pill {{
            display: inline-flex !important;
            align-items: center !important;
            justify-content: center !important;
            background: rgba(100, 37, 217, 0.12) !important;
            color: #6425D9 !important;
            border-radius: 20px !important;
            padding: 6px 24px !important;
            font-size: 18px !important;
            font-weight: 750 !important;
            letter-spacing: -0.01em !important;
        }}

        .emotion-confidence-value {{
            font-size: 30px !important;
            font-weight: 800 !important;
            color: #6425D9 !important;
            letter-spacing: -0.02em !important;
            line-height: 1 !important;
        }}

        /* Bottom Row Cards */
        .emotion-chart-card,
        .emotion-details-card {{
            background: var(--card-bg) !important;
            border: 1px solid var(--border-color) !important;
            border-radius: 16px !important;
            padding: 22px 24px !important;
            box-shadow: 0 4px 18px rgba(0, 0, 0, 0.04) !important;
            height: 100% !important;
            box-sizing: border-box !important;
        }}

        /* Details Table Rows */
        .emotion-details-table {{
            display: flex !important;
            flex-direction: column !important;
            gap: 13px !important;
            margin-top: 16px !important;
        }}

        .emotion-detail-row {{
            display: flex !important;
            justify-content: space-between !important;
            align-items: center !important;
            padding-bottom: 10px !important;
            border-bottom: 1px solid rgba(155, 120, 255, 0.12) !important;
        }}

        .emotion-detail-row:last-child {{
            border-bottom: none !important;
            padding-bottom: 0 !important;
        }}

        .emotion-detail-key {{
            font-size: 14px !important;
            color: var(--secondary-text) !important;
            font-weight: 500 !important;
        }}

        .emotion-detail-val {{
            font-size: 14.5px !important;
            font-weight: 700 !important;
            color: var(--primary-text) !important;
        }}

        /* Custom Responsive HTML Chart */
        .emotion-custom-chart-container {{
            position: relative !important;
            height: 230px !important;
            width: 100% !important;
            margin-top: 8px !important;
            box-sizing: border-box !important;
        }}

        .chart-grid-overlay {{
            position: absolute !important;
            top: 20px !important;
            bottom: 26px !important;
            left: 0 !important;
            right: 0 !important;
            display: flex !important;
            flex-direction: column !important;
            justify-content: space-between !important;
            pointer-events: none !important;
        }}

        .chart-grid-line-row {{
            display: flex !important;
            align-items: center !important;
            width: 100% !important;
            gap: 8px !important;
        }}

        .chart-y-tick {{
            font-size: 12px !important;
            font-weight: 600 !important;
            color: var(--secondary-text) !important;
            width: 26px !important;
            text-align: right !important;
            line-height: 1 !important;
        }}

        .chart-grid-line {{
            flex: 1 !important;
            border-top: 1px dashed rgba(155, 120, 255, 0.25) !important;
            height: 1px !important;
        }}

        .chart-bars-container {{
            position: absolute !important;
            top: 0 !important;
            bottom: 0 !important;
            left: 36px !important;
            right: 8px !important;
            display: flex !important;
            justify-content: space-around !important;
            align-items: flex-end !important;
        }}

        .chart-bar-column {{
            display: flex !important;
            flex-direction: column !important;
            align-items: center !important;
            justify-content: flex-end !important;
            height: calc(100% - 26px) !important;
            width: 12% !important;
            min-width: 36px !important;
            position: relative !important;
        }}

        .chart-bar-value {{
            font-size: 11.5px !important;
            font-weight: 750 !important;
            color: var(--primary-text) !important;
            margin-bottom: 5px !important;
            white-space: nowrap !important;
        }}

        .chart-bar-fill {{
            width: 100% !important;
            max-width: 44px !important;
            border-radius: 6px 6px 0 0 !important;
            background: linear-gradient(180deg, #8B5CF6 0%, #6425D9 100%) !important;
            box-shadow: 0 2px 8px rgba(100, 37, 217, 0.25) !important;
            transition: all 0.2s ease !important;
        }}

        .chart-bar-fill:hover {{
            filter: brightness(1.12) !important;
            transform: scaleY(1.02) !important;
        }}

        .chart-bar-label {{
            position: absolute !important;
            bottom: -22px !important;
            font-size: 12px !important;
            font-weight: 600 !important;
            color: var(--secondary-text) !important;
            white-space: nowrap !important;
        }}

        @media (max-width: 900px) {{
            .emotion-summary-card {{
                grid-template-columns: 1fr !important;
                gap: 16px !important;
            }}
            .emotion-summary-divider {{
                display: none !important;
            }}
        }}

        /* Central Icon Sizing and Defensive Safety Net */
        .app-icon,
        svg.app-icon,
        .camera-card-svg,
        .emotion-card-icon,
        .alert-warn-svg,
        .camera-title-svg,
        .analyze-card-svg,
        .analyze-search-svg {{
            width: 20px !important;
            height: 20px !important;
            min-width: 20px !important;
            min-height: 20px !important;
            max-width: 20px !important;
            max-height: 20px !important;
            flex: 0 0 20px !important;
            display: inline-block !important;
            vertical-align: middle !important;
        }}

        .preview-tile-icon,
        svg.preview-tile-icon {{
            width: 28px !important;
            height: 28px !important;
            min-width: 28px !important;
            min-height: 28px !important;
            max-width: 28px !important;
            max-height: 28px !important;
            flex: 0 0 28px !important;
            display: inline-block !important;
            vertical-align: middle !important;
        }}

        .emotion-empty-icon,
        svg.emotion-empty-icon {{
            width: 40px !important;
            height: 40px !important;
            min-width: 40px !important;
            min-height: 40px !important;
            max-width: 40px !important;
            max-height: 40px !important;
            flex: 0 0 40px !important;
            display: inline-block !important;
        }}

        /* Defensive Bounding for any unconstrained SVG in containers */
        [data-testid="stAppViewContainer"] svg:not([data-testid*="stChart"] svg) {{
            max-width: 100%;
            box-sizing: border-box;
        }}

        /* 11. Responsive Breakpoints */
        @media (max-width: 1200px) {{
            .how-it-works-container {{
                flex-wrap: wrap !important;
                gap: 12px !important;
            }}
            .step-arrow {{
                display: none !important;
            }}
            .step-card {{
                flex: 1 1 calc(50% - 12px) !important;
                height: 56px !important;
                min-height: 56px !important;
                border-radius: 14px !important;
            }}
            div[data-testid="stHorizontalBlock"]:has([data-testid*="saas-feature-card-"]),
            div[data-testid="stHorizontalBlock"]:has([class*="saas-feature-card-"]) {{
                flex-wrap: wrap !important;
            }}
            div[data-testid="stHorizontalBlock"]:has([data-testid*="saas-feature-card-"]) > div[data-testid="stColumn"],
            div[data-testid="stHorizontalBlock"]:has([class*="saas-feature-card-"]) > div[data-testid="stColumn"] {{
                flex: 1 1 calc(50% - 16px) !important;
                min-width: calc(50% - 16px) !important;
                margin-bottom: 16px !important;
            }}
        }}

        @media (max-width: 992px) {{
            .saas-hero-title {{ font-size: 28px !important; }}
            .saas-hero-subtitle {{ font-size: 15px !important; }}
            .model-info-panel {{
                grid-template-columns: 1fr !important;
                height: auto !important;
                max-height: none !important;
                padding: 16px 20px !important;
                gap: 12px !important;
            }}
            .model-info-section:not(:last-child)::after {{
                display: none !important;
            }}
            .model-info-section {{
                padding: 6px 0 !important;
            }}
        }}

        @media (max-width: 768px) {{
            div[data-testid="stHorizontalBlock"]:has([data-testid*="saas-feature-card-"]) > div[data-testid="stColumn"],
            div[data-testid="stHorizontalBlock"]:has([class*="saas-feature-card-"]) > div[data-testid="stColumn"] {{
                flex: 1 1 100% !important;
                min-width: 100% !important;
            }}
            .how-it-works-container {{
                flex-direction: column !important;
                align-items: stretch !important;
                gap: 10px !important;
            }}
            .step-card {{
                flex: 1 1 100% !important;
                height: 52px !important;
                min-height: 52px !important;
                border-radius: 12px !important;
            }}
            [data-testid*="st-key-saas-hero-card"],
            .st-key-saas-hero-card {{
                padding: 24px 20px !important;
                margin-bottom: 20px !important;
            }}
            .saas-hero-title {{ font-size: 24px !important; }}
            .saas-hero-subtitle {{ font-size: 14px !important; }}
            .stMainBlockContainer.block-container,
            [data-testid="stMainBlockContainer"],
            [data-testid="stAppViewContainer"] .block-container {{
                padding-top: 1rem !important;
                padding-left: 20px !important;
                padding-right: 20px !important;
            }}
        }}
        /* ============================================================
           LIGHT-MODE COLOR & ACCESSIBILITY OVERRIDES (COLOR-ONLY)
           Typography, spacing, radii, and widths match Dark theme via shared tokens.
           ============================================================ */

        /* Mirror Light color tokens when data-theme="light" is set on .stApp */
        .stApp[data-theme="light"] {{
            --app-bg: #F5F7FC;
            --sidebar-bg: #FDFBFF;
            --sidebar-surface: linear-gradient(180deg, #FFFFFF 0%, #FDFBFF 68%, #FAF7FF 100%);
            --sidebar-border: #EAE4F6;
            --sidebar-shadow: 4px 0 24px rgba(109, 40, 217, 0.045);
            --sidebar-footer-bg: transparent;
            --sidebar-footer-border: transparent;
            --card-bg: #FFFFFF;
            --card-hover-bg: #F8FAFC;
            --btn-hover-bg: #F5F3FF;
            --primary-text: #1A1633;
            --secondary-text: #4B4A63;
            --muted-text: #666580;
            --text-primary: #1A1633;
            --text-secondary: #4B4A63;
            --text-muted: #666580;
            --accent-text: #6D28D9;
            --border-color: #CBD5E1;
            --border-subtle: rgba(15, 23, 42, 0.08);
            --sidebar-line: #EFEAF9;
            --accent-color: #7C3AED;
            --accent-purple: #6D28D9;
            --accent-glow: rgba(124, 58, 237, 0.14);
            --badge-bg: #EDE9FE;
            --badge-border: #C4B5FD;
            --input-bg: #FFFFFF;
            --shadow-card-hover: 0 8px 24px rgba(15, 23, 42, 0.08);
            --popover-shadow: 0 12px 32px rgba(15, 23, 42, 0.12);
            --nav-hover: rgba(124, 58, 237, 0.06);
            --nav-active-bg: linear-gradient(90deg, #ECE3FF 0%, #F5F0FF 100%);
            --nav-active-text: #4C1D95;
            --nav-active-border: #9664FF;
            --nav-active-shadow: 0 0 0 2.5px rgba(146, 87, 255, 0.14), 0 2px 8px rgba(109, 40, 217, 0.08);
            --nav-text: #1E1B3A;
            --nav-hover-bg: rgba(124, 58, 237, 0.06);
            --nav-hover-text: #4C1D95;
            --nav-icon: #4A4668;
            --subnav-text: #4B4A63;
            --subnav-active-bg: #EEE5FC;
            --subnav-active-text: #6D28D9;
            --footer-btn-bg: rgba(255, 255, 255, 0.92);
            --footer-btn-border: #E2DAF4;
            --footer-btn-text: #181332;
            --footer-btn-hover-bg: #F5F0FF;
            --footer-btn-hover-border: #9664FF;
            --footer-btn-hover-text: #4C1D95;
            --footer-icon-color: #5C5775;
            --back-btn-bg: #FFFFFF;
            --back-btn-border: #CBD5E1;
            --back-btn-hover-bg: #F5F3FF;
            --back-btn-hover-text: #5B21B6;
            --dropzone-bg: #FFFFFF;
            --table-header-bg: #F1F5F9;
            --table-row-bg: #FFFFFF;
            --model-panel-bg: #FFFFFF;
            --hist-card-border: #E2DFF0;
            --hist-card-shadow: 0 2px 10px rgba(31, 20, 74, 0.045);
            --hist-icon-badge-bg: rgba(124, 58, 237, 0.10);
            --hist-pill-bg: rgba(124, 58, 237, 0.12);
            --hist-pill-border: rgba(124, 58, 237, 0.22);
            --hist-pill-text: #5B21B6;
            --hist-privacy-bg: rgba(124, 58, 237, 0.09);
            --hist-privacy-border: rgba(124, 58, 237, 0.26);
            --hist-privacy-divider: rgba(124, 58, 237, 0.25);
            --hist-thead-bg: #F1EDFC;
            --hist-thead-text: #1A1633;
            --hist-row-divider: #ECEAF4;
            --hist-row-hover: #F8F7FD;
            --hist-muted-pill-bg: rgba(100, 116, 139, 0.12);
            --hist-muted-pill-border: rgba(100, 116, 139, 0.22);
            --hist-muted-pill-text: #334155;
            --hist-page-btn-bg: #FFFFFF;
            --hist-page-btn-border: #D9D5E8;
            --hist-page-btn-text: #1A1633;
            --hist-page-btn-disabled-bg: #F1F0F6;
            --hist-page-btn-disabled-text: #64637D;
            --hist-page-chip-bg: #F5F2FF;
            --hist-page-chip-border: #7C3AED;
            --hist-page-chip-text: #5B21B6;
            --hist-male-color: #2563EB;
            --hist-female-color: #DB2777;
            --hist-danger-bg: #FFFFFF;
            --hist-danger-border: #DC2626;
            --hist-danger-text: #DC2626;
            --hist-danger-hover-bg: #FEF2F2;
            --hist-danger-disabled-bg: #FEF2F2;
            --hist-danger-disabled-border: #FECACA;
            --hist-danger-disabled-text: #991B1B;
            --hist-primary-btn-solid: #6D28D9;
            --hist-primary-btn-bg: linear-gradient(135deg, #7C3AED 0%, #6D28D9 100%);
            --hist-primary-btn-hover: linear-gradient(135deg, #6D28D9 0%, #5B21B6 100%);
            --hist-primary-btn-shadow: 0 2px 10px rgba(109, 40, 217, 0.24);
            --hist-divider: #E2DFF0;
            --hist-error-bg: #FEF2F2;
            --hist-error-border: #FCA5A5;
            --hist-focus-ring: rgba(124, 58, 237, 0.22);
        }}

        /* Shared HTML History Table (Dark & Light share exact padding/typography) */
        .av-history-table-wrap {{
            width: 100%;
            overflow-x: auto;
            background: var(--table-row-bg);
            border: 1px solid var(--border-color);
            border-radius: 12px;
            margin: 6px 0 14px 0;
        }}
        .av-history-table {{
            width: 100%;
            min-width: 640px;
            border-collapse: collapse;
            font-size: var(--fs-table);
            color: var(--primary-text);
            background: var(--table-row-bg);
            text-align: left;
        }}
        .av-history-table thead th {{
            background: var(--table-header-bg);
            color: var(--primary-text);
            font-weight: 600;
            padding: 12px 10px;
            border-bottom: 1px solid var(--border-color);
            white-space: nowrap;
        }}
        .av-history-table tbody td {{
            padding: 10px 10px;
            border-bottom: 1px solid var(--border-color);
            color: var(--primary-text);
            white-space: nowrap;
        }}
        .av-history-table tbody tr:last-child td {{
            border-bottom: none;
        }}
        .av-history-table tbody tr:hover td {{
            background: var(--card-hover-bg);
        }}

        /* Shared Dark parity defaults for accents */
        .stApp:not([data-theme="light"]) .av-hero-accent {{
            color: inherit !important;
        }}

        /* Shared Light Sidebar Brand, Nav & Footer Styling (Home Dashboard Light reference across all pages) */
        .stApp[data-theme="light"] .sidebar-brand-icon {{
            background: linear-gradient(135deg, #8B5CF6 0%, #6D28D9 100%) !important;
            box-shadow: 0 4px 12px rgba(109, 40, 217, 0.28) !important;
        }}
        .stApp[data-theme="light"] .sidebar-brand-title {{
            color: #181332 !important;
        }}
        .stApp[data-theme="light"] .sidebar-brand-subtitle,
        .stApp[data-theme="light"] .sidebar-brand-tagline {{
            color: #706B88 !important;
        }}
        .stApp[data-theme="light"] .sidebar-brand-container {{
            border-bottom: 1px solid #EFEAF9 !important;
        }}
        .stApp[data-theme="light"] section[data-testid="stSidebar"] div.st-key-sb_nav div[class*="st-key-nav_item_"] div[data-testid="stButton"] > button:hover::before {{
            background-color: #6D28D9 !important;
        }}
        .stApp[data-theme="light"] .st-key-sb_footer {{
            padding-top: 6px !important;
        }}
        .stApp[data-theme="light"] .sidebar-guest-text {{
            color: #5A5573 !important;
            font-weight: 500 !important;
        }}
        .stApp[data-theme="light"] section[data-testid="stSidebar"] .st-key-sb_footer div[data-testid="stButton"] > button {{
            box-shadow: 0 2px 6px rgba(76, 43, 145, 0.06) !important;
            font-weight: 600 !important;
        }}

        /* Light Sidebar Expand & Collapse trigger colors */
        .stApp[data-theme="light"] [data-testid="stSidebarCollapseButton"],
        .stApp[data-theme="light"] [data-testid="stSidebarCollapseButton"] button,
        .stApp[data-theme="light"] [data-testid="stSidebarCollapseButton"] span,
        .stApp[data-theme="light"] [data-testid="stSidebarCollapseButton"] [data-testid="stIconMaterial"],
        .stApp[data-theme="light"] [data-testid="stSidebarCollapseButton"] svg {{
            color: var(--text-secondary, #4B4A63) !important;
            fill: currentColor !important;
            opacity: 1 !important;
        }}
        .stApp[data-theme="light"] [data-testid="stSidebarCollapseButton"] button:hover {{
            background: #F5F3FF !important;
            color: var(--accent-text, #6D28D9) !important;
        }}
        .stApp[data-theme="light"] [data-testid="stExpandSidebarButton"] {{
            opacity: 1 !important;
            visibility: visible !important;
        }}
        .stApp[data-theme="light"] [data-testid="stExpandSidebarButton"] button,
        .stApp[data-theme="light"] header[data-testid="stHeader"] button[data-testid="stExpandSidebarButton"] {{
            background: #FFFFFF !important;
            background-color: #FFFFFF !important;
            border-color: #CBD5E1 !important;
            color: #1E293B !important;
            box-shadow: 0 1px 4px rgba(15, 23, 42, 0.08) !important;
        }}
        .stApp[data-theme="light"] [data-testid="stExpandSidebarButton"] svg,
        .stApp[data-theme="light"] [data-testid="stExpandSidebarButton"] span {{
            color: #1E293B !important;
            fill: currentColor !important;
        }}
        .stApp[data-theme="light"] [data-testid="stExpandSidebarButton"] button:hover {{
            background: #F5F3FF !important;
            background-color: #F5F3FF !important;
            border-color: #7C3AED !important;
            color: #5B21B6 !important;
        }}
        .stApp[data-theme="light"] [data-testid="stExpandSidebarButton"] button:focus-visible {{
            outline-color: #6D28D9 !important;
        }}

        /* Light File Uploader Chip, Delete, & Borderless Icon colors */
        .stApp[data-theme="light"] [data-testid="stFileUploader"] [data-testid="stFileUploaderFile"],
        .stApp[data-theme="light"] [data-testid="stFileUploader"] [data-testid="stFileChip"] {{
            background: #FFFFFF !important;
            background-color: #FFFFFF !important;
            border-color: #CBD5E1 !important;
            color: var(--text-primary, #1A1633) !important;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06) !important;
        }}
        .stApp[data-theme="light"] [data-testid="stFileUploader"] [data-testid="stFileChip"] > div:first-child {{
            background: #EDE9FE !important;
            background-color: #EDE9FE !important;
            color: #6D28D9 !important;
        }}
        .stApp[data-theme="light"] [data-testid="stFileUploader"] [data-testid="stFileChip"] > div:first-child svg {{
            color: #6D28D9 !important;
            fill: currentColor !important;
        }}
        .stApp[data-theme="light"] [data-testid="stFileUploader"] [data-testid="stFileUploaderFileName"],
        .stApp[data-theme="light"] [data-testid="stFileUploader"] [data-testid="stFileChipName"],
        .stApp[data-theme="light"] [data-testid="stFileUploader"] [data-testid="stFileChipName"] * {{
            color: var(--text-primary, #1A1633) !important;
        }}
        .stApp[data-theme="light"] [data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] small,
        .stApp[data-theme="light"] [data-testid="stFileUploader"] [data-testid="stFileChip"] > div:nth-child(2) > div:last-child {{
            color: var(--text-secondary, #4B4A63) !important;
        }}
        .stApp[data-theme="light"] [data-testid="stFileUploader"] [data-testid="stFileUploaderDeleteBtn"] button,
        .stApp[data-theme="light"] [data-testid="stFileUploader"] [data-testid="stFileChipDeleteBtn"] button {{
            background: #6D28D9 !important;
            background-color: #6D28D9 !important;
            border-color: #5B21B6 !important;
            color: #FFFFFF !important;
            -webkit-text-fill-color: #FFFFFF !important;
            box-shadow: none !important;
        }}
        .stApp[data-theme="light"] [data-testid="stFileUploader"] [data-testid="stFileUploaderDeleteBtn"] button svg,
        .stApp[data-testid="stFileUploader"] [data-testid="stFileChipDeleteBtn"] button svg,
        .stApp[data-theme="light"] [data-testid="stFileUploader"] [data-testid="stFileUploaderDeleteBtn"] button svg *,
        .stApp[data-theme="light"] [data-testid="stFileUploader"] [data-testid="stFileChipDeleteBtn"] button svg * {{
            color: #FFFFFF !important;
            fill: currentColor !important;
        }}
        .stApp[data-theme="light"] [data-testid="stFileUploader"] [data-testid="stFileUploaderDeleteBtn"] button:hover,
        .stApp[data-theme="light"] [data-testid="stFileUploader"] [data-testid="stFileChipDeleteBtn"] button:hover {{
            background: #5B21B6 !important;
            background-color: #5B21B6 !important;
            border-color: #4C1D95 !important;
            color: #FFFFFF !important;
        }}
        .stApp[data-theme="light"] [data-testid="stFileUploader"] [data-testid="stFileUploaderDeleteBtn"] button:hover svg,
        .stApp[data-theme="light"] [data-testid="stFileUploader"] [data-testid="stFileChipDeleteBtn"] button:hover svg {{
            color: #FFFFFF !important;
        }}
        .stApp[data-theme="light"] [data-testid="stFileUploader"] button[data-testid="stBaseButton-borderlessIcon"],
        .stApp[data-theme="light"] [data-testid="stFileUploader"] button[aria-label="Add files"] {{
            background: #6D28D9 !important;
            background-color: #6D28D9 !important;
            border-color: #5B21B6 !important;
            color: #FFFFFF !important;
            -webkit-text-fill-color: #FFFFFF !important;
            box-shadow: 0 2px 6px rgba(109, 40, 217, 0.25) !important;
        }}
        .stApp[data-theme="light"] [data-testid="stFileUploader"] button[data-testid="stBaseButton-borderlessIcon"]:hover,
        .stApp[data-theme="light"] [data-testid="stFileUploader"] button[aria-label="Add files"]:hover {{
            background: #5B21B6 !important;
            background-color: #5B21B6 !important;
            border-color: #4C1D95 !important;
        }}
        .stApp[data-theme="light"] [data-testid="stFileUploader"] button[data-testid="stBaseButton-borderlessIcon"] *,
        .stApp[data-theme="light"] [data-testid="stFileUploader"] button[data-testid="stBaseButton-borderlessIcon"] svg,
        .stApp[data-theme="light"] [data-testid="stFileUploader"] button[data-testid="stBaseButton-borderlessIcon"] [data-testid="stIconMaterial"],
        .stApp[data-theme="light"] [data-testid="stFileUploader"] button[aria-label="Add files"] *,
        .stApp[data-theme="light"] [data-testid="stFileUploader"] button[aria-label="Add files"] [data-testid="stIconMaterial"] {{
            color: #FFFFFF !important;
            -webkit-text-fill-color: #FFFFFF !important;
            fill: currentColor !important;
        }}

        /* Light Dropzone & Accessible Browse/Upload button colors */
        .stApp[data-theme="light"] [data-testid="stFileUploaderDropzone"] {{
            background: #FFFFFF !important;
            background-color: #FFFFFF !important;
            border-color: rgba(109, 40, 217, 0.35) !important;
        }}
        .stApp[data-theme="light"] [data-testid="stFileUploaderDropzone"]:hover {{
            background: #F5F3FF !important;
            border-color: #6D28D9 !important;
        }}
        .stApp[data-theme="light"] [data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"],
        .stApp[data-theme="light"] [data-testid="stFileUploaderDropzone"] button[kind="secondary"] {{
            background: linear-gradient(135deg, #6D28D9 0%, #5B21B6 100%) !important;
            background-color: #6D28D9 !important;
            border-color: #5B21B6 !important;
            color: #FFFFFF !important;
            -webkit-text-fill-color: #FFFFFF !important;
            opacity: 1 !important;
            box-shadow: 0 2px 8px rgba(109, 40, 217, 0.25) !important;
        }}
        .stApp[data-theme="light"] [data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"]:not(:disabled) *,
        .stApp[data-theme="light"] [data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"]:not(:disabled) [data-testid="stIconMaterial"],
        .stApp[data-theme="light"] [data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"]:not(:disabled) svg,
        .stApp[data-theme="light"] [data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"]:not(:disabled) svg *,
        .stApp[data-theme="light"] [data-testid="stFileUploaderDropzone"] button[kind="secondary"]:not(:disabled) *,
        .stApp[data-theme="light"] [data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"] p::before,
        .stApp[data-theme="light"] [data-testid="stFileUploaderDropzone"] button[kind="secondary"] p::before {{
            color: #FFFFFF !important;
            -webkit-text-fill-color: #FFFFFF !important;
            fill: currentColor !important;
            opacity: 1 !important;
        }}
        .stApp[data-theme="light"] [data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"]:not(:disabled) svg[fill="none"],
        .stApp[data-theme="light"] [data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"]:not(:disabled) svg[fill="none"] * {{
            fill: none !important;
            stroke: currentColor !important;
        }}
        .stApp[data-theme="light"] [data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"]:hover:not(:disabled),
        .stApp[data-theme="light"] [data-testid="stFileUploaderDropzone"] button[kind="secondary"]:hover:not(:disabled) {{
            background: linear-gradient(135deg, #5B21B6 0%, #4C1D95 100%) !important;
            background-color: #5B21B6 !important;
            border-color: #4C1D95 !important;
            color: #FFFFFF !important;
        }}
        .stApp[data-theme="light"] [data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"]:active,
        .stApp[data-theme="light"] [data-testid="stFileUploaderDropzone"] button[kind="secondary"]:active {{
            background: #4C1D95 !important;
            background-color: #4C1D95 !important;
            color: #FFFFFF !important;
        }}
        .stApp[data-theme="light"] [data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"]:disabled,
        .stApp[data-theme="light"] [data-testid="stFileUploaderDropzone"] button[kind="secondary"]:disabled {{
            background: #E2E8F0 !important;
            background-image: none !important;
            border-color: #CBD5E1 !important;
            color: #475569 !important;
            box-shadow: none !important;
            opacity: 1 !important;
        }}
        .stApp[data-theme="light"] [data-testid="stFileUploaderDropzone"] button:disabled *,
        .stApp[data-theme="light"] [data-testid="stFileUploaderDropzone"] button:disabled p::before {{
            color: #475569 !important;
        }}

        /* Light Checkboxes & Switches colors */
        .stApp[data-theme="light"] [data-testid="stCheckbox"] label,
        .stApp[data-theme="light"] [data-testid="stCheckbox"]:not(:has(input[role="switch"])) label *,
        .stApp[data-theme="light"] [data-testid="stCheckbox"]:not(:has(input[role="switch"])) label span[data-testid="stMarkdownContainer"] p {{
            color: #0F172A !important;
        }}
        .stApp[data-theme="light"] [data-testid="stCheckbox"]:not(:has(input[role="switch"])) label > span:first-child + div,
        .stApp[data-theme="light"] [data-testid="stCheckbox"] [data-baseweb="checkbox"] > span:first-child {{
            background: #FFFFFF !important;
            background-color: #FFFFFF !important;
            border-color: #94A3B8 !important;
            box-shadow: none !important;
        }}
        .stApp[data-theme="light"] [data-testid="stCheckbox"]:not(:has(input[role="switch"])) label:hover > span:first-child + div {{
            border-color: #6D28D9 !important;
        }}
        .stApp[data-theme="light"] [data-testid="stCheckbox"]:not(:has(input[role="switch"])) label:has(input:checked) > span:first-child + div,
        .stApp[data-theme="light"] [data-testid="stCheckbox"] [data-baseweb="checkbox"] input:checked + div {{
            background: #6D28D9 !important;
            background-color: #6D28D9 !important;
            border-color: #6D28D9 !important;
            color: #FFFFFF !important;
        }}
        .stApp[data-theme="light"] [data-testid="stCheckbox"]:not(:has(input[role="switch"])) label:has(input:checked) > span:first-child + div svg {{
            color: #FFFFFF !important;
            fill: currentColor !important;
        }}
        .stApp[data-theme="light"] [data-testid="stCheckbox"]:has(input[role="switch"]:not(:checked)) > label > div:first-of-type {{
            background: #CBD5E1 !important;
            background-color: #CBD5E1 !important;
            border-color: #94A3B8 !important;
        }}
        .stApp[data-theme="light"] [data-testid="stCheckbox"]:has(input[role="switch"]:not(:checked)) > label > div:first-of-type > div {{
            background: #FFFFFF !important;
            background-color: #FFFFFF !important;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.25) !important;
        }}
        .stApp[data-theme="light"] [data-testid="stCheckbox"]:has(input[role="switch"]:checked) > label > div:first-of-type {{
            background: #6D28D9 !important;
            background-color: #6D28D9 !important;
            border-color: #6D28D9 !important;
        }}
        .stApp[data-theme="light"] [data-testid="stCheckbox"]:has(input[role="switch"]:checked) > label > div:first-of-type > div {{
            background: #FFFFFF !important;
            background-color: #FFFFFF !important;
        }}

        /* Light Widget labels, Inputs, Toolbars, Popovers, Dialog colors */
        .stApp[data-theme="light"] [data-testid="stWidgetLabel"],
        .stApp[data-theme="light"] [data-testid="stWidgetLabel"] p,
        .stApp[data-theme="light"] [data-testid="stWidgetLabel"] span,
        .stApp[data-theme="light"] [data-testid="stWidgetLabel"] label {{
            color: #0F172A !important;
        }}
        .stApp[data-theme="light"] [data-baseweb="input"],
        .stApp[data-theme="light"] [data-baseweb="input"] > div,
        .stApp[data-theme="light"] [data-baseweb="select"] > div,
        .stApp[data-theme="light"] [data-testid="stTextInput"] > div > div,
        .stApp[data-theme="light"] [data-testid="stSelectbox"] > div > div,
        .stApp[data-theme="light"] [data-testid="stDateInput"] > div > div,
        .stApp[data-theme="light"] [data-testid="stNumberInput"] > div,
        .stApp[data-theme="light"] [data-testid="stDateInput"] .react-aria-DateField {{
            background: #FFFFFF !important;
            background-color: #FFFFFF !important;
            border-color: #CBD5E1 !important;
            color: #0F172A !important;
            color-scheme: light !important;
        }}
        .stApp[data-theme="light"] [data-baseweb="input"] input,
        .stApp[data-theme="light"] [data-baseweb="select"] input,
        .stApp[data-theme="light"] [data-baseweb="select"] span,
        .stApp[data-theme="light"] [data-baseweb="select"] div,
        .stApp[data-theme="light"] [data-baseweb="select"] svg,
        .stApp[data-theme="light"] [data-testid="stTextInput"] input,
        .stApp[data-theme="light"] [data-testid="stSelectbox"] input,
        .stApp[data-theme="light"] [data-testid="stSelectbox"] button,
        .stApp[data-theme="light"] [data-testid="stSelectbox"] span,
        .stApp[data-theme="light"] [data-testid="stSelectbox"] svg,
        .stApp[data-theme="light"] [data-testid="stDateInput"] input,
        .stApp[data-theme="light"] [data-testid="stDateInput"] span,
        .stApp[data-theme="light"] [data-testid="stDateInput"] svg,
        .stApp[data-theme="light"] [data-testid="stNumberInput"] input {{
            color: #0F172A !important;
            -webkit-text-fill-color: #0F172A !important;
            fill: currentColor !important;
            opacity: 1 !important;
            color-scheme: light !important;
        }}
        .stApp[data-theme="light"] [data-baseweb="input"] input::placeholder {{
            color: #64748B !important;
            -webkit-text-fill-color: #64748B !important;
        }}
        .stApp[data-theme="light"] [data-testid="stNumberInput"] button {{
            background: #F8FAFC !important;
            background-color: #F8FAFC !important;
            border-left-color: #CBD5E1 !important;
            color: #334155 !important;
        }}
        .stApp[data-theme="light"] [data-testid="stNumberInput"] button svg {{
            color: #334155 !important;
            fill: currentColor !important;
        }}
        .stApp[data-theme="light"] [data-testid="stNumberInput"] button:hover {{
            background: #F5F3FF !important;
            color: #5B21B6 !important;
        }}
        .stApp[data-theme="light"] iframe[title*="streamlit_webrtc"],
        .stApp[data-theme="light"] .st-key-live-camera-stream-card iframe[title*="streamlit_webrtc"] {{
            background: #FFFFFF !important;
            background-color: #FFFFFF !important;
            border-color: #CBD5E1 !important;
        }}
        body:has(.stApp[data-theme="light"]) [data-testid="stSelectboxVirtualDropdown"],
        body:has(.stApp[data-theme="light"]) [data-testid="stSelectboxVirtualDropdown"] ul,
        body:has(.stApp[data-theme="light"]) [data-baseweb="popover"],
        body:has(.stApp[data-theme="light"]) [data-baseweb="popover"] [data-baseweb="menu"],
        body:has(.stApp[data-theme="light"]) [data-baseweb="popover"] [role="listbox"] {{
            background: #FFFFFF !important;
            background-color: #FFFFFF !important;
            border-color: #CBD5E1 !important;
            color: #0F172A !important;
            color-scheme: light !important;
        }}
        body:has(.stApp[data-theme="light"]) [data-testid="stSelectboxVirtualDropdown"] li,
        body:has(.stApp[data-theme="light"]) [data-baseweb="popover"] [role="option"] {{
            color: #0F172A !important;
        }}
        body:has(.stApp[data-theme="light"]) [data-testid="stSelectboxVirtualDropdown"] li:hover,
        body:has(.stApp[data-theme="light"]) [data-testid="stSelectboxVirtualDropdown"] li[aria-selected="true"],
        body:has(.stApp[data-theme="light"]) [data-baseweb="popover"] [role="option"]:hover,
        body:has(.stApp[data-theme="light"]) [data-baseweb="popover"] [aria-selected="true"] {{
            background: #F5F3FF !important;
            color: #5B21B6 !important;
        }}
        .stApp[data-theme="light"] [data-testid="stElementToolbarButtonContainer"] {{
            background: #FFFFFF !important;
            background-color: #FFFFFF !important;
            border-color: #CBD5E1 !important;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.10) !important;
        }}
        .stApp[data-theme="light"] [data-testid="stElementToolbarButtonContainer"] button {{
            background: transparent !important;
            color: #334155 !important;
        }}
        .stApp[data-theme="light"] [data-testid="stElementToolbarButtonContainer"] button svg {{
            color: #334155 !important;
            fill: currentColor !important;
        }}
        .stApp[data-theme="light"] [data-testid="stElementToolbarButtonContainer"] button:hover {{
            background: #F1F5F9 !important;
            color: #5B21B6 !important;
        }}

        /* Light bordered Streamlit containers (color & shadow only; shared Dark sizing) */
        .stApp[data-theme="light"] [class*="st-key-saas-feature-card-"],
        .stApp[data-theme="light"] .st-key-analyze_card_single,
        .stApp[data-theme="light"] .st-key-analyze_card_group,
        .stApp[data-theme="light"] .st-key-single_upload_card,
        .stApp[data-theme="light"] .st-key-group_upload_card {{
            background-color: var(--card-bg) !important;
            background: var(--card-bg) !important;
            border-color: var(--border-color) !important;
        }}
        .stApp[data-theme="light"] [class*="st-key-saas-feature-card-"]:hover,
        .stApp[data-theme="light"] .st-key-analyze_card_single:hover,
        .stApp[data-theme="light"] .st-key-analyze_card_group:hover {{
            border-color: var(--accent-color) !important;
            box-shadow: var(--shadow-card-hover) !important;
        }}

        /* Light Focus Rings, Tabs, Disabled Buttons, Captions, Badges, Accents & Dialog colors */
        .stApp[data-theme="light"] button:focus-visible,
        .stApp[data-theme="light"] a:focus-visible,
        .stApp[data-theme="light"] summary:focus-visible,
        .stApp[data-theme="light"] [role="slider"]:focus-visible,
        body:has(.stApp[data-theme="light"]) [data-testid="stDialog"] button:focus-visible {{
            border-color: #7C3AED !important;
            box-shadow: 0 0 0 3px rgba(124, 58, 237, 0.18) !important;
        }}
        .stApp[data-theme="light"] [data-testid="stTextInput"] > div > div:focus-within,
        .stApp[data-theme="light"] [data-testid="stSelectbox"] > div > div:focus-within,
        .stApp[data-theme="light"] [data-testid="stDateInput"] > div > div:focus-within,
        .stApp[data-theme="light"] [data-testid="stDateInputField"] .react-aria-DateField:focus-within,
        .stApp[data-theme="light"] [data-testid="stNumberInput"] > div:focus-within {{
            border-color: #7C3AED !important;
            box-shadow: 0 0 0 3px rgba(124, 58, 237, 0.15) !important;
        }}
        .stApp[data-theme="light"] [data-testid="stCheckbox"]:not(:has(input[role="switch"])) label:has(input:focus-visible) > span:first-child + div {{
            border-color: #7C3AED !important;
            box-shadow: 0 0 0 3px rgba(124, 58, 237, 0.22) !important;
        }}
        .stApp[data-theme="light"] [data-testid="stTabs"] [role="tab"]:not([aria-selected="true"]),
        .stApp[data-theme="light"] [data-testid="stTabs"] [role="tab"]:not([aria-selected="true"]) *,
        .stApp[data-theme="light"] div.st-key-camera_mode_segmented div[role="radiogroup"] label:not([data-selected="true"]):not(:has(input:checked)) [data-testid="stMarkdownContainer"] p,
        .stApp[data-theme="light"] div.st-key-emotion_mode_segmented div[role="radiogroup"] label:not([data-selected="true"]):not(:has(input:checked)) [data-testid="stMarkdownContainer"] p {{
            color: var(--text-secondary, #4B4A63) !important;
            opacity: 1 !important;
        }}
        .stApp[data-theme="light"] button:disabled,
        .stApp[data-theme="light"] div[class*="st-key-btn_run_"] button:disabled {{
            background: #E2E8F0 !important;
            background-image: none !important;
            background-color: #E2E8F0 !important;
            border-color: #CBD5E1 !important;
            color: #475569 !important;
            opacity: 1 !important;
            box-shadow: none !important;
        }}
        .stApp[data-theme="light"] button:disabled *,
        .stApp[data-theme="light"] div[class*="st-key-btn_run_"] button:disabled * {{
            color: #475569 !important;
        }}
        .stApp[data-theme="light"] .stCaption,
        .stApp[data-theme="light"] [data-testid="stCaptionContainer"],
        .stApp[data-theme="light"] [data-testid="stCaptionContainer"] *,
        .stApp[data-theme="light"] .single-kv-note,
        .stApp[data-theme="light"] .expression-card-desc {{
            color: var(--text-muted, #666580) !important;
        }}
        .stApp[data-theme="light"] .face-card-disclaimer {{
            color: #6B6A85 !important;
            border-top-color: #E7E5F4 !important;
        }}
        .stApp[data-theme="light"] .face-card-disclaimer svg,
        .stApp[data-theme="light"] .face-card-disclaimer .disclaimer-svg {{
            color: #6B6A85 !important;
            stroke: #6B6A85 !important;
        }}
        .stApp[data-theme="light"] .breadcrumb-sep {{
            color: var(--text-muted, #666580) !important;
        }}
        .stApp[data-theme="light"] .camera-title-icon-badge {{
            background: #EDE9FE !important;
            border-color: #C4B5FD !important;
            color: var(--accent-text, #6D28D9) !important;
        }}
        .stApp[data-theme="light"] .camera-title-icon-badge svg {{
            color: var(--accent-text, #6D28D9) !important;
            stroke: var(--accent-text, #6D28D9) !important;
        }}
        .stApp[data-theme="light"] .camera-security-banner .banner-info-icon,
        .stApp[data-theme="light"] .camera-security-banner svg {{
            color: var(--accent-text, #6D28D9) !important;
            stroke: var(--accent-text, #6D28D9) !important;
        }}
        .stApp[data-theme="light"] .live-stream-divider {{
            background: #CBD5E1 !important;
        }}
        .stApp[data-theme="light"] .results-count-badge {{
            background: #F5F3FF !important;
            border-color: #C4B5FD !important;
            color: #5B21B6 !important;
        }}
        .stApp[data-theme="light"] .results-count-badge.badge-live {{
            background: #ECFDF5 !important;
            border-color: #6EE7B7 !important;
            color: #047857 !important;
        }}
        .stApp[data-theme="light"] .results-count-badge.badge-analysing {{
            background: #FFFBEB !important;
            border-color: #FCD34D !important;
            color: #B45309 !important;
        }}
        .stApp[data-theme="light"] .results-count-badge.badge-error {{
            background: #FEF2F2 !important;
            border-color: #FCA5A5 !important;
            color: #B91C1C !important;
        }}
        .stApp[data-theme="light"] .saas-gradient-text {{
            background: linear-gradient(110deg, #8B5CF6 10%, #6D28D9 90%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }}
        .stApp[data-theme="light"] .av-hero-accent,
        .stApp[data-theme="light"] .hub-card-badge,
        .stApp[data-theme="light"] .single-sub-head,
        .stApp[data-theme="light"] .step-card-icon,
        .stApp[data-theme="light"] .about-notice-icon,
        .stApp[data-theme="light"] .eval-td-val,
        .stApp[data-theme="light"] .emotion-face-card.selected .emotion-card-sub {{
            color: #6D28D9 !important;
        }}
        .stApp[data-theme="light"] .emotion-low-conf-tag {{
            background: rgba(245, 158, 11, 0.14) !important;
            color: #B45309 !important;
            border-color: rgba(217, 119, 6, 0.35) !important;
        }}
        .stApp[data-theme="light"] .eval-th {{
            background: #F1F5F9 !important;
        }}
        .stApp[data-theme="light"] .eval-td {{
            border-bottom-color: #E2E8F0 !important;
        }}
        .stApp[data-theme="light"] .eval-tr:hover {{
            background: #F8FAFC !important;
        }}
        .stApp[data-theme="light"] .about-subnav-link:hover {{
            background: #F5F3FF !important;
            color: #5B21B6 !important;
        }}
        .stApp[data-theme="light"] .about-subnav-link.active,
        .stApp[data-theme="light"] .about-subnav-link[data-active="true"] {{
            background: #EDE9FE !important;
            border-color: #C4B5FD !important;
            color: #6D28D9 !important;
        }}
        body:has(.stApp[data-theme="light"]) [data-testid="stDialog"] {{
            background: rgba(15, 23, 42, 0.35) !important;
            color-scheme: light !important;
        }}
        body:has(.stApp[data-theme="light"]) [data-testid="stDialog"] > div:has(> section[role="dialog"]),
        body:has(.stApp[data-theme="light"]) div:has(> section[role="dialog"]) {{
            background: #FFFFFF !important;
            background-color: #FFFFFF !important;
            border-color: #C4B5FD !important;
            box-shadow: 0 20px 50px rgba(15, 23, 42, 0.18) !important;
            color: #0F172A !important;
        }}
        body:has(.stApp[data-theme="light"]) section[role="dialog"],
        body:has(.stApp[data-theme="light"]) section[role="dialog"] h2,
        body:has(.stApp[data-theme="light"]) section[role="dialog"] [data-testid="stMarkdownContainer"] p {{
            color: #0F172A !important;
        }}
        .stApp[data-theme="light"] div.st-key-delete_history_all div[data-testid="stButton"] > button:disabled {{
            background: #FEE2E2 !important;
            background-color: #FEE2E2 !important;
            background-image: none !important;
            border-color: #FCA5A5 !important;
            color: rgba(185, 28, 28, 0.65) !important;
            opacity: 1 !important;
        }}
        .stApp[data-theme="light"] div.st-key-delete_history_all div[data-testid="stButton"] > button:not(:disabled) {{
            background: #DC2626 !important;
            background-color: #DC2626 !important;
            border-color: #B91C1C !important;
            color: #FFFFFF !important;
        }}
        .stApp[data-theme="light"] div.st-key-delete_history_all div[data-testid="stButton"] > button:not(:disabled):hover {{
            background: #B91C1C !important;
            background-color: #B91C1C !important;
            border-color: #991B1B !important;
            color: #FFFFFF !important;
        }}

        /* Home-only layout and palette refinements from the dashboard reference (sidebar inherits global system). */
        .stApp:has(.st-key-page_root_home .av-page-ready[data-route="home"]) .stMainBlockContainer.block-container,
        .stApp:has(.st-key-page_root_home .av-page-ready[data-route="home"]) [data-testid="stMainBlockContainer"],
        .stApp:has(.st-key-page_root_home .av-page-ready[data-route="home"]) [data-testid="stAppViewContainer"] .block-container,
        .stApp:has(.av-route-intent[data-target-route="home"]):has(.st-key-page_root_home .av-page-ready[data-route="home"]) .stMainBlockContainer.block-container,
        .stApp:has(.av-route-intent[data-target-route="home"]):has(.st-key-page_root_home .av-page-ready[data-route="home"]) [data-testid="stMainBlockContainer"],
        .stApp:has(.av-route-intent[data-target-route="home"]):has(.st-key-page_root_home .av-page-ready[data-route="home"]) [data-testid="stAppViewContainer"] .block-container {{
            max-width: 1450px !important;
            padding: var(--home-page-pad) clamp(22px, 1.8vw, 34px) !important;
            min-height: 100vh !important;
            min-height: 100dvh !important;
            box-sizing: border-box !important;
            --home-page-pad: clamp(12px, 1.8dvh, 20px);
            --home-section-gap: 1.2rem;
            --home-heading-gap: clamp(8px, 1dvh, 12px);
            position: relative !important;
            z-index: 1 !important;
        }}
        .st-key-page_root_home {{
            display: grid !important;
            grid-template-columns: minmax(0, 1fr) !important;
            grid-template-rows: auto minmax(min-content, 1.25fr) minmax(min-content, 1.5fr) minmax(min-content, .8fr) minmax(min-content, .8fr) !important;
            gap: var(--home-section-gap) !important;
            min-height: calc(100vh - var(--page-top-inset) - var(--home-page-pad)) !important;
            min-height: calc(100dvh - var(--page-top-inset) - var(--home-page-pad)) !important;
            align-items: stretch !important;
        }}
        .st-key-page_root_home > * {{ min-width: 0 !important; }}
        .st-key-page_root_home [data-testid="stElementContainer"]:has(.home-section, .saas-hero-layout),
        .st-key-page_root_home [data-testid="stElementContainer"]:has(.home-section, .saas-hero-layout) > .stMarkdown,
        .st-key-page_root_home .stMarkdown:has(.home-section, .saas-hero-layout) > div,
        .st-key-page_root_home [data-testid="stMarkdownContainer"]:has(> .home-section, > .saas-hero-layout) {{
            display: flex !important;
            flex-direction: column !important;
            flex: 1 1 auto !important;
        }}
        .st-key-page_root_home .home-section {{
            display: flex !important;
            flex-direction: column !important;
            gap: var(--home-heading-gap) !important;
            flex: 1 1 auto !important;
            min-width: 0 !important;
        }}
        /* Let each section reserve its real height; use one gap between sections. */
        .st-key-page_root_home [data-testid="stMarkdownContainer"],
        .stApp .st-key-page_root_home .header-breadcrumb {{
            margin: 0 !important;
        }}
        .stApp:not([data-theme="light"]):has(.st-key-page_root_home .av-page-ready[data-route="home"]),
        .stApp:not([data-theme="light"]):has(.av-route-intent[data-target-route="home"]):has(.st-key-page_root_home .av-page-ready[data-route="home"]) {{
            --app-bg: #171321; --card-bg: #1C1828;
            --card-hover-bg: #241E33; --btn-hover-bg: #392C50;
            --primary-text: #F5F2FA; --secondary-text: #C4BBD1; --muted-text: #A59BB8;
            --text-primary: #F5F2FA; --text-secondary: #C4BBD1; --text-muted: #A59BB8;
            --border-color: #3D354D; --border-subtle: rgba(198,176,236,.10);
            --accent-color: #9360EB; --accent-purple: #A879F5; --accent-glow: rgba(147,96,235,.16);
            --badge-bg: rgba(147,96,235,.16); --badge-border: rgba(168,121,245,.30);
            --model-panel-bg: rgba(28,24,40,.92);
            --shadow-card-hover: 0 5px 18px rgba(5,3,14,.20);
        }}
        .stApp:not([data-theme="light"]):has(.st-key-page_root_home .av-page-ready[data-route="home"]) [data-testid="stMain"],
        .stApp:not([data-theme="light"]):has(.av-route-intent[data-target-route="home"]):has(.st-key-page_root_home .av-page-ready[data-route="home"]) [data-testid="stMain"] {{
            background: #171321 url("{home_waves_data_uri}") no-repeat center / 100% 100% fixed !important;
        }}

        .stApp:not([data-theme="light"]):has(.st-key-page_root_home) .st-key-saas-hero-card {{
            background: linear-gradient(112deg,#241B38 0%,#2B2042 70%,#352452 100%) !important;
            border-color: rgba(147,96,235,.25) !important;
        }}
        .stApp:has(.st-key-page_root_home) [data-testid*="st-key-saas-hero-card"],
        .stApp:has(.st-key-page_root_home) .st-key-saas-hero-card {{
            height: 100% !important; min-height: clamp(134px,18dvh,190px) !important;
            margin: 0 !important; padding: clamp(16px,1.65vw,28px) !important;
            border-radius: 14px !important; box-sizing: border-box !important;
        }}
        .stApp:has(.st-key-page_root_home) .saas-hero-glow {{
            width: 360px !important; height: 220px !important; top: auto !important; right: 0 !important; bottom: -110px !important;
            background: radial-gradient(ellipse at 60% 40%,rgba(147,96,235,.18),transparent 72%) !important;
        }}
        .stApp:has(.st-key-page_root_home) .saas-hero-layout {{
            display: grid !important; grid-template-columns: minmax(0,1fr) clamp(170px,17vw,235px) !important;
            align-items: center !important; gap: clamp(12px,1.5vw,22px) !important; width: 100% !important; height: 100% !important; flex: 1 1 auto !important;
        }}
        .stApp:has(.st-key-page_root_home) .saas-hero-content {{ width: 100% !important; max-width: 840px !important; justify-content: center !important; }}
        .stApp:has(.st-key-page_root_home) .saas-hero-title {{ font-size: clamp(32px,2.35vw,38px) !important; line-height: 1.12 !important; margin-bottom: 6px !important; }}
        .stApp:has(.st-key-page_root_home) .saas-hero-subtitle {{ font-size: clamp(15px,1.05vw,17px) !important; margin-bottom: 8px !important; }}
        .stApp:has(.st-key-page_root_home) .saas-hero-desc {{ font-size: clamp(12px,.92vw,14px) !important; line-height: 1.45 !important; }}
        .stApp:has(.st-key-page_root_home) .saas-hero-art {{ width: 100% !important; display: flex !important; align-items: center !important; justify-content: center !important; pointer-events: none !important; }}
        .stApp:has(.st-key-page_root_home) .hero-people {{ display:block !important; width:100% !important; max-width:100% !important; max-height:clamp(100px,14dvh,160px) !important; height:auto !important; object-fit:contain !important; object-position:center !important; }}

        .stApp:has(.st-key-page_root_home) div[data-testid="stHorizontalBlock"]:has([data-testid*="saas-feature-card-"]),
        .stApp:has(.st-key-page_root_home) div[data-testid="stHorizontalBlock"]:has([class*="saas-feature-card-"]) {{
            flex-wrap: nowrap !important; gap: clamp(12px,1.15vw,18px) !important; margin-bottom: 0 !important;
        }}
        .stApp:has(.st-key-page_root_home) div[data-testid="stHorizontalBlock"]:has([data-testid*="saas-feature-card-"]) > div[data-testid="stColumn"],
        .stApp:has(.st-key-page_root_home) div[data-testid="stHorizontalBlock"]:has([class*="saas-feature-card-"]) > div[data-testid="stColumn"] {{
            flex: 1 1 0 !important; width: 25% !important; min-width: 0 !important; margin-bottom: 0 !important;
        }}
        .stApp:has(.st-key-page_root_home) [data-testid*="saas-feature-card-"] > [data-testid="stVerticalBlockBorderWrapper"],
        .stApp:has(.st-key-page_root_home) [class*="saas-feature-card-"] > [data-testid="stVerticalBlockBorderWrapper"] {{ box-shadow:none !important; border-radius:13px !important; }}
        .stApp:has(.st-key-page_root_home) [data-testid*="saas-feature-card-"] [data-testid="stVerticalBlock"],
        .stApp:has(.st-key-page_root_home) [class*="saas-feature-card-"] [data-testid="stVerticalBlock"],
        .stApp:has(.st-key-page_root_home) [data-testid="stVerticalBlock"][class*="st-key-saas-feature-card-"] {{
            min-height: clamp(184px,24dvh,224px) !important;
            height: 100% !important;
            display: flex !important;
            flex-direction: column !important;
            justify-content: space-between !important;
            padding: clamp(14px,1.1vw,18px) !important;
            box-sizing: border-box !important;
            align-self: stretch !important;
            flex: 1 1 100% !important;
        }}
        .stApp:has(.st-key-page_root_home) .feature-icon-badge,
        .stApp:has(.st-key-page_root_home) .model-info-icon-badge {{
            width: clamp(40px,3.05vw,46px) !important; height: clamp(40px,3.05vw,46px) !important;
            min-width: clamp(40px,3.05vw,46px) !important; min-height: clamp(40px,3.05vw,46px) !important;
            max-width: clamp(40px,3.05vw,46px) !important; max-height: clamp(40px,3.05vw,46px) !important;
            margin-bottom: 10px !important; border-radius: 10px !important;
        }}
        .stApp:not([data-theme="light"]):has(.st-key-page_root_home) .feature-icon-badge,
        .stApp:not([data-theme="light"]):has(.st-key-page_root_home) .model-info-icon-badge {{
            background:linear-gradient(145deg,rgba(147,96,235,.24),rgba(74,48,112,.42)) !important;
        }}
        .stApp:has(.st-key-page_root_home) .feature-card-title {{ font-size: clamp(16px,1.18vw,18px) !important; line-height:1.25 !important; min-height:0 !important; margin-bottom:6px !important; }}
        .stApp:has(.st-key-page_root_home) .feature-card-desc {{ font-size: clamp(12px,.92vw,14px) !important; line-height:1.42 !important; min-height:2.84em !important; margin-bottom:12px !important; }}
        .stApp:has(.st-key-page_root_home) :is([data-testid*="st-key-saas-feature-card-"],[class*="st-key-saas-feature-card-"]) [data-testid="stElementContainer"]:has(div[data-testid="stButton"]) {{
            margin-top: auto !important;
            width: 100% !important;
        }}
        .stApp:has(.st-key-page_root_home) :is([data-testid*="st-key-saas-feature-card-"],[class*="st-key-saas-feature-card-"]) div[data-testid="stButton"] > button {{
            min-height:2.84em !important; padding:7px 12px !important; border-radius:9px !important;
        }}

        .stApp:has(.st-key-page_root_home) .model-info-panel {{
            height:auto !important; min-height:66px !important;
            flex:1 1 auto !important; max-height:none !important; margin:0 !important; border-radius:12px !important;
        }}
        .stApp:has(.st-key-page_root_home) .model-info-section {{ gap:clamp(10px,1.1vw,16px) !important; padding:0 clamp(14px,1.7vw,26px) !important; }}
        .stApp:has(.st-key-page_root_home) .model-info-icon-badge {{ margin:0 !important; }}
        .stApp:has(.st-key-page_root_home) .model-info-label {{ font-size:clamp(11px,.82vw,13px) !important; }}
        .stApp:has(.st-key-page_root_home) .model-info-value {{ font-size:clamp(14px,1.02vw,16px) !important; }}
        .stApp:has(.st-key-page_root_home) .how-it-works-title-wrap {{ margin:0 !important; flex:0 0 auto !important; }}
        .stApp:has(.st-key-page_root_home) .how-it-works-heading {{ font-size:clamp(19px,1.35vw,21px) !important; }}
        .stApp:has(.st-key-page_root_home) .how-it-works-container {{
            display:grid !important; grid-template-columns:minmax(0,1fr) 18px minmax(0,1fr) 18px minmax(0,1fr) 18px minmax(0,1fr) !important;
            align-items:stretch !important; flex:1 1 auto !important; min-height:58px !important; gap:clamp(6px,.65vw,10px) !important; margin-bottom:0 !important;
        }}
        .stApp:has(.st-key-page_root_home) .step-card {{
            width:100% !important; min-width:0 !important; height:auto !important; min-height:58px !important; max-height:none !important;
            gap:clamp(6px,.65vw,10px) !important; padding:8px 10px !important; border-radius:12px !important;
        }}
        .stApp:has(.st-key-page_root_home) .step-num-badge {{ width:26px !important; height:26px !important; min-width:26px !important; min-height:26px !important; }}
        .stApp:has(.st-key-page_root_home) .step-icon {{ width:18px !important; height:18px !important; min-width:18px !important; min-height:18px !important; }}
        .stApp:has(.st-key-page_root_home) .step-text {{ min-width:0 !important; font-size:clamp(10px,.79vw,12.5px) !important; line-height:1.2 !important; overflow-wrap:anywhere !important; }}
        .stApp:has(.st-key-page_root_home) .step-arrow {{ width:18px !important; height:auto !important; align-self:stretch !important; }}
        .stApp:has(.st-key-page_root_home) div.st-key-nav_btn_emotion button p {{ white-space:nowrap !important; overflow:visible !important; text-overflow:clip !important; font-size:clamp(12px,.92vw,14px) !important; }}
        .stApp:has(.st-key-page_root_home) div.st-key-nav_btn_emotion button {{ padding-right:8px !important; }}

        @media (max-width: 1200px) {{
            .stApp:has(.st-key-page_root_home) div[data-testid="stHorizontalBlock"]:has([data-testid*="saas-feature-card-"]),
            .stApp:has(.st-key-page_root_home) div[data-testid="stHorizontalBlock"]:has([class*="saas-feature-card-"]) {{ flex-wrap:wrap !important; }}
            .stApp:has(.st-key-page_root_home) div[data-testid="stHorizontalBlock"]:has([data-testid*="saas-feature-card-"]) > div[data-testid="stColumn"],
            .stApp:has(.st-key-page_root_home) div[data-testid="stHorizontalBlock"]:has([class*="saas-feature-card-"]) > div[data-testid="stColumn"] {{
                flex:1 1 calc(50% - 8px) !important; width:calc(50% - 8px) !important; min-width:calc(50% - 8px) !important; margin-bottom:12px !important;
            }}
            .stApp:has(.st-key-page_root_home) .how-it-works-container {{ grid-template-columns:repeat(2,minmax(0,1fr)) !important; gap:10px !important; }}
            .stApp:has(.st-key-page_root_home) .step-arrow {{ display:none !important; }}
        }}
        @media (max-width: 700px) {{
            .stApp:has(.st-key-page_root_home) [data-testid*="st-key-saas-hero-card"],
            .stApp:has(.st-key-page_root_home) .st-key-saas-hero-card {{ height:auto !important; min-height:0 !important; }}
            .stApp:has(.st-key-page_root_home) .saas-hero-layout {{ grid-template-columns:minmax(0,1fr) !important; gap:10px !important; height:auto !important; }}
            .stApp:has(.st-key-page_root_home) .saas-hero-art {{ width:min(52vw,190px) !important; justify-self:end !important; opacity:.88 !important; }}
            .stApp:has(.st-key-page_root_home) .saas-hero-content {{ width:100% !important; max-width:100% !important; }}
            .stApp:has(.st-key-page_root_home) .saas-hero-title {{ font-size:clamp(25px,7vw,32px) !important; }}
            .stApp:has(.st-key-page_root_home) .saas-hero-subtitle {{ font-size:14px !important; }}
            .stApp:has(.st-key-page_root_home) div[data-testid="stHorizontalBlock"]:has([data-testid*="saas-feature-card-"]) > div[data-testid="stColumn"],
            .stApp:has(.st-key-page_root_home) div[data-testid="stHorizontalBlock"]:has([class*="saas-feature-card-"]) > div[data-testid="stColumn"] {{ flex:1 1 100% !important; width:100% !important; min-width:100% !important; }}
            .stApp:has(.st-key-page_root_home) .how-it-works-container {{ grid-template-columns:minmax(0,1fr) !important; }}
            .stApp:has(.st-key-page_root_home) .model-info-panel {{ grid-template-columns:1fr !important; height:auto !important; max-height:none !important; padding:12px 16px !important; gap:8px !important; }}
            .stApp:has(.st-key-page_root_home) .model-info-section {{ padding:4px 0 !important; }}
            .stApp:has(.st-key-page_root_home) .model-info-section:not(:last-child)::after {{ display:none !important; }}
        }}
        .stApp[data-theme="light"]:has(.st-key-page_root_home .av-page-ready[data-route="home"]) [data-testid="stMain"],
        .stApp[data-theme="light"]:has(.av-route-intent[data-target-route="home"]):has(.st-key-page_root_home .av-page-ready[data-route="home"]) [data-testid="stMain"] {{
            background-color: #F7F5FC !important;
            background: url("{home_waves_light_data_uri}") no-repeat center / 100% 100% fixed, #F7F5FC !important;
        }}
        .stApp[data-theme="light"] .st-key-page_root_home .breadcrumb-app {{
            color: #706B88 !important;
        }}
        .stApp[data-theme="light"] .st-key-page_root_home .breadcrumb-sep {{
            color: #CCC5DF !important;
        }}
        .stApp[data-theme="light"] .st-key-page_root_home .breadcrumb-current {{
            color: #181332 !important;
        }}

        /* Light Home Hero Card + Wave + Bottom-Aligned Faces */
        .stApp[data-theme="light"]:has(.st-key-page_root_home) [data-testid*="st-key-saas-hero-card"],
        .stApp[data-theme="light"]:has(.st-key-page_root_home) .st-key-saas-hero-card {{
            background: url("{home_hero_wave_light_data_uri}") no-repeat right bottom / cover, linear-gradient(135deg, #FFFFFF 0%, #FAF8FF 56%, #F3ECFE 100%) !important;
            border: 1px solid #E4DCF7 !important;
            border-radius: 16px !important;
            box-shadow: 0 1px 2px rgba(76, 43, 145, 0.04), 0 8px 24px -4px rgba(109, 40, 217, 0.08) !important;

            overflow: hidden !important;
            position: relative !important;
        }}
        .stApp[data-theme="light"]:has(.st-key-page_root_home) .saas-hero-glow {{
            display: none !important;
        }}
        .stApp[data-theme="light"]:has(.st-key-page_root_home) .saas-hero-title {{
            color: #171330 !important;
        }}
        .stApp[data-theme="light"]:has(.st-key-page_root_home) .saas-gradient-text {{
            background: linear-gradient(90deg, #7C3AED 0%, #6D28D9 60%, #9333EA 100%) !important;
            -webkit-background-clip: text !important;
            background-clip: text !important;
            -webkit-text-fill-color: transparent !important;
        }}
        .stApp[data-theme="light"]:has(.st-key-page_root_home) .saas-hero-subtitle {{
            color: #25203E !important;
        }}
        .stApp[data-theme="light"]:has(.st-key-page_root_home) .saas-hero-desc {{
            color: #5C5775 !important;
        }}
        .stApp[data-theme="light"]:has(.st-key-page_root_home) div[data-testid="stVerticalBlock"][class*="st-key-saas-feature-card-"],
        .stApp[data-theme="light"]:has(.st-key-page_root_home) [data-testid*="saas-feature-card-"] > [data-testid="stVerticalBlockBorderWrapper"],
        .stApp[data-theme="light"]:has(.st-key-page_root_home) [class*="saas-feature-card-"] > [data-testid="stVerticalBlockBorderWrapper"] {{
            background: #FFFFFF !important;
            background-color: #FFFFFF !important;
            border: 1px solid #E8E1F6 !important;
            border-radius: 15px !important;
            box-shadow: 0 1px 3px rgba(76, 43, 145, 0.04), 0 8px 20px -4px rgba(109, 40, 217, 0.07) !important;
        }}
        .stApp[data-theme="light"]:has(.st-key-page_root_home) div[data-testid="stVerticalBlock"][class*="st-key-saas-feature-card-"]:hover,
        .stApp[data-theme="light"]:has(.st-key-page_root_home) [data-testid*="saas-feature-card-"] > [data-testid="stVerticalBlockBorderWrapper"]:hover,
        .stApp[data-theme="light"]:has(.st-key-page_root_home) [class*="saas-feature-card-"] > [data-testid="stVerticalBlockBorderWrapper"]:hover {{
            border-color: #C4B5FD !important;
            box-shadow: 0 12px 28px -6px rgba(109, 40, 217, 0.14), 0 4px 10px -2px rgba(76, 43, 145, 0.06) !important;
        }}
        .stApp[data-theme="light"]:has(.st-key-page_root_home) .feature-icon-badge,
        .stApp[data-theme="light"]:has(.st-key-page_root_home) .model-info-icon-badge {{
            background: #F1EBFE !important;
            border: 1px solid #DFD2FC !important;
            border-radius: 11px !important;
            color: #7025E8 !important;
        }}
        .stApp[data-theme="light"]:has(.st-key-page_root_home) .feature-icon-badge svg,
        .stApp[data-theme="light"]:has(.st-key-page_root_home) .model-info-icon-badge svg {{
            color: #7025E8 !important;
            stroke: #7025E8 !important;
        }}
        .stApp[data-theme="light"]:has(.st-key-page_root_home) .feature-card-title {{
            color: #181332 !important;
        }}
        .stApp[data-theme="light"]:has(.st-key-page_root_home) .feature-card-desc {{
            color: #5B5674 !important;
        }}
        .stApp[data-theme="light"]:has(.st-key-page_root_home) :is([data-testid*="st-key-saas-feature-card-"],[class*="st-key-saas-feature-card-"]) div[data-testid="stButton"] > button,
        .stApp[data-theme="light"]:has(.st-key-page_root_home) :is([data-testid*="st-key-saas-feature-card-"],[class*="st-key-saas-feature-card-"]) div[data-testid="stButton"] > button:focus:not(:focus-visible):not(:hover) {{
            border-radius: 10px !important;
            background: linear-gradient(180deg, #FFFFFF 0%, #FAF8FF 100%) !important;
            border: 1px solid #E5DDF5 !important;
            color: #1C1736 !important;
            box-shadow: 0 2px 6px rgba(76, 43, 145, 0.065), 0 1px 2px rgba(76, 43, 145, 0.04) !important;
        }}
        .stApp[data-theme="light"]:has(.st-key-page_root_home) :is([data-testid*="st-key-saas-feature-card-"],[class*="st-key-saas-feature-card-"]) div[data-testid="stButton"] > button:is(:hover, :focus-visible) {{
            background: #F5F0FF !important;
            border-color: #A78BFA !important;
            color: #4C1D95 !important;
            box-shadow: 0 4px 12px rgba(109, 40, 217, 0.13) !important;
        }}

        /* Light Home Model Info Strip & How it Works Row */
        .stApp[data-theme="light"]:has(.st-key-page_root_home) .model-info-panel {{
            background: #FFFFFF !important;
            border: 1px solid #E8E1F6 !important;
            border-radius: 14px !important;
            box-shadow: 0 2px 6px rgba(76, 43, 145, 0.04), 0 8px 20px -6px rgba(109, 40, 217, 0.07) !important;
        }}
        .stApp[data-theme="light"]:has(.st-key-page_root_home) .model-info-section:not(:last-child)::after {{
            background: #E8E1F6 !important;
        }}
        .stApp[data-theme="light"]:has(.st-key-page_root_home) .model-info-label {{
            color: #706B88 !important;
        }}
        .stApp[data-theme="light"]:has(.st-key-page_root_home) .model-info-value {{
            color: #181332 !important;
        }}
        .stApp[data-theme="light"]:has(.st-key-page_root_home) .purple-bar {{
            background: linear-gradient(180deg, #8B5CF6 0%, #6D28D9 100%) !important;
        }}
        .stApp[data-theme="light"]:has(.st-key-page_root_home) .how-it-works-heading {{
            color: #181332 !important;
        }}
        .stApp[data-theme="light"]:has(.st-key-page_root_home) .step-card {{
            background: rgba(255, 255, 255, 0.96) !important;
            border: 1px solid #E8E1F6 !important;
            border-radius: 13px !important;
            box-shadow: 0 2px 5px rgba(76, 43, 145, 0.04), 0 6px 16px -4px rgba(109, 40, 217, 0.07) !important;
        }}
        .stApp[data-theme="light"]:has(.st-key-page_root_home) .step-num-badge {{
            background: linear-gradient(135deg, #8B5CF6 0%, #6D28D9 100%) !important;
            color: #FFFFFF !important;
            box-shadow: 0 2px 6px rgba(109, 40, 217, 0.28) !important;
        }}
        .stApp[data-theme="light"]:has(.st-key-page_root_home) .step-icon svg,
        .stApp[data-theme="light"]:has(.st-key-page_root_home) .step-svg {{
            color: #7025E8 !important;
            stroke: #7025E8 !important;
        }}
        .stApp[data-theme="light"]:has(.st-key-page_root_home) .step-text {{
            color: #221D3D !important;
        }}
        .stApp[data-theme="light"]:has(.st-key-page_root_home) .step-arrow {{
            color: #8B5CF6 !important;
        }}

        @media (max-width: 1200px) {{
            .st-key-page_root_home {{ grid-template-rows: repeat(5, auto) !important; }}
        }}
        @media (max-width: 700px) {{
            .st-key-page_root_home .saas-hero-layout {{ grid-template-columns: minmax(0, 1fr) !important; }}
            .st-key-page_root_home .st-key-saas-hero-card {{ height:auto !important; }}
        }}

        /* Dark Analyze landing page redesign; scoped to its unique root (sidebar inherits global system). */
        .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) {{
            --az-header-mb: clamp(16px, 2.8dvh, 26px);
            --az-card-min-h: 400px;
            --az-illus-h: 170px;
            --az-copy-pad: 14px 22px 8px;
            --az-copy-p-min-h: 42px;
            --az-tags-mt: 10px;
            --az-cta-pb: 16px;
            --az-cta-h: 50px;
            --az-tools-mt: clamp(16px, 2.6dvh, 24px);
            --az-tools-mb: 10px;
            --az-tool-min-h: 78px;
        }}
        .stApp[data-theme="dark"]:has(.st-key-page_root_analyze_hub .av-page-ready[data-route="analyze_hub"]) [data-testid="stMain"],
        .stApp[data-theme="dark"]:has(.av-route-intent[data-target-route="analyze_hub"]):has(.st-key-page_root_analyze_hub .av-page-ready[data-route="analyze_hub"]) [data-testid="stMain"] {{
            position:relative !important;
            background-color:#151223 !important;
            background-image:radial-gradient(ellipse at 28% 14%,rgba(80,43,126,.18),transparent 34%),radial-gradient(ellipse at 82% 82%,rgba(74,34,118,.13),transparent 30%) !important;
            overflow-x:clip !important;
            overflow-y:auto !important;
        }}
        .stApp[data-theme="dark"]:has(.st-key-page_root_analyze_hub .av-page-ready[data-route="analyze_hub"]) .stMainBlockContainer.block-container,
        .stApp[data-theme="dark"]:has(.st-key-page_root_analyze_hub .av-page-ready[data-route="analyze_hub"]) [data-testid="stMainBlockContainer"],
        .stApp[data-theme="dark"]:has(.st-key-page_root_analyze_hub .av-page-ready[data-route="analyze_hub"]) [data-testid="stAppViewContainer"] .block-container,
        .stApp[data-theme="dark"]:has(.av-route-intent[data-target-route="analyze_hub"]):has(.st-key-page_root_analyze_hub .av-page-ready[data-route="analyze_hub"]) .stMainBlockContainer.block-container,
        .stApp[data-theme="dark"]:has(.av-route-intent[data-target-route="analyze_hub"]):has(.st-key-page_root_analyze_hub .av-page-ready[data-route="analyze_hub"]) [data-testid="stMainBlockContainer"],
        .stApp[data-theme="dark"]:has(.av-route-intent[data-target-route="analyze_hub"]):has(.st-key-page_root_analyze_hub .av-page-ready[data-route="analyze_hub"]) [data-testid="stAppViewContainer"] .block-container {{
            position:relative !important; z-index:1 !important;
            padding: 10px 0 clamp(12px, 2dvh, 22px) !important;
        }}
        .stApp[data-theme="dark"]:has(.st-key-page_root_analyze_hub .av-page-ready[data-route="analyze_hub"]) [data-testid="stMain"]::before,
        .stApp[data-theme="dark"]:has(.st-key-page_root_analyze_hub .av-page-ready[data-route="analyze_hub"]) [data-testid="stMain"]::after,
        .stApp[data-theme="dark"]:has(.av-route-intent[data-target-route="analyze_hub"]):has(.st-key-page_root_analyze_hub .av-page-ready[data-route="analyze_hub"]) [data-testid="stMain"]::before,
        .stApp[data-theme="dark"]:has(.av-route-intent[data-target-route="analyze_hub"]):has(.st-key-page_root_analyze_hub .av-page-ready[data-route="analyze_hub"]) [data-testid="stMain"]::after {{
            content:""; position:fixed; pointer-events:none; z-index:0; right:-42px; width:310px; height:150px;
        }}
        .stApp[data-theme="dark"]:has(.st-key-page_root_analyze_hub .av-page-ready[data-route="analyze_hub"]) [data-testid="stMain"]::before,
        .stApp[data-theme="dark"]:has(.av-route-intent[data-target-route="analyze_hub"]):has(.st-key-page_root_analyze_hub .av-page-ready[data-route="analyze_hub"]) [data-testid="stMain"]::before {{
            top:-38px; border-radius:0 0 0 100%; background:linear-gradient(145deg,rgba(74,35,128,.12),rgba(99,42,164,.32));
            clip-path:ellipse(78% 74% at 100% 0%); filter:drop-shadow(0 0 18px rgba(139,66,221,.16));
        }}
        .stApp[data-theme="dark"]:has(.st-key-page_root_analyze_hub .av-page-ready[data-route="analyze_hub"]) [data-testid="stMain"]::after,
        .stApp[data-theme="dark"]:has(.av-route-intent[data-target-route="analyze_hub"]):has(.st-key-page_root_analyze_hub .av-page-ready[data-route="analyze_hub"]) [data-testid="stMain"]::after {{
            bottom:-72px; background:linear-gradient(330deg,rgba(83,37,145,.38),rgba(53,29,91,.12));
            clip-path:ellipse(75% 70% at 100% 100%); filter:drop-shadow(0 0 20px rgba(139,66,221,.16));
        }}

        .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .st-key-analyze_landing_root {{
            box-sizing:border-box !important; width:100% !important; max-width:1280px !important; margin:0 auto !important;
            padding:0 clamp(20px,2.9vw,52px) !important; position:relative !important; isolation:isolate !important;
            container: analyze-hub / inline-size;
        }}
        .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .st-key-analyze_landing_root > [data-testid="stVerticalBlock"] {{ gap:0 !important; }}
        .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .analyze-landing-header {{
            text-align:center; margin:0 auto var(--az-header-mb); max-width:980px; color:#F5F2FC;
        }}
        .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .analyze-landing-badge {{
            display:inline-flex; align-items:center; justify-content:center; min-height:32px; padding:5px 17px; margin:0 0 8px;
            border-radius:999px; background:rgba(76,48,115,.36); color:#C493F7; font-size:14px; font-weight:700; letter-spacing:.025em;
        }}
        .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .analyze-landing-header h1 {{
            margin:0 0 8px !important; color:#F7F4FC !important; font-size:clamp(28px,min(3.3vw,5.2dvh),48px) !important;
            font-weight:750 !important; line-height:1.15 !important; letter-spacing:-.035em !important;
            background:none !important; -webkit-text-fill-color:#F7F4FC !important;
        }}
        .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .analyze-landing-header h1 .analyze-heading-main {{
            color:#F7F4FC !important; -webkit-text-fill-color:#F7F4FC !important; background:none !important;
        }}
        .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .analyze-landing-header h1 .analyze-heading-highlight {{
            color:#AA67F1; background:linear-gradient(90deg,#B36DF2,#9147E5); -webkit-background-clip:text; background-clip:text; -webkit-text-fill-color:transparent;
        }}
        .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .analyze-landing-header h1 a {{ display:none !important; }}
        .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .analyze-landing-header p {{
            margin:0 !important; color:#D3CBE0 !important; font-size:clamp(14.5px,1.2vw,18px) !important; line-height:1.46 !important;
        }}

        .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) div[data-testid="stHorizontalBlock"]:has(.st-key-analyze_card_single),
        .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) div[data-testid="stHorizontalBlock"]:has(.st-key-analyze_card_group) {{
            align-items:stretch !important; gap:clamp(14px,1.7vw,22px) !important;
        }}
        .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) div[data-testid="stHorizontalBlock"]:has(.st-key-analyze_card_single) > [data-testid="stColumn"],
        .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) div[data-testid="stHorizontalBlock"]:has(.st-key-analyze_card_group) > [data-testid="stColumn"] {{
            display:flex !important; flex-direction:column !important; min-width:0 !important;
        }}
        .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) div[data-testid="stHorizontalBlock"]:has(.st-key-analyze_card_single) > [data-testid="stColumn"] > [data-testid="stVerticalBlock"],
        .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) div[data-testid="stHorizontalBlock"]:has(.st-key-analyze_card_single) [data-testid="stLayoutWrapper"] {{
            flex:1 1 auto !important; display:flex !important; flex-direction:column !important; height:100% !important;
        }}
        .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .st-key-analyze_card_single,
        .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .st-key-analyze_card_group {{
            height:100% !important; min-height:var(--az-card-min-h) !important; padding:0 !important; border:1px solid #44345D !important;
            border-radius:21px !important; background:#191529 !important; overflow:hidden !important;
            box-shadow:0 8px 24px rgba(5,3,13,.12) !important; transition:border-color .18s ease,box-shadow .18s ease !important;
            flex:1 1 auto !important;
        }}
        .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .st-key-analyze_card_single:hover,
        .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .st-key-analyze_card_group:hover {{
            border-color:#72549A !important; box-shadow:0 10px 28px rgba(5,3,13,.17) !important;
        }}
        .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .st-key-analyze_card_single [data-testid="stVerticalBlock"],
        .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .st-key-analyze_card_group [data-testid="stVerticalBlock"] {{
            height:100% !important; min-height:100% !important; gap:0 !important;
        }}
        .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .st-key-analyze_card_single [data-testid="stMarkdown"],
        .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .st-key-analyze_card_group [data-testid="stMarkdown"] {{
            flex:1 1 auto !important; min-height:0 !important; margin:0 !important; padding:0 !important;
        }}
        .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .analysis-option-card-content {{
            display:flex; flex-direction:column; flex:1 1 auto; min-height:0; height:100%; color:#F5F2FC;
        }}
        .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .analysis-illustration-panel {{
            height:var(--az-illus-h); min-height:var(--az-illus-h); display:flex; align-items:center; justify-content:center; position:relative;
            background:radial-gradient(ellipse at 50% 38%,rgba(101,65,145,.23),transparent 62%),linear-gradient(135deg,#241B3D,#201832);
            border-bottom:1px solid #493464;
        }}
        .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .face-detection-frame {{
            width:78px; height:88px; border:1.7px dashed #B08AE8; border-radius:15px; display:flex; align-items:center; justify-content:center;
            position:relative; background:rgba(37,26,58,.22); box-sizing:border-box;
        }}
        .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .face-detection-frame.single-face-frame {{ width:98px; height:102px; border-radius:17px; }}
        .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .face-detection-frame svg {{ width:36px; height:36px; fill:none; stroke:#C3A6F4; stroke-width:1.8; stroke-linecap:round; stroke-linejoin:round; }}
        .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .face-count-pill {{
            position:absolute; z-index:1; top:-14px; left:50%; transform:translateX(-50%); white-space:nowrap; padding:5px 13px;
            border-radius:999px; color:white; background:linear-gradient(100deg,#A85AE9,#7850E6); font-size:12px; font-weight:700; line-height:18px;
            box-shadow:0 3px 12px rgba(119,67,211,.22);
        }}
        .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .group-face-frames {{ display:flex; align-items:center; justify-content:center; gap:10px; position:relative; padding-top:8px; }}
        .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .group-face-frames > .face-count-pill {{ top:-7px; }}
        .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .analysis-option-copy {{
            flex:1 1 auto; display:flex; flex-direction:column; align-items:flex-start; padding:var(--az-copy-pad); min-width:0;
        }}
        .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .analysis-option-copy h2 {{
            margin:0 0 5px !important; color:#F6F2FC !important; font-size:clamp(18px,1.45vw,23px) !important; line-height:1.25 !important; font-weight:700 !important;
        }}
        .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .analysis-option-copy p {{
            margin:0 !important; color:#D2C9DF !important; font-size:clamp(13.5px,1.05vw,15px) !important; line-height:1.42 !important; min-height:var(--az-copy-p-min-h);
        }}
        .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .analysis-feature-tags {{
            display:flex; flex-wrap:wrap; align-items:center; gap:8px; margin-top:var(--az-tags-mt);
        }}
        .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .analysis-feature-tags span {{
            display:inline-flex; align-items:center; min-height:28px; padding:4px 12px; border-radius:999px; color:#EAE4F3;
            background:#30263F; font-size:12px; font-weight:500; line-height:1.25; white-space:normal; text-align:center;
        }}
        .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .st-key-btn_hub_open_single,
        .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .st-key-btn_hub_open_group {{ padding:0 20px var(--az-cta-pb) !important; margin-top:auto !important; }}
        .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .st-key-btn_hub_open_single button,
        .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .st-key-btn_hub_open_group button {{
            min-height:var(--az-cta-h) !important; border:1px solid rgba(154,111,211,.28) !important; border-radius:12px !important;
            background:linear-gradient(105deg,#49336E,#563A80) !important; color:#FFF !important; font-size:15.5px !important; font-weight:700 !important;
            box-shadow:none !important; transition:background .18s ease,border-color .18s ease !important;
        }}
        .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .st-key-btn_hub_open_single button:hover,
        .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .st-key-btn_hub_open_group button:hover {{
            background:linear-gradient(105deg,#563D80,#65448F) !important; border-color:#8D68B8 !important;
        }}
        .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .st-key-btn_hub_open_single button:focus-visible,
        .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .st-key-btn_hub_open_group button:focus-visible {{ outline:2px solid #B98BF3 !important; outline-offset:2px !important; }}

        .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .analyze-other-tools-heading {{
            margin:var(--az-tools-mt) 0 var(--az-tools-mb); color:#C99CF2; font-size:14.5px; font-weight:700; letter-spacing:.035em; line-height:1.3;
        }}
        .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) div[data-testid="stHorizontalBlock"]:has(.st-key-btn_analyze_tool_emotion) {{ gap:clamp(14px,1.7vw,22px) !important; align-items:stretch !important; }}
        .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .st-key-btn_analyze_tool_emotion,
        .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .st-key-btn_analyze_tool_camera {{ width:100% !important; }}
        .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .st-key-btn_analyze_tool_emotion button,
        .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .st-key-btn_analyze_tool_camera button {{
            position:relative !important; display:flex !important; align-items:center !important; justify-content:flex-start !important; gap:15px !important;
            width:100% !important; min-height:var(--az-tool-min-h) !important; padding:12px 44px 12px 18px !important; text-align:left !important;
            border:1px solid #44345D !important; border-radius:19px !important; color:#F5F2FC !important;
            background:linear-gradient(115deg,rgba(35,27,53,.96),rgba(28,23,43,.96)) !important; box-shadow:none !important;
            white-space:normal !important; transition:border-color .18s ease,background .18s ease !important;
        }}
        .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .st-key-btn_analyze_tool_emotion button:hover,
        .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .st-key-btn_analyze_tool_camera button:hover {{
            border-color:#76589B !important; background:linear-gradient(115deg,#2B2140,#241C36) !important;
        }}
        .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .st-key-btn_analyze_tool_emotion button::after,
        .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .st-key-btn_analyze_tool_camera button::after {{
            content:"›"; position:absolute; right:20px; top:50%; transform:translateY(-52%); color:#D8C7F2; font-size:26px; font-weight:400;
        }}
        .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .st-key-btn_analyze_tool_emotion button [data-testid="stMarkdownContainer"],
        .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .st-key-btn_analyze_tool_camera button [data-testid="stMarkdownContainer"] {{
            text-align:left !important; line-height:1.35 !important; white-space:normal !important;
        }}
        .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .st-key-btn_analyze_tool_emotion button p,
        .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .st-key-btn_analyze_tool_camera button p {{
            margin:0 !important; color:#D2C9DF !important; font-size:14px !important; line-height:1.4 !important;
        }}
        .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .st-key-btn_analyze_tool_emotion button strong,
        .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .st-key-btn_analyze_tool_camera button strong {{
            color:#F5F2FC !important; font-size:clamp(15.5px,1.2vw,17px) !important; font-weight:700 !important;
        }}
        .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .st-key-btn_analyze_tool_emotion button span:has(> [data-testid="stIconMaterial"]),
        .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .st-key-btn_analyze_tool_camera button span:has(> [data-testid="stIconMaterial"]) {{
            flex:0 0 46px !important; display:inline-flex !important; align-items:center !important; justify-content:center !important;
            width:46px !important; min-width:46px !important; height:46px !important; min-height:46px !important;
            border-radius:12px !important; background:linear-gradient(145deg,#684095,#4A2E71) !important;
        }}
        .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .st-key-btn_analyze_tool_emotion button [data-testid="stIconMaterial"],
        .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .st-key-btn_analyze_tool_camera button [data-testid="stIconMaterial"] {{
            display:inline-flex !important; align-items:center !important; justify-content:center !important;
            width:25px !important; height:25px !important; color:#E5D4FF !important; font-size:25px !important; line-height:1 !important;
        }}

        /* Viewport-Height Adaptation: Preserves 80% zoom look above 870px height; fits 90% & 100% laptop viewports cleanly */
        @media (min-width: 701px) and (max-height: 870px) {{
            .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) {{
                --az-header-mb: 16px;
                --az-card-min-h: 0px;
                --az-illus-h: clamp(118px, 16.5dvh, 144px);
                --az-copy-pad: 12px 20px 8px;
                --az-copy-p-min-h: 0px;
                --az-tags-mt: 8px;
                --az-cta-pb: 14px;
                --az-cta-h: 46px;
                --az-tools-mt: 16px;
                --az-tools-mb: 8px;
                --az-tool-min-h: 68px;
            }}
            .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .analyze-landing-badge {{
                min-height: 28px; padding: 4px 15px; margin-bottom: 6px; font-size: 13px;
            }}
            .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .analyze-landing-header h1 {{
                margin-bottom: 5px !important;
            }}
            .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .face-detection-frame {{
                width: 68px; height: 78px; border-radius: 13px;
            }}
            .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .face-detection-frame.single-face-frame {{
                width: 84px; height: 90px; border-radius: 15px;
            }}
            .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .face-detection-frame svg {{
                width: 30px; height: 30px;
            }}
        }}
        @media (min-width: 701px) and (max-height: 750px) {{
            .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) {{
                --az-header-mb: 12px;
                --az-illus-h: 112px;
                --az-copy-pad: 10px 18px 6px;
                --az-tags-mt: 6px;
                --az-cta-pb: 12px;
                --az-cta-h: 44px;
                --az-tools-mt: 12px;
                --az-tools-mb: 6px;
                --az-tool-min-h: 64px;
            }}
            .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .face-detection-frame {{
                width: 62px; height: 70px;
            }}
            .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .face-detection-frame.single-face-frame {{
                width: 78px; height: 82px;
            }}
            .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .face-count-pill {{
                padding: 3px 11px; font-size: 11.5px; line-height: 16px;
            }}
        }}

        @container analyze-hub (max-width: 720px) {{
            .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) div[data-testid="stHorizontalBlock"]:has(.st-key-analyze_card_single),
            .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) div[data-testid="stHorizontalBlock"]:has(.st-key-analyze_card_group),
            .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) div[data-testid="stHorizontalBlock"]:has(.st-key-btn_analyze_tool_emotion) {{
                flex-wrap:wrap !important; gap:14px !important;
            }}
            .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) div[data-testid="stHorizontalBlock"]:has(.st-key-analyze_card_single) > [data-testid="stColumn"],
            .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) div[data-testid="stHorizontalBlock"]:has(.st-key-analyze_card_group) > [data-testid="stColumn"],
            .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) div[data-testid="stHorizontalBlock"]:has(.st-key-btn_analyze_tool_emotion) > [data-testid="stColumn"] {{
                flex:1 1 100% !important; width:100% !important; min-width:100% !important;
            }}
            .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .st-key-analyze_card_single,
            .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .st-key-analyze_card_group {{ height:auto !important; min-height:0 !important; }}
            .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .analysis-option-copy {{ padding:14px 18px 10px !important; min-height:0 !important; }}
            .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .analysis-option-copy p {{ min-height:0 !important; }}
        }}
        @media (max-width: 900px) {{
            .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .st-key-analyze_landing_root {{ padding-left:18px !important; padding-right:18px !important; }}
            .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .analysis-feature-tags {{ gap:6px !important; }}
            .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .analysis-feature-tags span {{ padding-left:10px !important; padding-right:10px !important; }}
        }}
        @media (max-width: 700px) {{
            .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .st-key-analyze_landing_root {{ padding:8px 14px 0 !important; }}
            .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .analyze-landing-header {{ margin-bottom:20px !important; }}
            .stApp[data-theme="dark"]:has(.st-key-analyze_landing_root) .analyze-landing-header h1 {{ font-size:clamp(26px,7.5vw,36px) !important; }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )

# ============================================================
# PATHS
# ============================================================

BASE_DIR = PROJECT_ROOT
ACTIVE_REGISTRY_ID = MODEL_REGISTRY.get("default_age_gender_model", "gra_net_compact")
GRA_REGISTRY_MODEL = MODEL_REGISTRY["models"]["gra_net_compact"]
MODEL_PATH = resolve_model_path(BASE_DIR, GRA_REGISTRY_MODEL)
DATA_DIR = BASE_DIR / "data"
MAX_UPLOAD_BYTES = APP_CONFIG.max_upload_bytes
MAX_IMAGE_PIXELS = APP_CONFIG.max_image_pixels
MAX_FACES = APP_CONFIG.max_faces


def load_uploaded_image(uploaded_file):
    """Decode supported uploads in memory, stripping metadata and applying EXIF orientation."""
    try:
        return decode_image(uploaded_file.getvalue(), max_bytes=MAX_UPLOAD_BYTES, max_pixels=MAX_IMAGE_PIXELS)
    except ImageValidationError as exc:
        st.error(str(exc))
        return None


# ============================================================
# CUSTOM CSS
# ============================================================

# Global styles and theme CSS variables are defined in the primary design system block above.

theme_card_border_css = """
    .stApp[data-theme="light"] .st-key-theme_light button { border: 2px solid #7735E8 !important; box-shadow: 0 0 0 2px rgba(119, 53, 232, 0.14) !important; }
    .stApp[data-theme="light"] .st-key-theme_dark button { border: 1px solid #DFD2F7 !important; }
    .stApp:not([data-theme="light"]) .st-key-theme_light button { border: 1px solid #443258 !important; }
    .stApp:not([data-theme="light"]) .st-key-theme_dark button { border: 2px solid #9560E8 !important; box-shadow: 0 0 0 2px rgba(149, 96, 232, 0.20) !important; }
"""
st.markdown(
    f"""
    <style>
    :root {{
        --av-tab-inactive: #cbd5e1;
        --av-tab-active: #c4b5fd;
        --av-tab-divider: #475569;
    }}
    :root[data-theme="light"] {{
        --av-tab-inactive: #334155;
        --av-tab-active: #6d3fea;
        --av-tab-divider: #cbd5e1;
    }}
    .stApp .st-key-live-camera-tabs [data-testid="stTabs"] [role="tablist"],
    .stApp .st-key-emotion-page-tabs [data-testid="stTabs"] [role="tablist"] {{
        display: flex !important;
        flex-wrap: nowrap !important;
        align-items: stretch !important;
        gap: 1.25rem !important;
        border-bottom: 1px solid var(--av-tab-divider) !important;
    }}
    .stApp .st-key-live-camera-tabs [data-testid="stTabs"] [role="tab"],
    .stApp .st-key-emotion-page-tabs [data-testid="stTabs"] [role="tab"] {{
        color: var(--av-tab-inactive) !important;
        opacity: 1 !important;
        background: transparent !important;
        border: 0 !important;
        border-bottom: 2px solid transparent !important;
        border-radius: 0 !important;
        box-shadow: none !important;
    }}
    .stApp .st-key-live-camera-tabs [data-testid="stTabs"] [role="tab"] *,
    .stApp .st-key-emotion-page-tabs [data-testid="stTabs"] [role="tab"] *,
    .stApp .st-key-live-camera-tabs [data-testid="stTabs"] [role="tab"]:hover,
    .stApp .st-key-emotion-page-tabs [data-testid="stTabs"] [role="tab"]:hover {{
        color: var(--av-tab-inactive) !important;
        opacity: 1 !important;
        background: transparent !important;
    }}
    .stApp .st-key-live-camera-tabs [data-testid="stTabs"] [role="tab"][aria-selected="true"],
    .stApp .st-key-emotion-page-tabs [data-testid="stTabs"] [role="tab"][aria-selected="true"] {{
        color: var(--av-tab-active) !important;
        background: transparent !important;
        border-bottom: 2px solid var(--av-tab-active) !important;
    }}
    .stApp .st-key-live-camera-tabs [data-testid="stTabs"] [role="tab"][aria-selected="true"] *,
    .stApp .st-key-emotion-page-tabs [data-testid="stTabs"] [role="tab"][aria-selected="true"] * {{
        color: var(--av-tab-active) !important;
    }}

    /* ================================================================
       Settings Page (AGEVISION-SETTINGS-REBUILD-01)
       ================================================================ */

    /* Full-width stacked container inside stMainBlockContainer (22px vertical card gap) */
    .stApp .st-key-settings-page-container {{
        max-width: 100% !important;
        width: 100% !important;
        min-width: 0 !important;
        margin: 0 !important;
        display: flex !important;
        flex-direction: column !important;
        gap: 22px !important;
        box-sizing: border-box !important;
    }}

    .settings-page-header {{
        margin: 0 0 20px 0 !important;
        width: 100% !important;
        max-width: 100% !important;
        min-width: 0 !important;
        box-sizing: border-box !important;
    }}

    .settings-title {{
        font-size: clamp(2rem, 2.35vw, 2.35rem) !important;
        font-weight: 750 !important;
        color: var(--primary-text) !important;
        letter-spacing: -0.025em !important;
        margin: 0 0 6px 0 !important;
        line-height: 1.18 !important;
    }}

    .settings-subtitle {{
        font-size: 15px !important;
        color: var(--secondary-text, var(--muted-text)) !important;
        margin: 0 !important;
        line-height: 1.5 !important;
    }}

    /* Card styling: 16px radius, 1px border, 24px 28px padding */
    .stApp .st-key-settings-card-appearance,
    .stApp .st-key-settings-card-privacy,
    .stApp .st-key-settings-card-model {{
        background: var(--card-bg, #1B1628) !important;
        border: 1px solid var(--border-color, #443258) !important;
        border-radius: 16px !important;
        padding: 24px 28px !important;
        box-sizing: border-box !important;
        width: 100% !important;
        box-shadow: var(--sp-card-shadow, 0 6px 20px rgba(0, 0, 0, 0.22)) !important;
    }}

    .settings-card-heading {{
        font-size: 19.5px !important;
        font-weight: 700 !important;
        color: var(--primary-text) !important;
        margin: 0 0 18px 0 !important;
        line-height: 1.3 !important;
    }}

    .settings-divider {{
        height: 1px !important;
        background: var(--border-color, #352A46) !important;
        margin: 14px 0 !important;
        width: 100% !important;
    }}

    /* Theme preview cards (side by side buttons) */
    .stApp .st-key-theme_light button[data-testid*="Button"],
    .stApp .st-key-theme_light button {{
        position: relative !important;
        min-height: 112px !important;
        height: 112px !important;
        border-radius: 14px !important;
        background: #F7F4FD !important;
        display: flex !important;
        flex-direction: column !important;
        justify-content: flex-end !important;
        align-items: flex-start !important;
        padding: 16px 20px !important;
        cursor: pointer !important;
        text-align: left !important;
        box-sizing: border-box !important;
        transition: border-color 0.15s ease, box-shadow 0.15s ease, background-color 0.15s ease !important;
    }}

    .stApp .st-key-theme_dark button[data-testid*="Button"],
    .stApp .st-key-theme_dark button {{
        position: relative !important;
        min-height: 112px !important;
        height: 112px !important;
        border-radius: 14px !important;
        background: #211B30 !important;
        display: flex !important;
        flex-direction: column !important;
        justify-content: flex-end !important;
        align-items: flex-start !important;
        padding: 16px 20px !important;
        cursor: pointer !important;
        text-align: left !important;
        box-sizing: border-box !important;
        transition: border-color 0.15s ease, box-shadow 0.15s ease, background-color 0.15s ease !important;
    }}

    .stApp .st-key-theme_light button > div,
    .stApp .st-key-theme_dark button > div {{
        justify-content: flex-start !important;
        text-align: left !important;
        width: 100% !important;
    }}

    .stApp .st-key-theme_light button p,
    .stApp .st-key-theme_light button span {{
        color: #191331 !important;
        -webkit-text-fill-color: #191331 !important;
        font-size: 15px !important;
        font-weight: 600 !important;
        margin: 0 !important;
        line-height: 1.2 !important;
    }}

    .stApp .st-key-theme_dark button p,
    .stApp .st-key-theme_dark button span {{
        color: #F5F0FF !important;
        -webkit-text-fill-color: #F5F0FF !important;
        font-size: 15px !important;
        font-weight: 600 !important;
        margin: 0 !important;
        line-height: 1.2 !important;
    }}

    .stApp .st-key-theme_light button:hover,
    .stApp .st-key-theme_light button:focus,
    .stApp .st-key-theme_light button:active {{
        background: #FFFFFF !important;
        color: #191331 !important;
    }}

    .stApp .st-key-theme_dark button:hover,
    .stApp .st-key-theme_dark button:focus,
    .stApp .st-key-theme_dark button:active {{
        background: #272039 !important;
        color: #F5F0FF !important;
    }}

    /* Preview bars at top-left */
    .stApp .st-key-theme_light button::before {{
        content: "" !important;
        position: absolute !important;
        top: 18px !important;
        left: 20px !important;
        width: 28px !important;
        height: 8px !important;
        border-radius: 4px !important;
        background: #191331 !important;
        box-shadow: 36px 0 0 0 #7735E8 !important;
    }}

    .stApp .st-key-theme_dark button::before {{
        content: "" !important;
        position: absolute !important;
        top: 18px !important;
        left: 20px !important;
        width: 28px !important;
        height: 8px !important;
        border-radius: 4px !important;
        background: #F5F0FF !important;
        box-shadow: 36px 0 0 0 #9560E8 !important;
    }}

    /* Active theme borders */
    {theme_card_border_css}

    /* Privacy Rows & Toggles */
    .settings-row-text {{
        display: flex !important;
        flex-direction: column !important;
        gap: 4px !important;
    }}

    .settings-row-title {{
        font-size: 15px !important;
        font-weight: 600 !important;
        color: var(--primary-text) !important;
        line-height: 1.3 !important;
    }}

    .settings-row-desc {{
        font-size: 13px !important;
        color: var(--muted-text) !important;
        line-height: 1.4 !important;
    }}

    .stApp .st-key-toggle_keep_history,
    .stApp .st-key-toggle_expr_default,
    .stApp .st-key-toggle_dev_show_live_timing,
    .stApp .st-key-toggle_keep_history [data-testid="stCheckbox"],
    .stApp .st-key-toggle_expr_default [data-testid="stCheckbox"],
    .stApp .st-key-toggle_dev_show_live_timing [data-testid="stCheckbox"],
    .stApp .st-key-toggle_keep_history label,
    .stApp .st-key-toggle_expr_default label,
    .stApp .st-key-toggle_dev_show_live_timing label {{
        min-height: 44px !important;
        height: 44px !important;
        display: flex !important;
        align-items: center !important;
        justify-content: flex-end !important;
        margin: 0 !important;
    }}

    /* Model Key/Value Rows */
    .settings-model-row {{
        display: flex !important;
        justify-content: space-between !important;
        align-items: center !important;
        padding: 4px 0 !important;
        min-height: 36px !important;
    }}

    .settings-model-key {{
        font-size: 14.5px !important;
        color: var(--muted-text) !important;
        font-weight: 400 !important;
    }}

    .settings-model-value {{
        font-size: 14.5px !important;
        color: var(--primary-text) !important;
        font-weight: 500 !important;
        text-align: right !important;
    }}

    /* ============================================================ */
    /* HOW IT WORKS / ABOUT AI STYLES                               */
    /* ============================================================ */
    .how-it-works-page-header {{
        margin: 0 0 24px 0 !important;
    }}

    .how-it-works-title {{
        font-size: 40px !important;
        font-weight: 700 !important;
        color: var(--primary-text) !important;
        letter-spacing: -0.02em !important;
        margin: 0 0 8px 0 !important;
        line-height: 1.2 !important;
    }}

    .how-it-works-subtitle {{
        font-size: 16px !important;
        color: var(--muted-text) !important;
        margin: 0 !important;
        line-height: 1.6 !important;
        max-width: 720px !important;
    }}

    .stApp .st-key-how-it-works-page-container {{
        max-width: 1100px !important;
        width: 100% !important;
        display: flex !important;
        flex-direction: column !important;
        gap: 24px !important;
        box-sizing: border-box !important;
    }}

    /* Step cards container & columns */
    div[data-testid="stHorizontalBlock"]:has([class*="st-key-step_card_"]) {{
        gap: 16px !important;
        align-items: stretch !important;
    }}

    div[data-testid="stHorizontalBlock"]:has([class*="st-key-step_card_"]) > div[data-testid="stColumn"] {{
        display: flex !important;
        flex-direction: column !important;
    }}

    div[data-testid="stColumn"]:has([class*="st-key-step_card_"]) > div[data-testid="stVerticalBlock"],
    div[data-testid="stColumn"]:has([class*="st-key-step_card_"]) > div[data-testid="stVerticalBlock"] > div,
    .stApp .st-key-step_card_1,
    .stApp .st-key-step_card_2,
    .stApp .st-key-step_card_3 {{
        height: 100% !important;
        display: flex !important;
        flex-direction: column !important;
        flex: 1 1 100% !important;
    }}

    .stApp .st-key-step_card_1,
    .stApp .st-key-step_card_2,
    .stApp .st-key-step_card_3,
    .st-key-step_card_1 > [data-testid="stVerticalBlockBorderWrapper"],
    .st-key-step_card_2 > [data-testid="stVerticalBlockBorderWrapper"],
    .st-key-step_card_3 > [data-testid="stVerticalBlockBorderWrapper"] {{
        background: var(--card-bg, #1A1730) !important;
        border: 1px solid var(--border-color, #2B2745) !important;
        border-radius: 16px !important;
        padding: 24px !important;
        box-sizing: border-box !important;
        box-shadow: none !important;
    }}

    .st-key-step_card_1 [data-testid="stVerticalBlock"],
    .st-key-step_card_2 [data-testid="stVerticalBlock"],
    .st-key-step_card_3 [data-testid="stVerticalBlock"] {{
        gap: 0 !important;
    }}

    .step-card-content {{
        display: flex !important;
        flex-direction: column !important;
        width: 100% !important;
        height: 100% !important;
    }}

    .step-card-top {{
        display: flex !important;
        align-items: center !important;
        justify-content: space-between !important;
        margin-bottom: 20px !important;
    }}

    .step-card-icon {{
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        color: #A78BFA !important;
    }}

    .step-card-step-label {{
        font-size: 12px !important;
        font-weight: 600 !important;
        letter-spacing: 0.08em !important;
        text-transform: uppercase !important;
        color: var(--muted-text, #A8A4C8) !important;
    }}

    .step-card-title {{
        font-size: 18px !important;
        font-weight: 600 !important;
        color: var(--primary-text, #EDEBF7) !important;
        margin: 0 0 10px 0 !important;
        line-height: 1.3 !important;
    }}

    .step-card-desc {{
        font-size: 14px !important;
        color: var(--muted-text, #A8A4C8) !important;
        line-height: 1.6 !important;
        margin: 0 !important;
    }}

    @media (max-width: 900px) {{
        div[data-testid="stHorizontalBlock"]:has([class*="st-key-step_card_"]) {{
            flex-direction: column !important;
            gap: 16px !important;
        }}
        div[data-testid="stHorizontalBlock"]:has([class*="st-key-step_card_"]) > div[data-testid="stColumn"] {{
            width: 100% !important;
            min-width: 100% !important;
        }}
    }}

    /* Notice strip */
    .about-notice-strip {{
        display: flex !important;
        align-items: center !important;
        gap: 14px !important;
        background: var(--input-bg, rgba(255, 255, 255, 0.03)) !important;
        border: 1px solid var(--border-color, #2B2745) !important;
        border-radius: 12px !important;
        padding: 16px 20px !important;
        box-sizing: border-box !important;
        width: 100% !important;
    }}

    .about-notice-icon {{
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        flex-shrink: 0 !important;
        color: #A78BFA !important;
    }}

    .about-notice-text {{
        font-size: 15px !important;
        color: var(--primary-text, #EDEBF7) !important;
        line-height: 1.5 !important;
        margin: 0 !important;
    }}

    /* Features block & chips */
    .about-features-block {{
        display: flex !important;
        flex-direction: column !important;
        width: 100% !important;
        box-sizing: border-box !important;
    }}

    .about-features-heading {{
        font-size: 20px !important;
        font-weight: 600 !important;
        color: var(--primary-text, #EDEBF7) !important;
        margin: 0 0 16px 0 !important;
        line-height: 1.3 !important;
    }}

    .about-chips-wrap {{
        display: flex !important;
        flex-wrap: wrap !important;
        gap: 10px !important;
        align-items: center !important;
        margin-bottom: 14px !important;
    }}

    .feature-chip {{
        display: inline-flex !important;
        align-items: center !important;
        justify-content: center !important;
        background: rgba(139, 92, 246, 0.08) !important;
        border: 1px solid var(--border-subtle, rgba(255, 255, 255, 0.08)) !important;
        border-radius: 999px !important;
        font-size: 14px !important;
        color: var(--primary-text) !important;
        padding: 8px 16px !important;
        min-height: 36px !important;
        line-height: 1.2 !important;
        white-space: nowrap !important;
        box-sizing: border-box !important;
        user-select: none !important;
    }}

    .about-active-model {{
        font-size: 14px !important;
        color: var(--muted-text, #A8A4C8) !important;
        margin: 0 !important;
        line-height: 1.5 !important;
    }}

    /* ============================================================ */
    /* ABOUT AI ALL-IN-ONE & SCROLL STYLES                          */
    /* ============================================================ */
    [data-testid="stMain"],
    section.main {{
        scroll-behavior: smooth !important;
    }}

    .section-anchor,
    .about-section-heading,
    [id^="about-"],
    [id^="settings-"],
    [id="how-it-works"],
    [id="model"],
    [id="expression-model"],
    [id="dataset-training"],
    [id="evaluation"],
    [id="responsible-ai"] {{
        scroll-margin-top: 24px !important;
    }}

    .about-section-container {{
        margin-top: 48px !important;
        padding-top: 32px !important;
        border-top: 1px solid var(--border-color, #2B2745) !important;
        display: flex !important;
        flex-direction: column !important;
        gap: 16px !important;
        box-sizing: border-box !important;
        width: 100% !important;
    }}

    .about-section-heading {{
        font-size: 26px !important;
        font-weight: 700 !important;
        color: var(--primary-text, #EDEBF7) !important;
        letter-spacing: -0.01em !important;
        margin: 0 !important;
        line-height: 1.25 !important;
    }}

    .about-section-intro {{
        font-size: 15px !important;
        color: var(--muted-text, #A8A4C8) !important;
        margin: 0 !important;
        line-height: 1.5 !important;
        max-width: 780px !important;
    }}

    .stApp .st-key-about-model-card,
    .stApp .st-key-about-expression-card,
    .stApp .st-key-about-dataset-card,
    .stApp .st-key-about-responsible-card {{
        background: var(--card-bg, #1A1730) !important;
        border: 1px solid var(--border-color, #2B2745) !important;
        border-radius: 16px !important;
        padding: 24px !important;
        box-sizing: border-box !important;
        width: 100% !important;
    }}

    /* Evaluation Table Styles */
    .eval-table-wrap {{
        width: 100% !important;
        overflow-x: auto !important;
        border: 1px solid var(--border-color, #2B2745) !important;
        border-radius: 12px !important;
        background: var(--card-bg, #1A1730) !important;
        box-sizing: border-box !important;
        margin-bottom: 8px !important;
    }}

    .about-eval-table {{
        width: 100% !important;
        border-collapse: collapse !important;
        font-size: 13.5px !important;
        text-align: left !important;
    }}

    .eval-th {{
        padding: 12px 14px !important;
        background: rgba(255, 255, 255, 0.04) !important;
        color: var(--primary-text, #EDEBF7) !important;
        font-weight: 600 !important;
        border-bottom: 1px solid var(--border-color, #2B2745) !important;
        white-space: nowrap !important;
    }}

    .eval-td {{
        padding: 11px 14px !important;
        color: var(--primary-text, #EDEBF7) !important;
        border-bottom: 1px solid rgba(255, 255, 255, 0.05) !important;
        line-height: 1.4 !important;
    }}

    .eval-tr:last-child .eval-td {{
        border-bottom: none !important;
    }}

    .eval-tr:hover {{
        background: rgba(255, 255, 255, 0.02) !important;
    }}

    .eval-td-id {{
        color: var(--muted-text, #A8A4C8) !important;
        font-size: 12px !important;
        font-family: monospace !important;
    }}

    .eval-td-num {{
        color: var(--muted-text, #A8A4C8) !important;
        white-space: nowrap !important;
    }}

    .eval-td-metric {{
        font-weight: 500 !important;
    }}

    .eval-td-val {{
        color: #A78BFA !important;
        font-weight: 600 !important;
        white-space: nowrap !important;
    }}

    /* Back to top link */
    .back-to-top-wrap {{
        display: flex !important;
        justify-content: flex-end !important;
        padding: 24px 0 16px 0 !important;
        margin-top: 16px !important;
        border-top: 1px solid var(--border-color, #2B2745) !important;
        width: 100% !important;
    }}

    .back-to-top-link {{
        font-size: 13.5px !important;
        font-weight: 500 !important;
        color: var(--accent-color, #A78BFA) !important;
        text-decoration: none !important;
        padding: 6px 14px !important;
        border-radius: 6px !important;
        background: rgba(139, 92, 246, 0.08) !important;
        border: 1px solid rgba(139, 92, 246, 0.2) !important;
        transition: background 0.15s ease !important;
    }}

    .back-to-top-link:hover {{
        background: rgba(139, 92, 246, 0.18) !important;
        text-decoration: none !important;
    }}

    /* Subnav in-page anchor links */
    .about-sidebar-subnav {{
        display: flex !important;
        flex-direction: column !important;
        gap: 2px !important;
        width: 100% !important;
    }}

    .about-subnav-link {{
        display: flex !important;
        align-items: center !important;
        height: 44px !important;
        min-height: 44px !important;
        padding: 0 12px !important;
        border-radius: 8px !important;
        background: transparent !important;
        border: 1px solid transparent !important;
        color: var(--nav-text) !important;
        font-size: 14px !important;
        font-weight: 400 !important;
        line-height: 1.4 !important;
        text-decoration: none !important;
        white-space: nowrap !important;
        overflow: hidden !important;
        text-overflow: ellipsis !important;
        box-sizing: border-box !important;
        width: 100% !important;
        cursor: pointer !important;
        transition: background 0.12s ease, color 0.12s ease !important;
    }}

    .about-subnav-link:hover {{
        background: rgba(255, 255, 255, 0.04) !important;
        color: var(--primary-text) !important;
        text-decoration: none !important;
    }}

    .about-subnav-link.active,
    .about-subnav-link[data-active="true"] {{
        background: rgba(139, 92, 246, 0.15) !important;
        border: 1px solid rgba(139, 92, 246, 0.22) !important;
        border-radius: 8px !important;
        color: #A78BFA !important;
        font-weight: 500 !important;
        text-decoration: none !important;
    }}

    /* ============================================================ */
    /* REDESIGNED ABOUT AI / HOW IT WORKS (SCOPED TO ABOUT PAGE)    */
    /* ============================================================ */
    .stApp[data-theme="light"]:has(.st-key-page_root_about) {{
        --about-page-bg: #F8F6FD;
        --about-secondary-bg: #F3EEFC;
        --about-card-bg: #FFFFFF;
        --about-card-elevated: #FAF7FF;
        --about-hero-bg: linear-gradient(120deg, #FBF9FF 0%, #F2EAFF 58%, #E9DBFC 100%);
        --about-heading: #17102F;
        --about-text-primary: #201936;
        --about-text-secondary: #51476B;
        --about-text-muted: #746B88;
        --about-accent: #8237EC;
        --about-accent-secondary: #A15AF6;
        --about-icon-bg: #EDE1FC;
        --about-icon-border: #DFD0F7;
        --about-border: #DFD0F7;
        --about-table-header: #EDE4FA;
        --about-table-divider: #E8DFF5;
        --about-table-hover: #F7F2FE;
        --about-notice-bg: #FAF7FF;
        --about-shadow: 0 2px 6px rgba(80, 40, 140, 0.04), 0 8px 22px -6px rgba(80, 40, 140, 0.08);
        --about-shadow-hover: 0 4px 10px rgba(80, 40, 140, 0.06), 0 12px 26px -6px rgba(130, 55, 236, 0.12);
        --about-pill-bg: #EDE1FC;
        --about-pill-border: #D9C3FA;
        --about-pill-text: #5B21B6;
    }}
    .stApp:not([data-theme="light"]):has(.st-key-page_root_about) {{
        --about-page-bg: #171325;
        --about-secondary-bg: #1D172E;
        --about-card-bg: #211A32;
        --about-card-elevated: #281F3D;
        --about-hero-bg: linear-gradient(120deg, #211933 0%, #281D41 62%, #312150 100%);
        --about-heading: #F5EEFF;
        --about-text-primary: #F0E8FC;
        --about-text-secondary: #C9BCE1;
        --about-text-muted: #A89ABF;
        --about-accent: #AC75F1;
        --about-accent-secondary: #C39AF8;
        --about-icon-bg: #35234D;
        --about-icon-border: #4D356E;
        --about-border: #39284F;
        --about-table-header: #2D2143;
        --about-table-divider: #382B4C;
        --about-table-hover: rgba(172, 117, 241, 0.08);
        --about-notice-bg: #1E1730;
        --about-shadow: 0 4px 16px rgba(0, 0, 0, 0.16);
        --about-shadow-hover: 0 8px 24px rgba(0, 0, 0, 0.26);
        --about-pill-bg: #35234D;
        --about-pill-border: #523778;
        --about-pill-text: #DFC7FE;
    }}

    /* Dual-theme illustration image switcher */
    .stApp[data-theme="light"]:has(.st-key-page_root_about) .about-img-dark {{ display: none !important; }}
    .stApp:not([data-theme="light"]):has(.st-key-page_root_about) .about-img-light {{ display: none !important; }}

    /* About Main Background & Ambient Waves */
    .stApp[data-theme="light"]:has(.st-key-page_root_about .av-page-ready[data-route="about"]) [data-testid="stMain"],
    .stApp[data-theme="light"]:has(.av-route-intent[data-target-route="about"]):has(.st-key-page_root_about .av-page-ready[data-route="about"]) [data-testid="stMain"] {{
        background-color: #F8F6FD !important;
        background: url("{about_waves_light_data_uri}") no-repeat center / 100% 100% fixed, #F8F6FD !important;
    }}
    .stApp:not([data-theme="light"]):has(.st-key-page_root_about .av-page-ready[data-route="about"]) [data-testid="stMain"],
    .stApp:not([data-theme="light"]):has(.av-route-intent[data-target-route="about"]):has(.st-key-page_root_about .av-page-ready[data-route="about"]) [data-testid="stMain"] {{
        background-color: #171325 !important;
        background: url("{about_waves_dark_data_uri}") no-repeat center / 100% 100% fixed, #171325 !important;
    }}
    .stApp:has(.st-key-page_root_about .av-page-ready[data-route="about"]) .stMainBlockContainer.block-container,
    .stApp:has(.st-key-page_root_about .av-page-ready[data-route="about"]) [data-testid="stMainBlockContainer"],
    .stApp:has(.st-key-page_root_about .av-page-ready[data-route="about"]) [data-testid="stAppViewContainer"] .block-container,
    .stApp:has(.av-route-intent[data-target-route="about"]):has(.st-key-page_root_about .av-page-ready[data-route="about"]) .stMainBlockContainer.block-container,
    .stApp:has(.av-route-intent[data-target-route="about"]):has(.st-key-page_root_about .av-page-ready[data-route="about"]) [data-testid="stMainBlockContainer"],
    .stApp:has(.av-route-intent[data-target-route="about"]):has(.st-key-page_root_about .av-page-ready[data-route="about"]) [data-testid="stAppViewContainer"] .block-container {{
        max-width: 1320px !important;
        padding: 14px clamp(24px, 2.4vw, 40px) 32px !important;
        position: relative !important;
        z-index: 1 !important;
    }}
    .stApp:has(.st-key-page_root_about) .st-key-how-it-works-page-container {{
        max-width: 1240px !important;
        gap: 0 !important;
    }}

    /* About Page Sub-navigation Links (Sidebar background/wave inherited from shared global system) */
    .stApp:has(.st-key-page_root_about) [class*="st-key-subnav_"] {{
        border-left: 1px solid var(--sidebar-line, rgba(196, 181, 253, 0.24)) !important;
        margin: 4px 0 6px 18px !important;
        padding: 2px 0 2px 12px !important;
    }}

    /* About AI Breadcrumb */
    .stApp:has(.st-key-page_root_about) .header-breadcrumb {{
        margin: 0 0 12px 0 !important;
        font-size: 13px !important;
    }}
    .stApp:has(.st-key-page_root_about) .breadcrumb-app,
    .stApp:has(.st-key-page_root_about) .breadcrumb-parent {{
        color: var(--about-text-muted) !important;
        font-weight: 500 !important;
    }}
    .stApp:has(.st-key-page_root_about) .breadcrumb-sep {{
        color: var(--about-text-muted) !important;
        opacity: 0.72 !important;
    }}
    .stApp:has(.st-key-page_root_about) .breadcrumb-current {{
        color: var(--about-heading) !important;
        font-weight: 700 !important;
    }}

    /* About Dashboard Container & Vertical Rhythm */
    .about-dashboard-root {{
        display: flex;
        flex-direction: column;
        gap: 24px;
        width: 100%;
        min-width: 0;
        max-width: 100%;
        box-sizing: border-box;
        color: var(--about-text-primary);
    }}
    .about-block {{
        display: flex;
        flex-direction: column;
        gap: 12px;
        width: 100%;
        min-width: 0;
        max-width: 100%;
        box-sizing: border-box;
    }}
    .about-sec-head {{
        display: flex;
        flex-direction: column;
        gap: 4px;
    }}
    .about-sec-title-row {{
        display: flex;
        align-items: center;
        gap: 10px;
    }}
    .about-accent-bar {{
        display: inline-block;
        width: 4px;
        height: 22px;
        border-radius: 4px;
        background: linear-gradient(180deg, var(--about-accent-secondary), var(--about-accent));
        flex-shrink: 0;
    }}
    .about-sec-title {{
        margin: 0 !important;
        font-size: clamp(19px, 1.35vw, 22px) !important;
        font-weight: 700 !important;
        line-height: 1.25 !important;
        color: var(--about-heading) !important;
        letter-spacing: -0.015em !important;
    }}
    .about-sec-subtitle {{
        margin: 0 !important;
        padding-left: 14px !important;
        font-size: 13.5px !important;
        line-height: 1.45 !important;
        color: var(--about-text-secondary) !important;
    }}

    /* 1. Hero Banner */
    .about-hero-banner {{
        display: grid;
        grid-template-columns: minmax(0, 1fr) clamp(230px, 23vw, 330px);
        align-items: center;
        gap: clamp(16px, 2vw, 28px);
        background: var(--about-hero-bg);
        border: 1px solid var(--about-border);
        border-radius: 16px;
        box-shadow: var(--about-shadow);
        padding: clamp(20px, 1.8vw, 28px) clamp(24px, 2.2vw, 34px);
        min-height: clamp(156px, 10.6vw, 178px);
        overflow: hidden;
        position: relative;
        box-sizing: border-box;
    }}
    .about-hero-copy {{
        display: flex;
        flex-direction: column;
        gap: 8px;
        min-width: 0;
    }}
    .about-hero-title {{
        margin: 0 !important;
        font-size: clamp(30px, 2.3vw, 38px) !important;
        font-weight: 800 !important;
        line-height: 1.12 !important;
        letter-spacing: -0.025em !important;
        color: var(--about-heading) !important;
    }}
    .about-hero-accent {{
        color: var(--about-accent) !important;
    }}
    .about-hero-desc {{
        margin: 0 !important;
        font-size: clamp(13.5px, 1vw, 15.5px) !important;
        line-height: 1.5 !important;
        color: var(--about-text-secondary) !important;
        max-width: 640px;
    }}
    .about-hero-art {{
        display: flex;
        align-items: flex-end;
        justify-content: flex-end;
        align-self: end;
        margin-bottom: calc(-1 * clamp(20px, 1.8vw, 28px));
        pointer-events: none;
    }}
    .about-hero-img {{
        display: block;
        width: 100%;
        max-width: 320px;
        height: auto;
        object-fit: contain;
    }}

    /* Shared Card & Icon Tile */
    .about-card {{
        background: var(--about-card-bg);
        border: 1px solid var(--about-border);
        border-radius: 15px;
        box-shadow: var(--about-shadow);
        padding: 18px 20px;
        min-width: 0;
        max-width: 100%;
        overflow-wrap: anywhere;
        box-sizing: border-box;
    }}
    .about-icon-tile {{
        width: 42px;
        height: 42px;
        border-radius: 11px;
        background: var(--about-icon-bg);
        border: 1px solid var(--about-icon-border);
        color: var(--about-accent);
        display: inline-flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
    }}
    .about-icon-tile svg {{
        width: 21px;
        height: 21px;
        stroke: currentColor;
        display: block;
    }}
    .about-icon-tile-sm {{
        width: 38px;
        height: 38px;
        border-radius: 10px;
    }}
    .about-icon-tile-sm svg {{
        width: 19px;
        height: 19px;
    }}

    /* 2. System Overview (4 equal cards) */
    .about-overview-grid {{
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 16px;
        align-items: stretch;
    }}
    .about-overview-card {{
        background: var(--about-card-bg);
        border: 1px solid var(--about-border);
        border-radius: 15px;
        box-shadow: var(--about-shadow);
        padding: 18px 18px 16px;
        display: flex;
        flex-direction: column;
        gap: 10px;
        min-height: 150px;
        box-sizing: border-box;
    }}
    .about-card-h3 {{
        margin: 2px 0 0 0 !important;
        font-size: 16px !important;
        font-weight: 700 !important;
        line-height: 1.25 !important;
        color: var(--about-heading) !important;
    }}
    .about-card-p {{
        margin: 0 !important;
        font-size: 13.5px !important;
        line-height: 1.48 !important;
        color: var(--about-text-secondary) !important;
    }}

    /* 3. Workflow Pipeline */
    .about-pipeline-box {{
        background: var(--about-card-bg);
        border: 1px solid var(--about-border);
        border-radius: 15px;
        box-shadow: var(--about-shadow);
        padding: 16px 20px;
        display: grid;
        grid-template-columns: minmax(0,1fr) 22px minmax(0,1fr) 22px minmax(0,1fr) 22px minmax(0,1fr);
        align-items: center;
        gap: 10px;
        box-sizing: border-box;
    }}
    .about-pipe-stage {{
        display: flex;
        align-items: center;
        gap: 12px;
        min-width: 0;
    }}
    .about-pipe-text {{
        display: flex;
        flex-direction: column;
        gap: 2px;
        min-width: 0;
    }}
    .about-pipe-title {{
        font-size: 14.5px;
        font-weight: 700;
        color: var(--about-heading);
        line-height: 1.25;
    }}
    .about-pipe-sub {{
        font-size: 12.5px;
        color: var(--about-text-secondary);
        line-height: 1.3;
    }}
    .about-pipe-arrow {{
        display: flex;
        align-items: center;
        justify-content: center;
        color: var(--about-accent);
    }}
    .about-pipe-arrow svg {{
        width: 18px;
        height: 18px;
        display: block;
    }}

    /* Two-column layouts for Model, Expression, Dataset, Improvements */
    .about-two-col {{
        display: grid;
        gap: 18px;
        align-items: stretch;
    }}
    .about-two-col-model,
    .about-two-col-dataset,
    .about-two-col-imp {{
        grid-template-columns: minmax(0, 1.45fr) minmax(0, 1fr);
    }}

    /* Structured Specification Table */
    .about-spec-card {{
        padding: 6px 20px;
        display: flex;
        flex-direction: column;
        justify-content: center;
    }}
    .about-spec-row {{
        display: grid;
        grid-template-columns: minmax(125px, 34%) minmax(0, 1fr);
        gap: 12px;
        align-items: center;
        padding: 10px 0;
        border-bottom: 1px solid var(--about-table-divider);
    }}
    .about-spec-row:last-child {{
        border-bottom: none;
    }}
    .about-spec-key {{
        font-size: 13.5px;
        font-weight: 600;
        color: var(--about-text-secondary);
    }}
    .about-spec-val {{
        font-size: 13.5px;
        color: var(--about-text-primary);
        line-height: 1.4;
        min-width: 0;
        word-break: break-word;
    }}
    .about-perf-wrap {{
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 8px;
    }}
    .about-perf-pill {{
        display: inline-flex;
        align-items: center;
        padding: 4px 10px;
        border-radius: 8px;
        background: var(--about-pill-bg);
        border: 1px solid var(--about-pill-border);
        color: var(--about-pill-text);
        font-size: 12.5px;
        font-weight: 700;
        white-space: nowrap;
    }}
    .about-perf-note {{
        font-size: 12px;
        color: var(--about-text-muted);
        font-weight: 500;
    }}

    /* Right column: Model illustrative face card */
    .about-model-preview-card {{
        display: grid;
        grid-template-columns: minmax(120px, 46%) minmax(0, 1fr);
        align-items: center;
        gap: 16px;
    }}
    .about-model-face-wrap {{
        display: flex;
        align-items: center;
        justify-content: center;
    }}
    .about-model-face-img {{
        display: block;
        width: 100%;
        max-width: 162px;
        height: auto;
        border-radius: 14px;
    }}
    .about-model-examples {{
        display: flex;
        flex-direction: column;
        gap: 10px;
        min-width: 0;
    }}
    .about-example-tag {{
        font-size: 11.5px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: var(--about-text-muted);
    }}
    .about-example-pill {{
        display: flex;
        align-items: center;
        gap: 9px;
        padding: 10px 13px;
        border-radius: 11px;
        background: var(--about-card-elevated);
        border: 1px solid var(--about-border);
        font-size: 14px;
        color: var(--about-heading);
    }}
    .about-ex-icon {{
        color: var(--about-accent);
        display: inline-flex;
        align-items: center;
    }}
    .about-ex-icon svg {{
        width: 17px;
        height: 17px;
        display: block;
    }}

    /* Expression Model 2-page 7-expression interactive gallery */
    .about-expr-gallery-card {{
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        gap: 12px;
    }}
    .about-expr-gallery-head {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 10px;
    }}
    .about-expr-caption {{
        font-size: 12.5px;
        font-weight: 600;
        color: var(--about-text-muted);
    }}
    .about-expr-arrows {{
        display: inline-flex;
        gap: 6px;
    }}
    .expr-arrow-btn {{
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 26px;
        height: 26px;
        border-radius: 8px;
        background: var(--about-card-elevated);
        border: 1px solid var(--about-border);
        color: var(--about-heading) !important;
        text-decoration: none !important;
        font-size: 16px;
        font-weight: 700;
        line-height: 1;
        cursor: pointer;
    }}
    .expr-arrow-btn:hover {{
        border-color: var(--about-accent);
        color: var(--about-accent) !important;
    }}
    .expr-page-panel {{
        display: none !important;
    }}
    .expr-page-panel.expr-panel-active {{
        display: grid !important;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 10px;
        align-items: stretch;
    }}
    .about-expr-grid-3.expr-panel-active {{
        grid-template-columns: repeat(3, minmax(0, 1fr));
        max-width: 82%;
        margin: 0 auto;
    }}
    .about-expr-tile {{
        display: flex;
        flex-direction: column;
        align-items: center;
        gap: 8px;
        min-width: 0;
    }}
    .about-expr-avatar {{
        width: 100%;
        max-width: 78px;
        aspect-ratio: 1 / 1;
        border-radius: 12px;
        overflow: hidden;
        background: var(--about-card-elevated);
        border: 1px solid var(--about-border);
    }}
    .about-expr-svg {{
        display: block;
        width: 100%;
        height: 100%;
    }}
    .about-expr-pill {{
        display: inline-flex;
        align-items: center;
        justify-content: center;
        padding: 3px 9px;
        border-radius: 7px;
        font-size: 12px;
        font-weight: 700;
        white-space: nowrap;
    }}
    .tone-happy {{ background: rgba(16, 185, 129, 0.16); color: #047857; }}
    .tone-neutral {{ background: rgba(139, 92, 246, 0.16); color: #5B21B6; }}
    .tone-sad {{ background: rgba(59, 130, 246, 0.16); color: #1D4ED8; }}
    .tone-angry {{ background: rgba(244, 63, 94, 0.16); color: #BE123C; }}
    .tone-surprise {{ background: rgba(245, 158, 11, 0.18); color: #B45309; }}
    .tone-fear {{ background: rgba(124, 58, 237, 0.16); color: #6D28D9; }}
    .tone-disgust {{ background: rgba(20, 184, 166, 0.16); color: #0F766E; }}
    .stApp:not([data-theme="light"]):has(.st-key-page_root_about) .tone-happy {{ color: #6EE7B7; }}
    .stApp:not([data-theme="light"]):has(.st-key-page_root_about) .tone-neutral {{ color: #DDD6FE; }}
    .stApp:not([data-theme="light"]):has(.st-key-page_root_about) .tone-sad {{ color: #93C5FD; }}
    .stApp:not([data-theme="light"]):has(.st-key-page_root_about) .tone-angry {{ color: #FDA4AF; }}
    .stApp:not([data-theme="light"]):has(.st-key-page_root_about) .tone-surprise {{ color: #FCD34D; }}
    .stApp:not([data-theme="light"]):has(.st-key-page_root_about) .tone-fear {{ color: #C4B5FD; }}
    .stApp:not([data-theme="light"]):has(.st-key-page_root_about) .tone-disgust {{ color: #5EEAD4; }}

    .about-expr-dots {{
        display: flex;
        justify-content: center;
        align-items: center;
        gap: 8px;
        margin-top: 2px;
    }}
    .expr-dot-btn {{
        display: inline-block;
        width: 9px;
        height: 9px;
        border-radius: 999px;
        background: var(--about-border);
        transition: width 0.18s ease, background-color 0.18s ease;
        cursor: pointer;
    }}
    .expr-dot-btn.active {{
        width: 22px;
        background: var(--about-accent);
    }}

    /* Notice Banners */
    .about-notice-banner {{
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 12px 16px;
        border-radius: 12px;
        background: var(--about-notice-bg);
        border: 1px solid var(--about-border);
        box-shadow: var(--about-shadow);
    }}
    .about-notice-badge {{
        display: inline-flex;
        align-items: center;
        justify-content: center;
        color: var(--about-accent);
        flex-shrink: 0;
    }}
    .about-notice-badge svg {{
        width: 19px;
        height: 19px;
        display: block;
    }}
    .about-notice-copy {{
        margin: 0 !important;
        font-size: 13px !important;
        line-height: 1.48 !important;
        color: var(--about-text-secondary) !important;
    }}

    /* Dataset, Improvements & Responsible Fact Lists */
    .about-facts-card,
    .about-responsible-card {{
        display: flex;
        flex-direction: column;
        gap: 12px;
        justify-content: center;
    }}
    .about-fact-list {{
        list-style: none;
        margin: 0;
        padding: 0;
        display: flex;
        flex-direction: column;
        gap: 10px;
    }}
    .about-fact-item {{
        display: flex;
        align-items: flex-start;
        gap: 10px;
        font-size: 13.5px;
        line-height: 1.48;
        color: var(--about-text-primary);
    }}
    .about-fact-item-muted {{
        color: var(--about-text-secondary);
    }}
    .about-fact-icon {{
        display: inline-flex;
        align-items: center;
        justify-content: center;
        margin-top: 2px;
        flex-shrink: 0;
    }}
    .about-fact-icon svg {{
        width: 17px;
        height: 17px;
        display: block;
    }}
    .about-fact-ok {{
        color: var(--about-accent);
    }}
    .about-fact-info {{
        color: var(--about-text-muted);
    }}
    .about-missing-details {{
        border: 1px solid var(--about-border);
        border-radius: 11px;
        background: var(--about-card-elevated);
        padding: 10px 14px;
    }}
    .about-missing-summary {{
        list-style: none;
        display: flex;
        align-items: center;
        gap: 9px;
        cursor: pointer;
        font-size: 13px;
        font-weight: 600;
        color: var(--about-text-secondary);
    }}
    .about-missing-summary::-webkit-details-marker {{ display: none; }}
    .about-missing-title {{ flex: 1 1 auto; }}
    .about-missing-chevron {{
        display: inline-flex;
        color: var(--about-text-muted);
        transition: transform 0.2s ease;
    }}
    .about-missing-chevron svg {{ width: 16px; height: 16px; display: block; }}
    .about-missing-details[open] .about-missing-chevron {{
        transform: rotate(180deg);
    }}
    .about-missing-list {{
        margin-top: 10px;
        padding-top: 10px;
        border-top: 1px solid var(--about-table-divider);
    }}

    /* Diagrams (Dataset Training & Improvements) */
    .about-diagram-card {{
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        gap: 10px;
        text-align: center;
    }}
    .about-diagram-media {{
        width: 100%;
        display: flex;
        justify-content: center;
    }}
    .about-training-img {{
        display: block;
        width: 100%;
        max-width: 360px;
        height: auto;
    }}
    .about-imp-img {{
        display: block;
        width: 100%;
        max-width: 300px;
        height: auto;
    }}
    .about-diagram-caption {{
        margin: 0 !important;
        font-size: 12px !important;
        color: var(--about-text-muted) !important;
    }}

    /* 7. Evaluation & Performance (6 metric cards) */
    .about-metric-grid {{
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 16px;
    }}
    .about-metric-card {{
        background: var(--about-card-bg);
        border: 1px solid var(--about-border);
        border-radius: 14px;
        box-shadow: var(--about-shadow);
        padding: 16px 18px;
        display: flex;
        flex-direction: column;
        gap: 8px;
        min-height: 118px;
        box-sizing: border-box;
    }}
    .about-metric-top {{
        display: flex;
        align-items: center;
        gap: 11px;
    }}
    .about-metric-label {{
        font-size: 14px;
        font-weight: 600;
        color: var(--about-heading);
    }}
    .about-metric-val {{
        font-size: clamp(25px, 2vw, 30px);
        font-weight: 800;
        line-height: 1.15;
        color: var(--about-accent);
        letter-spacing: -0.02em;
    }}
    .about-metric-sub {{
        font-size: 12.5px;
        color: var(--about-text-muted);
    }}

    /* 8. Expandable Detailed Evaluation Results (<details>) */
    .about-eval-details {{
        background: var(--about-card-bg);
        border: 1px solid var(--about-border);
        border-radius: 14px;
        box-shadow: var(--about-shadow);
        min-width: 0;
        max-width: 100%;
        box-sizing: border-box;
        overflow: hidden;
    }}
    .about-eval-summary {{
        list-style: none;
        display: flex;
        align-items: center;
        gap: 14px;
        padding: 14px 18px;
        cursor: pointer;
        user-select: none;
    }}
    .about-eval-summary::-webkit-details-marker {{ display: none; }}
    .about-eval-summary:hover {{
        background: var(--about-table-hover);
    }}
    .about-eval-sum-text {{
        display: flex;
        flex-direction: column;
        gap: 2px;
        flex: 1 1 auto;
        min-width: 0;
    }}
    .about-eval-sum-title {{
        font-size: 15px;
        font-weight: 700;
        color: var(--about-heading);
    }}
    .about-eval-sum-sub {{
        font-size: 13px;
        color: var(--about-text-secondary);
    }}
    .about-eval-chevron {{
        display: inline-flex;
        align-items: center;
        justify-content: center;
        color: var(--about-text-muted);
        transition: transform 0.2s ease;
        flex-shrink: 0;
    }}
    .about-eval-chevron svg {{
        width: 20px;
        height: 20px;
        display: block;
    }}
    .about-eval-details[open] .about-eval-chevron {{
        transform: rotate(180deg);
    }}
    .about-eval-body {{
        padding: 4px 18px 18px;
        border-top: 1px solid var(--about-table-divider);
        min-width: 0;
        max-width: 100%;
        box-sizing: border-box;
    }}
    .stApp:has(.st-key-page_root_about) .eval-table-wrap {{
        margin: 12px 0 0 0 !important;
        max-inline-size: 100% !important;
        overflow-x: auto !important;
        background: var(--about-card-bg) !important;
        border: 1px solid var(--about-border) !important;
        border-radius: 12px !important;
    }}
    .stApp:has(.st-key-page_root_about) .eval-th {{
        background: var(--about-table-header) !important;
        color: var(--about-heading) !important;
        border-bottom: 1px solid var(--about-border) !important;
        position: sticky;
        top: 0;
        z-index: 1;
    }}
    .stApp:has(.st-key-page_root_about) .eval-td {{
        color: var(--about-text-primary) !important;
        border-bottom: 1px solid var(--about-table-divider) !important;
    }}
    .stApp:has(.st-key-page_root_about) .eval-tr:hover {{
        background: var(--about-table-hover) !important;
    }}
    .stApp:has(.st-key-page_root_about) .eval-td-id,
    .stApp:has(.st-key-page_root_about) .eval-td-num {{
        color: var(--about-text-muted) !important;
    }}
    .stApp:has(.st-key-page_root_about) .eval-td-val {{
        color: var(--about-accent) !important;
    }}

    /* 10. Back to top link */
    .stApp:has(.st-key-page_root_about) .back-to-top-wrap {{
        border-top: 1px solid var(--about-table-divider) !important;
        padding: 18px 0 6px 0 !important;
        margin-top: 4px !important;
    }}
    .stApp:has(.st-key-page_root_about) .back-to-top-link {{
        background: var(--about-pill-bg) !important;
        border: 1px solid var(--about-pill-border) !important;
        color: var(--about-pill-text) !important;
        border-radius: 9px !important;
        font-weight: 600 !important;
    }}
    .stApp:has(.st-key-page_root_about) .back-to-top-link:hover {{
        border-color: var(--about-accent) !important;
    }}

    @media (max-width: 1100px) {{
        .about-overview-grid,
        .about-metric-grid {{
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }}
        .about-pipeline-box {{
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 14px;
        }}
        .about-pipe-arrow {{
            display: none;
        }}
        .about-two-col-model,
        .about-two-col-dataset,
        .about-two-col-imp {{
            grid-template-columns: minmax(0, 1fr);
        }}
    }}
    @media (max-width: 700px) {{
        .stApp:has(.st-key-page_root_about .av-page-ready[data-route="about"]) .stMainBlockContainer.block-container,
        .stApp:has(.st-key-page_root_about .av-page-ready[data-route="about"]) [data-testid="stMainBlockContainer"],
        .stApp:has(.st-key-page_root_about .av-page-ready[data-route="about"]) [data-testid="stAppViewContainer"] .block-container,
        .stApp:has(.av-route-intent[data-target-route="about"]):has(.st-key-page_root_about .av-page-ready[data-route="about"]) .stMainBlockContainer.block-container,
        .stApp:has(.av-route-intent[data-target-route="about"]):has(.st-key-page_root_about .av-page-ready[data-route="about"]) [data-testid="stMainBlockContainer"],
        .stApp:has(.av-route-intent[data-target-route="about"]):has(.st-key-page_root_about .av-page-ready[data-route="about"]) [data-testid="stAppViewContainer"] .block-container {{
            padding: 12px 14px 28px !important;
        }}
        .about-hero-banner {{
            grid-template-columns: minmax(0, 1fr);
        }}
        .about-hero-art {{
            justify-content: center;
            margin-bottom: -14px;
        }}
        .about-overview-grid,
        .about-metric-grid,
        .about-pipeline-box,
        .about-model-preview-card {{
            grid-template-columns: minmax(0, 1fr);
        }}
        .expr-page-panel.expr-panel-active {{
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }}
        .about-expr-grid-3.expr-panel-active {{
            max-width: 100%;
        }}
        .about-perf-pill {{
            white-space: normal;
            text-align: center;
        }}
        .about-fact-item,
        .about-spec-val,
        .about-eval-sum-sub {{
            overflow-wrap: anywhere;
        }}
        .about-spec-row {{
            grid-template-columns: minmax(0, 1fr);
            gap: 4px;
        }}
    }}

    /* ============================================================ */
    /* ANALYZE SUBPAGES, EMOTION, CAMERA, HISTORY & SETTINGS (MAIN CONTENT ONLY) */
    /* ============================================================ */
    .stApp:not([data-theme="light"]):has(.st-key-page_root_analyze_single .av-page-ready[data-route="analyze_single"], .st-key-page_root_analyze_group .av-page-ready[data-route="analyze_group"], .st-key-page_root_emotion .av-page-ready[data-route="emotion"], .st-key-page_root_live_camera .av-page-ready[data-route="live_camera"], [class*="st-key-page_root_history"] .av-page-ready[data-nav="history"], .st-key-page_root_settings .av-page-ready[data-route="settings"]),
    .stApp:not([data-theme="light"]):has(.av-route-intent:is([data-target-route="analyze_single"], [data-target-route="analyze_group"], [data-target-route="emotion"], [data-target-route="live_camera"], [data-target-nav="history"], [data-target-route="settings"])):has(.st-key-page_root_analyze_single .av-page-ready[data-route="analyze_single"], .st-key-page_root_analyze_group .av-page-ready[data-route="analyze_group"], .st-key-page_root_emotion .av-page-ready[data-route="emotion"], .st-key-page_root_live_camera .av-page-ready[data-route="live_camera"], [class*="st-key-page_root_history"] .av-page-ready[data-nav="history"], .st-key-page_root_settings .av-page-ready[data-route="settings"]) {{
        --app-bg: #181425;
        --card-bg: #1B1628;
        --card-hover-bg: #221B33;
        --btn-hover-bg: #2D2344;
        --primary-text: #F5F0FF;
        --secondary-text: #CDC2DF;
        --muted-text: #A99DBD;
        --text-primary: #F5F0FF;
        --text-secondary: #CDC2DF;
        --text-muted: #A99DBD;
        --border-color: #443258;
        --border-subtle: rgba(177, 138, 244, 0.16);
        --accent-color: #9560E8;
        --accent-purple: #B18AF4;
        --back-btn-bg: #231D34;
        --back-btn-border: #443258;
        --back-btn-hover-bg: #2F2547;
        --back-btn-hover-text: #FFFFFF;
        --dropzone-bg: #211B30;
        --sp-dropzone-hover-bg: #272038;
        --sp-dropzone-border: #4A3866;
        --sp-icon-bg: #302344;
        --sp-icon-border: rgba(177, 138, 244, 0.34);
        --sp-status-bg: #211B2F;
        --sp-empty-bg: #201A2D;
        --sp-pill-bg: #2A213F;
        --sp-pill-border: #4B3969;
        --sp-pill-text: #D7C8F5;
        --sp-card-shadow: 0 6px 20px rgba(0, 0, 0, 0.22);
    }}
    .stApp[data-theme="light"]:has(.st-key-page_root_analyze_single .av-page-ready[data-route="analyze_single"], .st-key-page_root_analyze_group .av-page-ready[data-route="analyze_group"], .st-key-page_root_emotion .av-page-ready[data-route="emotion"], .st-key-page_root_live_camera .av-page-ready[data-route="live_camera"], [class*="st-key-page_root_history"] .av-page-ready[data-nav="history"], .st-key-page_root_settings .av-page-ready[data-route="settings"]),
    .stApp[data-theme="light"]:has(.av-route-intent:is([data-target-route="analyze_single"], [data-target-route="analyze_group"], [data-target-route="emotion"], [data-target-route="live_camera"], [data-target-nav="history"], [data-target-route="settings"])):has(.st-key-page_root_analyze_single .av-page-ready[data-route="analyze_single"], .st-key-page_root_analyze_group .av-page-ready[data-route="analyze_group"], .st-key-page_root_emotion .av-page-ready[data-route="emotion"], .st-key-page_root_live_camera .av-page-ready[data-route="live_camera"], [class*="st-key-page_root_history"] .av-page-ready[data-nav="history"], .st-key-page_root_settings .av-page-ready[data-route="settings"]) {{
        --app-bg: #F7F4FD;
        --card-bg: #FFFFFF;
        --card-hover-bg: #FAF7FF;
        --btn-hover-bg: #F5F0FF;
        --primary-text: #191331;
        --secondary-text: #51476B;
        --muted-text: #746B88;
        --text-primary: #191331;
        --text-secondary: #51476B;
        --text-muted: #746B88;
        --accent-text: #7735E8;
        --border-color: #DFD2F7;
        --border-subtle: rgba(119, 53, 232, 0.12);
        --accent-color: #7735E8;
        --accent-purple: #7735E8;
        --back-btn-bg: #FFFFFF;
        --back-btn-border: #DFD2F7;
        --back-btn-hover-bg: #F5F0FF;
        --back-btn-hover-text: #5B21B6;
        --dropzone-bg: #F5F0FC;
        --sp-dropzone-hover-bg: #EFE7FC;
        --sp-dropzone-border: #CDB5F7;
        --sp-icon-bg: #EDE3FC;
        --sp-icon-border: #D9C5FA;
        --sp-status-bg: #FAF7FF;
        --sp-empty-bg: #F8F4FD;
        --sp-pill-bg: #EEE5FC;
        --sp-pill-border: #DFD2F7;
        --sp-pill-text: #5B21B6;
        --sp-card-shadow: 0 6px 20px rgba(83, 42, 145, 0.08);
    }}

    /* Main Page Background & Decorative Waves (Dark + Light, stationary behind scroll) */
    .stApp:not([data-theme="light"]):has(.st-key-page_root_analyze_single .av-page-ready[data-route="analyze_single"], .st-key-page_root_analyze_group .av-page-ready[data-route="analyze_group"], .st-key-page_root_emotion .av-page-ready[data-route="emotion"], .st-key-page_root_live_camera .av-page-ready[data-route="live_camera"], [class*="st-key-page_root_history"] .av-page-ready[data-nav="history"]) [data-testid="stMain"],
    .stApp:not([data-theme="light"]):has(.av-route-intent:is([data-target-route="analyze_single"], [data-target-route="analyze_group"], [data-target-route="emotion"], [data-target-route="live_camera"], [data-target-nav="history"])):has(.st-key-page_root_analyze_single .av-page-ready[data-route="analyze_single"], .st-key-page_root_analyze_group .av-page-ready[data-route="analyze_group"], .st-key-page_root_emotion .av-page-ready[data-route="emotion"], .st-key-page_root_live_camera .av-page-ready[data-route="live_camera"], [class*="st-key-page_root_history"] .av-page-ready[data-nav="history"]) [data-testid="stMain"] {{
        background:
            url("{home_waves_data_uri}") no-repeat center / 100% 100% fixed,
            radial-gradient(ellipse at 85% 10%, rgba(120, 65, 185, 0.12), transparent 46%),
            radial-gradient(ellipse at 92% 100%, rgba(110, 55, 175, 0.14), transparent 46%),
            #181425 !important;
    }}
    .stApp[data-theme="light"]:has(.st-key-page_root_analyze_single .av-page-ready[data-route="analyze_single"], .st-key-page_root_analyze_group .av-page-ready[data-route="analyze_group"], .st-key-page_root_emotion .av-page-ready[data-route="emotion"], .st-key-page_root_live_camera .av-page-ready[data-route="live_camera"], [class*="st-key-page_root_history"] .av-page-ready[data-nav="history"]) [data-testid="stMain"],
    .stApp[data-theme="light"]:has(.av-route-intent:is([data-target-route="analyze_single"], [data-target-route="analyze_group"], [data-target-route="emotion"], [data-target-route="live_camera"], [data-target-nav="history"])):has(.st-key-page_root_analyze_single .av-page-ready[data-route="analyze_single"], .st-key-page_root_analyze_group .av-page-ready[data-route="analyze_group"], .st-key-page_root_emotion .av-page-ready[data-route="emotion"], .st-key-page_root_live_camera .av-page-ready[data-route="live_camera"], [class*="st-key-page_root_history"] .av-page-ready[data-nav="history"]) [data-testid="stMain"] {{
        background:
            url("{home_waves_light_data_uri}") no-repeat center / 100% 100% fixed,
            radial-gradient(ellipse at 90% 0%, rgba(167, 139, 250, 0.09), transparent 45%),
            radial-gradient(ellipse at 100% 100%, rgba(192, 160, 246, 0.08), transparent 40%),
            #F7F4FD !important;
    }}

    .stApp:has(:is(.st-key-page_root_analyze_single, .st-key-page_root_analyze_group)) section[data-testid="stSidebar"] div.st-key-sb_nav div:is(.st-key-sub_item_single, .st-key-sub_item_group) div[data-testid="stButton"] > button,
    .sidebar-subnav-link {{
        border-radius: 9px !important;
    }}

    /* Content Container Rhythm & Exact Right-Edge Width Alignment */
    .stApp:has(.st-key-page_root_analyze_single .av-page-ready[data-route="analyze_single"], .st-key-page_root_analyze_group .av-page-ready[data-route="analyze_group"]) .stMainBlockContainer.block-container,
    .stApp:has(.st-key-page_root_analyze_single .av-page-ready[data-route="analyze_single"], .st-key-page_root_analyze_group .av-page-ready[data-route="analyze_group"]) [data-testid="stMainBlockContainer"],
    .stApp:has(.st-key-page_root_analyze_single .av-page-ready[data-route="analyze_single"], .st-key-page_root_analyze_group .av-page-ready[data-route="analyze_group"]) [data-testid="stAppViewContainer"] .block-container,
    .stApp:has(.av-route-intent:is([data-target-route="analyze_single"], [data-target-route="analyze_group"])):has(.st-key-page_root_analyze_single .av-page-ready[data-route="analyze_single"], .st-key-page_root_analyze_group .av-page-ready[data-route="analyze_group"]) .stMainBlockContainer.block-container,
    .stApp:has(.av-route-intent:is([data-target-route="analyze_single"], [data-target-route="analyze_group"])):has(.st-key-page_root_analyze_single .av-page-ready[data-route="analyze_single"], .st-key-page_root_analyze_group .av-page-ready[data-route="analyze_group"]) [data-testid="stMainBlockContainer"],
    .stApp:has(.av-route-intent:is([data-target-route="analyze_single"], [data-target-route="analyze_group"])):has(.st-key-page_root_analyze_single .av-page-ready[data-route="analyze_single"], .st-key-page_root_analyze_group .av-page-ready[data-route="analyze_group"]) [data-testid="stAppViewContainer"] .block-container {{
        max-width: 1280px !important;
        padding: 12px clamp(26px, 2.8vw, 44px) 24px !important;
        position: relative !important;
        z-index: 1 !important;
    }}
    .stApp:has(:is(.st-key-page_root_analyze_single, .st-key-page_root_analyze_group)) :is(.st-key-page_root_analyze_single, .st-key-page_root_analyze_group) > [data-testid="stVerticalBlock"] {{
        gap: 6px !important;
        width: 100% !important;
        max-width: 100% !important;
    }}
    .stApp:has(:is(.st-key-page_root_analyze_single, .st-key-page_root_analyze_group)) :is(.st-key-page_root_analyze_single, .st-key-page_root_analyze_group) [data-testid="stLayoutWrapper"]:has(> :is(.st-key-single_hero, .st-key-single_upload_card, .st-key-single_status_card, .st-key-group_hero, .st-key-group_upload_card, .st-key-group_status_card)),
    .stApp:has(:is(.st-key-page_root_analyze_single, .st-key-page_root_analyze_group)) :is(.st-key-single_hero, .st-key-single_upload_card, .st-key-single_status_card, .st-key-group_hero, .st-key-group_upload_card, .st-key-group_status_card),
    .stApp:has(:is(.st-key-page_root_analyze_single, .st-key-page_root_analyze_group)) :is(.st-key-single_status_card, .st-key-group_status_card) [data-testid="stElementContainer"],
    .stApp:has(:is(.st-key-page_root_analyze_single, .st-key-page_root_analyze_group)) :is(.st-key-single_status_card, .st-key-group_status_card) [data-testid="stMarkdownContainer"],
    .stApp:has(:is(.st-key-page_root_analyze_single, .st-key-page_root_analyze_group)) :is(.av-state-strip, .live-empty-results-card) {{
        width: 100% !important;
        max-width: 100% !important;
        min-width: 0 !important;
        box-sizing: border-box !important;
        margin-inline: 0 !important;
    }}

    /* Breadcrumb & Back to Analyze Button */
    .stApp:has(:is(.st-key-page_root_analyze_single, .st-key-page_root_analyze_group)) .header-breadcrumb {{
        margin: 0 0 8px 0 !important;
        font-size: 13.5px !important;
    }}
    .stApp:has(:is(.st-key-page_root_analyze_single, .st-key-page_root_analyze_group)) :is(.breadcrumb-app, .breadcrumb-parent) {{
        color: var(--muted-text) !important;
        font-weight: 500 !important;
    }}
    .stApp:has(:is(.st-key-page_root_analyze_single, .st-key-page_root_analyze_group)) .breadcrumb-sep {{
        color: var(--muted-text) !important;
        opacity: 0.72 !important;
    }}
    .stApp:has(:is(.st-key-page_root_analyze_single, .st-key-page_root_analyze_group)) .breadcrumb-current {{
        color: var(--primary-text) !important;
        font-weight: 600 !important;
    }}
    .stApp:has(:is(.st-key-page_root_analyze_single, .st-key-page_root_analyze_group)) :is(.st-key-single_back_btn, .st-key-group_back_btn) {{
        margin-bottom: 8px !important;
    }}
    .stApp:has(:is(.st-key-page_root_analyze_single, .st-key-page_root_analyze_group)) :is(.st-key-single_back_btn, .st-key-group_back_btn) div[data-testid="stButton"] > button {{
        height: 36px !important;
        min-height: 36px !important;
        padding: 0 15px !important;
        border-radius: 9px !important;
        background: var(--back-btn-bg) !important;
        background-color: var(--back-btn-bg) !important;
        border: 1px solid var(--back-btn-border) !important;
        color: var(--primary-text) !important;
        font-size: 13.5px !important;
        font-weight: 500 !important;
        box-shadow: none !important;
    }}
    .stApp[data-theme="light"]:has(:is(.st-key-page_root_analyze_single, .st-key-page_root_analyze_group)) :is(.st-key-single_back_btn, .st-key-group_back_btn) div[data-testid="stButton"] > button {{
        box-shadow: 0 1px 4px rgba(83, 42, 145, 0.06) !important;
    }}
    .stApp:has(:is(.st-key-page_root_analyze_single, .st-key-page_root_analyze_group)) :is(.st-key-single_back_btn, .st-key-group_back_btn) div[data-testid="stButton"] > button [data-testid="stMarkdownContainer"] p {{
        color: inherit !important;
        font-size: 13.5px !important;
        font-weight: 500 !important;
    }}
    .stApp:has(:is(.st-key-page_root_analyze_single, .st-key-page_root_analyze_group)) :is(.st-key-single_back_btn, .st-key-group_back_btn) div[data-testid="stButton"] > button:hover {{
        background: var(--back-btn-hover-bg) !important;
        background-color: var(--back-btn-hover-bg) !important;
        border-color: var(--accent-color) !important;
        color: var(--back-btn-hover-text) !important;
    }}

    /* Heading & Description */
    .stApp:has(:is(.st-key-page_root_analyze_single, .st-key-page_root_analyze_group)) .analyze-page-header {{
        margin-bottom: 12px !important;
    }}
    .stApp:has(:is(.st-key-page_root_analyze_single, .st-key-page_root_analyze_group)) .analyze-title-row {{
        margin-bottom: 5px !important;
        gap: 11px !important;
    }}
    .stApp:has(:is(.st-key-page_root_analyze_single, .st-key-page_root_analyze_group)) .analyze-title-icon-badge {{
        width: 36px !important;
        height: 36px !important;
        min-width: 36px !important;
        min-height: 36px !important;
        max-width: 36px !important;
        max-height: 36px !important;
        background: var(--sp-icon-bg) !important;
        border: 1px solid var(--sp-icon-border) !important;
    }}
    .stApp:has(:is(.st-key-page_root_analyze_single, .st-key-page_root_analyze_group)) .analyze-search-svg {{
        width: 18px !important;
        height: 18px !important;
        color: var(--accent-color) !important;
    }}
    .stApp:has(:is(.st-key-page_root_analyze_single, .st-key-page_root_analyze_group)) .analyze-header-title {{
        font-size: 30px !important;
        font-weight: 700 !important;
        color: var(--primary-text) !important;
        line-height: 1.2 !important;
    }}
    .stApp:has(:is(.st-key-page_root_analyze_single, .st-key-page_root_analyze_group)) .av-hero-accent {{
        color: inherit !important;
        -webkit-text-fill-color: inherit !important;
        background: none !important;
    }}
    .stApp:has(:is(.st-key-page_root_analyze_single, .st-key-page_root_analyze_group)) .analyze-header-desc {{
        font-size: 14px !important;
        color: var(--secondary-text) !important;
        line-height: 1.48 !important;
    }}

    /* Upload Main Card */
    .stApp:has(:is(.st-key-page_root_analyze_single, .st-key-page_root_analyze_group)) :is(.st-key-single_upload_card, .st-key-group_upload_card) {{
        background: var(--card-bg) !important;
        background-color: var(--card-bg) !important;
        border: 1px solid var(--border-color) !important;
        border-radius: 14px !important;
        padding: 16px 20px !important;
        margin-bottom: 10px !important;
        box-shadow: var(--sp-card-shadow) !important;
    }}
    .stApp:has(:is(.st-key-page_root_analyze_single, .st-key-page_root_analyze_group)) :is(.st-key-single_upload_card, .st-key-group_upload_card) > [data-testid="stVerticalBlock"] {{
        gap: 10px !important;
        width: 100% !important;
    }}
    .stApp:has(:is(.st-key-page_root_analyze_single, .st-key-page_root_analyze_group)) .analyze-upload-card-header {{
        margin-bottom: 2px !important;
        gap: 9px !important;
    }}
    .stApp:has(:is(.st-key-page_root_analyze_single, .st-key-page_root_analyze_group)) .analyze-card-svg {{
        color: var(--accent-color) !important;
        width: 19px !important;
        height: 19px !important;
    }}
    .stApp:has(:is(.st-key-page_root_analyze_single, .st-key-page_root_analyze_group)) .analyze-upload-card-title {{
        font-size: 16px !important;
        font-weight: 700 !important;
        color: var(--primary-text) !important;
    }}

    /* Image Upload Area (Dropzone + Upload Button + File Info + File Chip) */
    .stApp:has(:is(.st-key-page_root_analyze_single, .st-key-page_root_analyze_group)) :is(.st-key-single_upload_card, .st-key-group_upload_card) [data-testid="stFileUploaderDropzone"] {{
        background: var(--dropzone-bg) !important;
        background-color: var(--dropzone-bg) !important;
        border: 1.25px dashed var(--sp-dropzone-border) !important;
        border-radius: 10px !important;
        padding: 16px 20px !important;
        min-height: 76px !important;
        transition: background 0.16s ease, border-color 0.16s ease !important;
    }}
    .stApp:has(:is(.st-key-page_root_analyze_single, .st-key-page_root_analyze_group)) :is(.st-key-single_upload_card, .st-key-group_upload_card) [data-testid="stFileUploaderDropzone"]:hover {{
        background: var(--sp-dropzone-hover-bg) !important;
        background-color: var(--sp-dropzone-hover-bg) !important;
        border-color: var(--accent-color) !important;
    }}
    .stApp:has(:is(.st-key-page_root_analyze_single, .st-key-page_root_analyze_group)) :is(.st-key-single_upload_card, .st-key-group_upload_card) [data-testid="stFileUploaderDropzone"] :is(button[data-testid="stBaseButton-secondary"], button[kind="secondary"]):not(:disabled) {{
        background: linear-gradient(135deg, #8754E5 0%, #7137C7 100%) !important;
        background-color: #7735E8 !important;
        border: 1px solid rgba(177, 138, 244, 0.36) !important;
        border-radius: 9px !important;
        height: 38px !important;
        min-height: 38px !important;
        padding: 0 16px !important;
        box-shadow: 0 2px 10px rgba(119, 53, 232, 0.24) !important;
    }}
    .stApp:has(:is(.st-key-page_root_analyze_single, .st-key-page_root_analyze_group)) :is(.st-key-single_upload_card, .st-key-group_upload_card) [data-testid="stFileUploaderDropzone"] :is(button[data-testid="stBaseButton-secondary"], button[kind="secondary"]):not(:disabled):hover {{
        background: linear-gradient(135deg, #9464EC 0%, #7D44D4 100%) !important;
        background-color: #8448EA !important;
        border-color: #B18AF4 !important;
    }}
    .stApp:has(:is(.st-key-page_root_analyze_single, .st-key-page_root_analyze_group)) :is(.st-key-single_upload_card, .st-key-group_upload_card) [data-testid="stFileUploader"] :is([data-testid="stFileUploaderFile"], [data-testid="stFileChip"]) {{
        background: var(--dropzone-bg) !important;
        border: 1px solid var(--border-color) !important;
        color: var(--primary-text) !important;
        border-radius: 10px !important;
    }}

    /* Facial Expression Checkbox (Accessible accent-color + focus-visible ring) */
    .stApp:has(:is(.st-key-page_root_analyze_single, .st-key-page_root_analyze_group)) div[data-testid="stCheckbox"]:has(input[type="checkbox"]) {{
        margin: 2px 0 4px 2px !important;
    }}
    .stApp:has(:is(.st-key-page_root_analyze_single, .st-key-page_root_analyze_group)) [data-testid="stCheckbox"] input[type="checkbox"] {{
        accent-color: var(--accent-color) !important;
    }}
    .stApp:has(:is(.st-key-page_root_analyze_single, .st-key-page_root_analyze_group)) [data-testid="stCheckbox"] label {{
        min-block-size: 36px !important;
        cursor: pointer !important;
    }}
    .stApp:has(:is(.st-key-page_root_analyze_single, .st-key-page_root_analyze_group)) [data-testid="stCheckbox"] label span[data-testid="stMarkdownContainer"] p {{
        font-size: 13.5px !important;
        font-weight: 500 !important;
        color: var(--primary-text) !important;
    }}
    .stApp:has(:is(.st-key-page_root_analyze_single, .st-key-page_root_analyze_group)) [data-testid="stCheckbox"]:not(:has(input[role="switch"])) label > span:first-child + div,
    .stApp:has(:is(.st-key-page_root_analyze_single, .st-key-page_root_analyze_group)) [data-testid="stCheckbox"] [data-baseweb="checkbox"] > span:first-child {{
        background: var(--dropzone-bg) !important;
        background-color: var(--dropzone-bg) !important;
        border-color: var(--sp-dropzone-border) !important;
        border-radius: 4px !important;
    }}
    .stApp:has(:is(.st-key-page_root_analyze_single, .st-key-page_root_analyze_group)) [data-testid="stCheckbox"]:not(:has(input[role="switch"])) label:has(input:checked) > span:first-child + div,
    .stApp:has(:is(.st-key-page_root_analyze_single, .st-key-page_root_analyze_group)) [data-testid="stCheckbox"] [data-baseweb="checkbox"] input:checked + div {{
        background: var(--accent-color) !important;
        background-color: var(--accent-color) !important;
        border-color: var(--accent-color) !important;
        color: #FFFFFF !important;
    }}
    .stApp:has(:is(.st-key-page_root_analyze_single, .st-key-page_root_analyze_group)) [data-testid="stCheckbox"] label:has(input:focus-visible) > span:first-child + div {{
        outline: 2px solid var(--accent-color) !important;
        outline-offset: 2px !important;
    }}

    /* Analyze Action Button (Distinct enabled vs muted-purple disabled per theme) */
    .stApp:has(:is(.st-key-page_root_analyze_single, .st-key-page_root_analyze_group)) div:is(.st-key-btn_run_single_analysis, .st-key-btn_run_group_analysis) button {{
        height: 43px !important;
        min-height: 43px !important;
        border-radius: 10px !important;
        font-size: 14.5px !important;
        font-weight: 650 !important;
        background: linear-gradient(135deg, #8754E5 0%, #7137C7 100%) !important;
        background-color: #7735E8 !important;
        border: 1px solid rgba(177, 138, 244, 0.44) !important;
        color: #FFFFFF !important;
        box-shadow: 0 4px 16px rgba(119, 53, 232, 0.30) !important;
    }}
    .stApp:has(:is(.st-key-page_root_analyze_single, .st-key-page_root_analyze_group)) div:is(.st-key-btn_run_single_analysis, .st-key-btn_run_group_analysis) button:hover:not(:disabled) {{
        background: linear-gradient(135deg, #9464EC 0%, #7D44D4 100%) !important;
        background-color: #8448EA !important;
        border-color: #C4B5FD !important;
        box-shadow: 0 6px 20px rgba(119, 53, 232, 0.40) !important;
        transform: translateY(-1px) !important;
    }}
    .stApp:not([data-theme="light"]):has(:is(.st-key-page_root_analyze_single, .st-key-page_root_analyze_group)) div:is(.st-key-btn_run_single_analysis, .st-key-btn_run_group_analysis) button:disabled,
    .stApp:not([data-theme="light"]):has(:is(.st-key-page_root_analyze_single, .st-key-page_root_analyze_group)) div:is(.st-key-btn_run_single_analysis, .st-key-btn_run_group_analysis) button:disabled:hover {{
        background: linear-gradient(135deg, rgba(117, 69, 196, 0.44) 0%, rgba(73, 51, 103, 0.68) 100%) !important;
        background-color: #493367 !important;
        border: 1px solid rgba(177, 138, 244, 0.24) !important;
        color: rgba(245, 240, 255, 0.68) !important;
        box-shadow: none !important;
        transform: none !important;
        opacity: 1 !important;
        cursor: not-allowed !important;
    }}
    .stApp:not([data-theme="light"]):has(:is(.st-key-page_root_analyze_single, .st-key-page_root_analyze_group)) div:is(.st-key-btn_run_single_analysis, .st-key-btn_run_group_analysis) button:disabled * {{
        color: rgba(245, 240, 255, 0.68) !important;
    }}
    .stApp[data-theme="light"]:has(:is(.st-key-page_root_analyze_single, .st-key-page_root_analyze_group)) div:is(.st-key-btn_run_single_analysis, .st-key-btn_run_group_analysis) button:disabled,
    .stApp[data-theme="light"]:has(:is(.st-key-page_root_analyze_single, .st-key-page_root_analyze_group)) div:is(.st-key-btn_run_single_analysis, .st-key-btn_run_group_analysis) button:disabled:hover {{
        background: linear-gradient(135deg, #E2D6FA 0%, #D4C3F5 100%) !important;
        background-color: #D9CAF6 !important;
        border: 1px solid #C6B2EE !important;
        color: #543792 !important;
        box-shadow: none !important;
        transform: none !important;
        opacity: 1 !important;
        cursor: not-allowed !important;
    }}
    .stApp[data-theme="light"]:has(:is(.st-key-page_root_analyze_single, .st-key-page_root_analyze_group)) div:is(.st-key-btn_run_single_analysis, .st-key-btn_run_group_analysis) button:disabled * {{
        color: #543792 !important;
    }}

    /* Analysis Status Bar & Waiting Panel */
    .stApp:has(:is(.st-key-page_root_analyze_single, .st-key-page_root_analyze_group)) .av-state-strip {{
        background: var(--sp-status-bg) !important;
        background-color: var(--sp-status-bg) !important;
        border: 1px solid var(--border-color) !important;
        border-radius: 11px !important;
        padding: 9px 14px !important;
        margin: 2px 0 10px 0 !important;
        box-shadow: var(--sp-card-shadow) !important;
    }}
    .stApp:has(:is(.st-key-page_root_analyze_single, .st-key-page_root_analyze_group)) .av-state-strip-label {{
        color: var(--secondary-text) !important;
        font-size: 13px !important;
    }}
    .stApp:has(:is(.st-key-page_root_analyze_single, .st-key-page_root_analyze_group)) .av-state-pill.tone-waiting {{
        background: var(--sp-pill-bg) !important;
        background-color: var(--sp-pill-bg) !important;
        border: 1px solid var(--sp-pill-border) !important;
        color: var(--sp-pill-text) !important;
    }}
    .stApp:has(:is(.st-key-page_root_analyze_single, .st-key-page_root_analyze_group)) .live-empty-results-card {{
        background: var(--sp-empty-bg) !important;
        background-color: var(--sp-empty-bg) !important;
        border: 1.25px dashed var(--sp-dropzone-border) !important;
        border-radius: 14px !important;
        min-height: 176px !important;
        padding: 18px 20px !important;
    }}
    .stApp:has(:is(.st-key-page_root_analyze_single, .st-key-page_root_analyze_group)) .empty-icon-circle {{
        width: 48px !important;
        height: 48px !important;
        margin-bottom: 10px !important;
        background: var(--sp-icon-bg) !important;
        border: 1px solid var(--sp-icon-border) !important;
    }}
    .stApp:has(:is(.st-key-page_root_analyze_single, .st-key-page_root_analyze_group)) .empty-icon-circle svg {{
        width: 22px !important;
        height: 22px !important;
        stroke: var(--accent-color) !important;
    }}
    .stApp:has(:is(.st-key-page_root_analyze_single, .st-key-page_root_analyze_group)) .empty-results-title {{
        font-size: 15.5px !important;
        font-weight: 700 !important;
        color: var(--primary-text) !important;
        margin-bottom: 5px !important;
    }}
    .stApp:has(:is(.st-key-page_root_analyze_single, .st-key-page_root_analyze_group)) .empty-results-desc {{
        font-size: 13px !important;
        color: var(--secondary-text) !important;
        max-width: 360px !important;
    }}

    /* Shared Expanders, Export Buttons & Single Person Results */
    .stApp:has(:is(.st-key-page_root_analyze_single, .st-key-page_root_analyze_group)) [data-testid="stExpander"] details {{
        background: var(--sp-status-bg) !important;
        border: 1px solid var(--border-color) !important;
        border-radius: 12px !important;
    }}
    .stApp:has(:is(.st-key-page_root_analyze_single, .st-key-page_root_analyze_group)) :is(.st-key-single_export_row, .st-key-group_export_row) [data-testid="stDownloadButton"] button {{
        background: var(--back-btn-bg) !important;
        border: 1px solid var(--back-btn-border) !important;
        color: var(--primary-text) !important;
        border-radius: 10px !important;
    }}
    .stApp:has(:is(.st-key-page_root_analyze_single, .st-key-page_root_analyze_group)) :is(.st-key-single_export_row, .st-key-group_export_row) [data-testid="stDownloadButton"] button:hover {{
        background: var(--back-btn-hover-bg) !important;
        border-color: var(--accent-color) !important;
        color: var(--back-btn-hover-text) !important;
    }}
    .stApp:has(.st-key-page_root_analyze_single) :is(.st-key-single-left-panel, .st-key-single-right-panel) {{
        background: var(--card-bg) !important;
        border: 1px solid var(--border-color) !important;
        box-shadow: var(--sp-card-shadow) !important;
    }}
    .stApp:has(.st-key-page_root_analyze_single) :is(.st-key-single-image-stage, .st-key-single-crop-stage) {{
        background: var(--dropzone-bg) !important;
        border: 1px solid var(--border-color) !important;
    }}
    .stApp:has(.st-key-page_root_analyze_single) .single-sub-head {{
        color: var(--accent-color) !important;
    }}
    .stApp:has(.st-key-page_root_analyze_single) .st-key-single-right-panel {{
        container-type: inline-size !important;
        width: 100% !important;
    }}
    .stApp:has(.st-key-page_root_analyze_single) .single-details-grid {{
        grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
    }}
    @container (max-width: 470px) {{
        .stApp:has(.st-key-page_root_analyze_single) .single-details-grid {{
            grid-template-columns: 1fr !important;
        }}
        .stApp:has(.st-key-page_root_analyze_single) .single-details-col.is-emo {{
            padding: 10px 0 0 0 !important;
            border-left: none !important;
            border-top: 1px solid var(--border-color) !important;
        }}
    }}
    .stApp:has(.st-key-page_root_analyze_single) .single-kv-row {{
        flex-wrap: wrap !important;
        gap: 3px 10px !important;
    }}
    .stApp:has(.st-key-page_root_analyze_single) .single-kv-lbl {{
        white-space: normal !important;
        overflow-wrap: break-word !important;
        min-width: 0 !important;
    }}
    .stApp:has(.st-key-page_root_analyze_single) .single-kv-val {{
        overflow-wrap: break-word !important;
        word-break: normal !important;
        margin-left: auto !important;
    }}

    /* Group Analysis Viewport Rhythm & Results (KPIs, Charts, Face Cards, Progress, Pagination) */
    .stApp:has(.st-key-page_root_analyze_group .av-page-ready[data-route="analyze_group"]) .stMainBlockContainer.block-container,
    .stApp:has(.st-key-page_root_analyze_group .av-page-ready[data-route="analyze_group"]) [data-testid="stMainBlockContainer"],
    .stApp:has(.st-key-page_root_analyze_group .av-page-ready[data-route="analyze_group"]) [data-testid="stAppViewContainer"] .block-container,
    .stApp:has(.av-route-intent[data-target-route="analyze_group"]):has(.st-key-page_root_analyze_group .av-page-ready[data-route="analyze_group"]) .stMainBlockContainer.block-container,
    .stApp:has(.av-route-intent[data-target-route="analyze_group"]):has(.st-key-page_root_analyze_group .av-page-ready[data-route="analyze_group"]) [data-testid="stMainBlockContainer"],
    .stApp:has(.av-route-intent[data-target-route="analyze_group"]):has(.st-key-page_root_analyze_group .av-page-ready[data-route="analyze_group"]) [data-testid="stAppViewContainer"] .block-container {{
        padding-top: 8px !important;
        padding-bottom: 18px !important;
    }}
    .stApp:has(.st-key-page_root_analyze_group) .st-key-group_back_btn {{
        margin-bottom: 6px !important;
    }}
    .stApp:has(.st-key-page_root_analyze_group) .analyze-page-header {{
        margin-bottom: 10px !important;
    }}
    .stApp:has(.st-key-page_root_analyze_group) .st-key-group_upload_card {{
        padding: 14px 20px !important;
        margin-bottom: 8px !important;
    }}
    .stApp:has(.st-key-page_root_analyze_group) .st-key-group_upload_card [data-testid="stFileUploaderDropzone"] {{
        padding: 14px 18px !important;
        min-height: 70px !important;
    }}
    .stApp:has(.st-key-page_root_analyze_group) .av-state-strip {{
        margin: 0 0 8px 0 !important;
    }}
    .stApp:has(.st-key-page_root_analyze_group) .live-empty-results-card {{
        min-height: 156px !important;
        padding: 14px 20px !important;
    }}
    .stApp:has(.st-key-page_root_analyze_group) [data-testid="stMetric"] {{
        background: var(--card-bg) !important;
        border: 1px solid var(--border-color) !important;
        border-radius: 12px !important;
        padding: 12px 14px !important;
        min-width: 0 !important;
        box-shadow: var(--sp-card-shadow) !important;
    }}
    .stApp:has(.st-key-page_root_analyze_group) [data-testid="stMetricLabel"] {{
        overflow: visible !important;
    }}
    .stApp:has(.st-key-page_root_analyze_group) [data-testid="stMetricLabel"] p {{
        color: var(--secondary-text) !important;
        font-size: 12.5px !important;
        font-weight: 500 !important;
        white-space: normal !important;
        line-height: 1.3 !important;
    }}
    .stApp:has(.st-key-page_root_analyze_group) [data-testid="stMetricValue"] {{
        color: var(--primary-text) !important;
        font-weight: 700 !important;
    }}
    .stApp:has(.st-key-page_root_analyze_group) .st-key-group_status_card [data-testid="stVerticalBlockBorderWrapper"] {{
        background: var(--card-bg) !important;
        background-color: var(--card-bg) !important;
        border: 1px solid var(--border-color) !important;
        border-radius: 14px !important;
        box-shadow: var(--sp-card-shadow) !important;
    }}
    .stApp:has(.st-key-page_root_analyze_group) .st-key-group_status_card [data-testid="stImage"] img {{
        border-radius: 12px !important;
        border: 1px solid var(--border-color) !important;
        box-shadow: var(--sp-card-shadow) !important;
    }}
    .stApp:has(.st-key-page_root_analyze_group) .group-face-grid-card {{
        background: var(--card-bg) !important;
        border: 1px solid var(--border-color) !important;
        border-radius: 14px !important;
        box-shadow: var(--sp-card-shadow) !important;
        color: var(--primary-text) !important;
    }}
    .stApp:has(.st-key-page_root_analyze_group) .group-card-thumb-frame {{
        background: var(--dropzone-bg) !important;
        border: 1px solid var(--border-color) !important;
    }}
    .stApp:has(.st-key-page_root_analyze_group) .group-section-heading {{
        color: var(--accent-color) !important;
    }}
    .stApp:has(.st-key-page_root_analyze_group) .group-face-label,
    .stApp:has(.st-key-page_root_analyze_group) .group-emotion-list {{
        color: var(--primary-text) !important;
    }}
    .stApp:has(.st-key-page_root_analyze_group) .group-detail-row {{
        flex-wrap: wrap !important;
        gap: 3px 10px !important;
        border-bottom-color: var(--border-subtle) !important;
    }}
    .stApp:has(.st-key-page_root_analyze_group) .group-detail-label,
    .stApp:has(.st-key-page_root_analyze_group) .group-card-notes {{
        color: var(--muted-text) !important;
    }}
    .stApp:has(.st-key-page_root_analyze_group) .group-detail-label {{
        white-space: nowrap !important;
    }}
    .stApp:has(.st-key-page_root_analyze_group) .group-detail-value {{
        color: var(--primary-text) !important;
        overflow-wrap: break-word !important;
        word-break: normal !important;
        margin-left: auto !important;
    }}
    .stApp:has(.st-key-page_root_analyze_group) .group-gender-badge {{
        background: var(--sp-pill-bg) !important;
        border: 1px solid var(--sp-pill-border) !important;
        color: var(--sp-pill-text) !important;
    }}
    .stApp:has(.st-key-page_root_analyze_group) .group-progress-card {{
        background: var(--card-bg) !important;
        border: 1px solid var(--border-color) !important;
        box-shadow: var(--sp-card-shadow) !important;
    }}
    .stApp:has(.st-key-page_root_analyze_group) :is(.st-key-group_cancel_btn, [class*="st-key-group_page_prev_"], [class*="st-key-group_page_next_"]) div[data-testid="stButton"] > button {{
        background: var(--back-btn-bg) !important;
        border: 1px solid var(--back-btn-border) !important;
        color: var(--primary-text) !important;
        border-radius: 10px !important;
    }}
    .stApp:has(.st-key-page_root_analyze_group) :is(.st-key-group_cancel_btn, [class*="st-key-group_page_prev_"], [class*="st-key-group_page_next_"]) div[data-testid="stButton"] > button:hover:not(:disabled) {{
        background: var(--back-btn-hover-bg) !important;
        border-color: var(--accent-color) !important;
        color: var(--back-btn-hover-text) !important;
    }}

    /* Tablet / Narrow Pane KPI Wrapping on Group Analysis */
    @media (max-width: 1020px) {{
        .stApp:has(.st-key-page_root_analyze_group) [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) {{
            flex-wrap: wrap !important;
            gap: 10px !important;
        }}
        .stApp:has(.st-key-page_root_analyze_group) [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) > [data-testid="stColumn"] {{
            flex: 1 1 calc(50% - 10px) !important;
            width: calc(50% - 10px) !important;
            min-width: 145px !important;
        }}
    }}

    /* Mobile Responsive Containment & Chart Stacking on Analyze Subpages */
    @media (max-width: 850px) {{
        .stApp:has(.st-key-page_root_analyze_single .av-page-ready[data-route="analyze_single"], .st-key-page_root_analyze_group .av-page-ready[data-route="analyze_group"]) .stMainBlockContainer.block-container,
        .stApp:has(.st-key-page_root_analyze_single .av-page-ready[data-route="analyze_single"], .st-key-page_root_analyze_group .av-page-ready[data-route="analyze_group"]) [data-testid="stMainBlockContainer"],
        .stApp:has(.st-key-page_root_analyze_single .av-page-ready[data-route="analyze_single"], .st-key-page_root_analyze_group .av-page-ready[data-route="analyze_group"]) [data-testid="stAppViewContainer"] .block-container,
        .stApp:has(.av-route-intent:is([data-target-route="analyze_single"], [data-target-route="analyze_group"])):has(.st-key-page_root_analyze_single .av-page-ready[data-route="analyze_single"], .st-key-page_root_analyze_group .av-page-ready[data-route="analyze_group"]) .stMainBlockContainer.block-container,
        .stApp:has(.av-route-intent:is([data-target-route="analyze_single"], [data-target-route="analyze_group"])):has(.st-key-page_root_analyze_single .av-page-ready[data-route="analyze_single"], .st-key-page_root_analyze_group .av-page-ready[data-route="analyze_group"]) [data-testid="stMainBlockContainer"],
        .stApp:has(.av-route-intent:is([data-target-route="analyze_single"], [data-target-route="analyze_group"])):has(.st-key-page_root_analyze_single .av-page-ready[data-route="analyze_single"], .st-key-page_root_analyze_group .av-page-ready[data-route="analyze_group"]) [data-testid="stAppViewContainer"] .block-container {{
            padding: 12px 16px 24px !important;
        }}
        .stApp:has(:is(.st-key-page_root_analyze_single, .st-key-page_root_analyze_group)) .analyze-header-title {{
            font-size: 25px !important;
        }}
        .stApp:has(:is(.st-key-page_root_analyze_single, .st-key-page_root_analyze_group)) .av-state-strip {{
            flex-wrap: wrap !important;
        }}
        .stApp:has(.st-key-page_root_analyze_group) [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {{
            min-width: 0 !important;
        }}
    }}
    @media (max-width: 720px) {{
        .stApp:has(.st-key-page_root_analyze_group) [data-testid="stHorizontalBlock"]:has([data-testid="stVegaLiteChart"], .live-empty-results-card) {{
            flex-wrap: wrap !important;
            gap: 12px !important;
        }}
        .stApp:has(.st-key-page_root_analyze_group) [data-testid="stHorizontalBlock"]:has([data-testid="stVegaLiteChart"], .live-empty-results-card) > [data-testid="stColumn"] {{
            flex: 1 1 100% !important;
            width: 100% !important;
            min-width: 100% !important;
        }}
        .stApp:has(.st-key-page_root_analyze_group) [data-testid="stHorizontalBlock"]:has([data-testid="stVegaLiteChart"], .live-empty-results-card) [data-testid="stVerticalBlockBorderWrapper"] {{
            height: auto !important;
            min-height: 200px !important;
        }}
        .stApp:has(.st-key-page_root_analyze_group) .st-key-group_export_row [data-testid="stHorizontalBlock"] {{
            flex-wrap: wrap !important;
            gap: 8px !important;
        }}
        .stApp:has(.st-key-page_root_analyze_group) .st-key-group_export_row [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {{
            flex: 1 1 calc(50% - 8px) !important;
            width: calc(50% - 8px) !important;
            min-width: 140px !important;
        }}
    }}

    /* History Page Container Alignment & Mobile Padding */
    .stApp:has([class*="st-key-page_root_history"] .av-page-ready[data-nav="history"]) .stMainBlockContainer.block-container,
    .stApp:has([class*="st-key-page_root_history"] .av-page-ready[data-nav="history"]) [data-testid="stMainBlockContainer"],
    .stApp:has([class*="st-key-page_root_history"] .av-page-ready[data-nav="history"]) [data-testid="stAppViewContainer"] .block-container,
    .stApp:has(.av-route-intent[data-target-nav="history"]):has([class*="st-key-page_root_history"] .av-page-ready[data-nav="history"]) .stMainBlockContainer.block-container,
    .stApp:has(.av-route-intent[data-target-nav="history"]):has([class*="st-key-page_root_history"] .av-page-ready[data-nav="history"]) [data-testid="stMainBlockContainer"],
    .stApp:has(.av-route-intent[data-target-nav="history"]):has([class*="st-key-page_root_history"] .av-page-ready[data-nav="history"]) [data-testid="stAppViewContainer"] .block-container {{
        max-width: 1280px !important;
        padding: 18px clamp(26px, 2.8vw, 44px) 28px !important;
        position: relative !important;
        z-index: 1 !important;
    }}
    @media (max-width: 960px) {{
        .stApp:has([class*="st-key-page_root_history"] .av-page-ready[data-nav="history"]) .stMainBlockContainer.block-container,
        .stApp:has([class*="st-key-page_root_history"] .av-page-ready[data-nav="history"]) [data-testid="stMainBlockContainer"],
        .stApp:has([class*="st-key-page_root_history"] .av-page-ready[data-nav="history"]) [data-testid="stAppViewContainer"] .block-container,
        .stApp:has(.av-route-intent[data-target-nav="history"]):has([class*="st-key-page_root_history"] .av-page-ready[data-nav="history"]) .stMainBlockContainer.block-container,
        .stApp:has(.av-route-intent[data-target-nav="history"]):has([class*="st-key-page_root_history"] .av-page-ready[data-nav="history"]) [data-testid="stMainBlockContainer"],
        .stApp:has(.av-route-intent[data-target-nav="history"]):has([class*="st-key-page_root_history"] .av-page-ready[data-nav="history"]) [data-testid="stAppViewContainer"] .block-container {{
            padding: 44px 16px 24px !important;
        }}
    }}
    </style>
    """ if not AUTH_WELCOME_PENDING else "",
    unsafe_allow_html=True,
)

# Strictly scoped component overrides for Facial Emotion Detection (injected immediately after LIVE_CAMERA_CSS)
FACIAL_EMOTION_PAGE_CSS = """
<style>
.st-key-page_root_emotion:has(.st-key-emotion_mode_segmented [role="radiogroup"] > :first-child input:checked)
    [data-testid="stLayoutWrapper"]:has(> :is(.st-key-emo_camera_display_card, .st-key-emo_state_slot_camera, .st-key-emo_results_camera)),
.st-key-page_root_emotion:has(.st-key-emotion_mode_segmented [role="radiogroup"] > :nth-child(2) input:checked)
    [data-testid="stLayoutWrapper"]:has(> :is(.st-key-emo_upload_display_card, .st-key-emo_state_slot_upload, .st-key-emo_results_upload)) {
    display: none !important;
}

.st-key-page_root_emotion:not(:has(.st-key-emotion_mode_segmented [role="radiogroup"] > :nth-child(2) input:checked)):has(.st-key-emo_upload_display_card)
    [data-testid="stLayoutWrapper"]:has(> .st-key-emo_mode_loading),
.st-key-page_root_emotion:has(.st-key-emotion_mode_segmented [role="radiogroup"] > :nth-child(2) input:checked):has(.st-key-emo_camera_display_card)
    [data-testid="stLayoutWrapper"]:has(> .st-key-emo_mode_loading) {
    display: none !important;
}

.st-key-page_root_emotion:not(:has(.st-key-emotion_mode_segmented [role="radiogroup"] > :nth-child(2) input:checked)):has(.st-key-emo_results_upload :is(.av-processing-lock, .emotion-result-card, .live-empty-results-card))
    [data-testid="stElementContainer"]:has(.av-emotion-mode-result),
.st-key-page_root_emotion:has(.st-key-emotion_mode_segmented [role="radiogroup"] > :nth-child(2) input:checked):has(.st-key-emo_results_camera :is(.av-processing-lock, .emotion-result-card, .live-empty-results-card))
    [data-testid="stElementContainer"]:has(.av-emotion-mode-result),
.st-key-page_root_emotion [data-testid="stLayoutWrapper"]:has(> :is(.st-key-emo_results_upload, .st-key-emo_results_camera)):not(:has(:is(.av-processing-lock, .emotion-result-card, .live-empty-results-card))),
.st-key-page_root_emotion [data-testid="stLayoutWrapper"]:has(> .st-key-emo_result_progress):not(:has(> .st-key-emo_result_progress .av-processing-lock)),
.st-key-page_root_emotion [data-testid="stLayoutWrapper"]:has(> .st-key-emo_result_chips):not(:has(> .st-key-emo_result_chips button)),
.st-key-page_root_emotion :is(.st-key-emo_results_upload, .st-key-emo_results_camera):has(.av-processing-lock)
    [data-testid="stLayoutWrapper"]:has(> :is(.st-key-emo_result_header, .st-key-emo_result_chips, .st-key-emo_result_body)),
.st-key-page_root_emotion :is(.st-key-emo_results_upload, .st-key-emo_results_camera):has(.st-key-emo_result_body [data-emo-single-result], .st-key-emo_result_body .live-empty-results-card)
    [data-testid="stLayoutWrapper"]:has(> .st-key-emo_result_chips) {
    display: none !important;
}

/* Layout container, columns & header rhythm */
.stApp:has(.st-key-page_root_emotion .av-page-ready[data-route="emotion"]) .stMainBlockContainer.block-container,
.stApp:has(.st-key-page_root_emotion .av-page-ready[data-route="emotion"]) [data-testid="stMainBlockContainer"],
.stApp:has(.st-key-page_root_emotion .av-page-ready[data-route="emotion"]) [data-testid="stAppViewContainer"] .block-container,
.stApp:has(.av-route-intent[data-target-route="emotion"]):has(.st-key-page_root_emotion .av-page-ready[data-route="emotion"]) .stMainBlockContainer.block-container,
.stApp:has(.av-route-intent[data-target-route="emotion"]):has(.st-key-page_root_emotion .av-page-ready[data-route="emotion"]) [data-testid="stMainBlockContainer"],
.stApp:has(.av-route-intent[data-target-route="emotion"]):has(.st-key-page_root_emotion .av-page-ready[data-route="emotion"]) [data-testid="stAppViewContainer"] .block-container {
    max-width: 1280px !important;
    padding: 16px clamp(26px, 2.8vw, 40px) 28px !important;
    position: relative !important;
    z-index: 1 !important;
}
.stApp:has(.av-emotion-page-anchor) .live-camera-header-wrap {
    margin-bottom: 18px !important;
}
.stApp:has(.av-emotion-page-anchor) .live-camera-top-row {
    margin-bottom: 10px !important;
}
.stApp:has(.av-emotion-page-anchor) .header-breadcrumb {
    font-size: 13.5px !important;
}
.stApp:has(.av-emotion-page-anchor) :is(.breadcrumb-app, .breadcrumb-parent) {
    color: var(--muted-text) !important;
    font-weight: 500 !important;
}
.stApp:has(.av-emotion-page-anchor) .breadcrumb-sep {
    color: var(--muted-text) !important;
    opacity: 0.72 !important;
}
.stApp:has(.av-emotion-page-anchor) .breadcrumb-current {
    color: var(--primary-text) !important;
    font-weight: 600 !important;
}
.stApp:has(.av-emotion-page-anchor) .camera-title-row {
    gap: 13px !important;
    margin-bottom: 8px !important;
}
.stApp:has(.av-emotion-page-anchor) .camera-title-icon-badge {
    width: 44px !important;
    height: 44px !important;
    min-width: 44px !important;
    min-height: 44px !important;
    border-radius: 12px !important;
    background: var(--sp-icon-bg) !important;
    border: 1px solid var(--sp-icon-border) !important;
}
.stApp:not([data-theme="light"]):has(.av-emotion-page-anchor) .camera-title-icon-badge svg {
    stroke: var(--accent-purple) !important;
    color: var(--accent-purple) !important;
}
.stApp[data-theme="light"]:has(.av-emotion-page-anchor) .camera-title-icon-badge svg {
    stroke: var(--accent-color) !important;
    color: var(--accent-color) !important;
}
.stApp:has(.av-emotion-page-anchor) .camera-header-title {
    font-size: 31px !important;
    font-weight: 750 !important;
    color: var(--primary-text) !important;
    line-height: 1.2 !important;
}
.stApp:has(.av-emotion-page-anchor) .camera-header-desc {
    font-size: 14.5px !important;
    color: var(--secondary-text) !important;
    margin: 0 0 10px 0 !important;
}

/* Privacy & Camera Information Banner */
.stApp:not([data-theme="light"]):has(.av-emotion-page-anchor) .camera-security-banner {
    background: rgba(37, 27, 57, 0.88) !important;
    border: 1px solid #443258 !important;
    border-radius: 11px !important;
    padding: 9px 15px !important;
    color: #E2D8F5 !important;
}
.stApp:not([data-theme="light"]):has(.av-emotion-page-anchor) .camera-security-banner svg,
.stApp:not([data-theme="light"]):has(.av-emotion-page-anchor) .camera-security-banner .banner-info-icon {
    color: var(--accent-purple) !important;
    stroke: var(--accent-purple) !important;
}
.stApp[data-theme="light"]:has(.av-emotion-page-anchor) .camera-security-banner {
    background: #F0E8FC !important;
    border: 1px solid #DFD2F7 !important;
    border-radius: 11px !important;
    padding: 9px 15px !important;
    color: #3D2473 !important;
}
.stApp[data-theme="light"]:has(.av-emotion-page-anchor) .camera-security-banner svg,
.stApp[data-theme="light"]:has(.av-emotion-page-anchor) .camera-security-banner .banner-info-icon {
    color: var(--accent-color) !important;
    stroke: var(--accent-color) !important;
}

/* Two-Column Alignment */
.stApp:has(.av-emotion-page-anchor) [data-testid="stHorizontalBlock"]:has(.st-key-emotion_mode_segmented) {
    align-items: flex-start !important;
    gap: clamp(28px, 3vw, 48px) !important;
}
.stApp:has(.av-emotion-page-anchor) [data-testid="stHorizontalBlock"]:has(.st-key-emotion_mode_segmented) > [data-testid="stColumn"] > [data-testid="stVerticalBlock"] {
    gap: 14px !important;
}

/* Upload Image & Camera Snapshot Tabs */
.stApp:not([data-theme="light"]):has(.av-emotion-page-anchor) div.st-key-emotion_mode_segmented div[role="radiogroup"] {
    background: #1B1628 !important;
    border: 1px solid #443258 !important;
    border-radius: 12px !important;
    padding: 4px !important;
    gap: 4px !important;
    min-height: 46px !important;
}
.stApp[data-theme="light"]:has(.av-emotion-page-anchor) div.st-key-emotion_mode_segmented div[role="radiogroup"] {
    background: #FFFFFF !important;
    border: 1px solid #DFD2F7 !important;
    border-radius: 12px !important;
    padding: 4px !important;
    gap: 4px !important;
    min-height: 46px !important;
    box-shadow: 0 2px 8px rgba(83, 42, 145, 0.05) !important;
}
.stApp:has(.av-emotion-page-anchor) div.st-key-emotion_mode_segmented div[role="radiogroup"] label {
    padding: 8px 12px !important;
    border-radius: 9px !important;
    min-height: 36px !important;
}
.stApp:not([data-theme="light"]):has(.av-emotion-page-anchor) div.st-key-emotion_mode_segmented div[role="radiogroup"] label:not([data-selected="true"]):not(:has(input:checked)):hover {
    background: rgba(168, 121, 245, 0.10) !important;
}
.stApp[data-theme="light"]:has(.av-emotion-page-anchor) div.st-key-emotion_mode_segmented div[role="radiogroup"] label:not([data-selected="true"]):not(:has(input:checked)):hover {
    background: #F5F0FF !important;
}
.stApp:not([data-theme="light"]):has(.av-emotion-page-anchor) div.st-key-emotion_mode_segmented label:not([data-selected="true"]):not(:has(input:checked)) [data-testid="stMarkdownContainer"] p {
    color: #CDC2DF !important;
    font-weight: 550 !important;
}
.stApp[data-theme="light"]:has(.av-emotion-page-anchor) div.st-key-emotion_mode_segmented label:not([data-selected="true"]):not(:has(input:checked)) [data-testid="stMarkdownContainer"] p {
    color: #51476B !important;
    font-weight: 550 !important;
}
.stApp:not([data-theme="light"]):has(.av-emotion-page-anchor) div.st-key-emotion_mode_segmented div[data-selected="true"] label,
.stApp:not([data-theme="light"]):has(.av-emotion-page-anchor) div.st-key-emotion_mode_segmented label[data-selected="true"],
.stApp:not([data-theme="light"]):has(.av-emotion-page-anchor) div.st-key-emotion_mode_segmented label:has(input:checked) {
    background: linear-gradient(180deg, #432B66 0%, #35234D 100%) !important;
    border: 1px solid #8E5CE6 !important;
    box-shadow: 0 1px 4px rgba(0, 0, 0, 0.22) !important;
}
.stApp:not([data-theme="light"]):has(.av-emotion-page-anchor) div.st-key-emotion_mode_segmented div[data-selected="true"] label [data-testid="stMarkdownContainer"] p,
.stApp:not([data-theme="light"]):has(.av-emotion-page-anchor) div.st-key-emotion_mode_segmented label[data-selected="true"] [data-testid="stMarkdownContainer"] p,
.stApp:not([data-theme="light"]):has(.av-emotion-page-anchor) div.st-key-emotion_mode_segmented label:has(input:checked) [data-testid="stMarkdownContainer"] p {
    color: #F5F0FF !important;
    font-weight: 650 !important;
}
.stApp[data-theme="light"]:has(.av-emotion-page-anchor) div.st-key-emotion_mode_segmented div[data-selected="true"] label,
.stApp[data-theme="light"]:has(.av-emotion-page-anchor) div.st-key-emotion_mode_segmented label[data-selected="true"],
.stApp[data-theme="light"]:has(.av-emotion-page-anchor) div.st-key-emotion_mode_segmented label:has(input:checked) {
    background: #EDE3FC !important;
    border: 1px solid #8A52EA !important;
    box-shadow: none !important;
}
.stApp[data-theme="light"]:has(.av-emotion-page-anchor) div.st-key-emotion_mode_segmented div[data-selected="true"] label [data-testid="stMarkdownContainer"] p,
.stApp[data-theme="light"]:has(.av-emotion-page-anchor) div.st-key-emotion_mode_segmented label[data-selected="true"] [data-testid="stMarkdownContainer"] p,
.stApp[data-theme="light"]:has(.av-emotion-page-anchor) div.st-key-emotion_mode_segmented label:has(input:checked) [data-testid="stMarkdownContainer"] p {
    color: #4C1D95 !important;
    font-weight: 650 !important;
}
.stApp:has(.av-emotion-page-anchor) div.st-key-emotion_mode_segmented label:has(input:focus-visible) {
    outline: 2px solid var(--accent-color) !important;
    outline-offset: 2px !important;
}

/* Input Status Bar & Semantic Status Pills */
.stApp:has(.av-emotion-page-anchor) .av-state-strip {
    background: var(--sp-status-bg) !important;
    background-color: var(--sp-status-bg) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: 12px !important;
    padding: 10px 14px !important;
    min-height: 46px !important;
    box-shadow: var(--sp-card-shadow) !important;
}
.stApp:has(.av-emotion-page-anchor) .av-state-strip-label {
    color: var(--secondary-text) !important;
    font-size: 13px !important;
}
.stApp:has(.av-emotion-page-anchor) .av-state-pill.tone-waiting {
    background: var(--sp-pill-bg) !important;
    background-color: var(--sp-pill-bg) !important;
    border: 1px solid var(--sp-pill-border) !important;
    color: var(--sp-pill-text) !important;
}
.stApp:not([data-theme="light"]):has(.av-emotion-page-anchor) .av-state-pill.tone-working {
    background: #35234D !important;
    border-color: #9560E8 !important;
    color: #E9DDFB !important;
}
.stApp[data-theme="light"]:has(.av-emotion-page-anchor) .av-state-pill.tone-working {
    background: #EDE3FC !important;
    border-color: #C4B5FD !important;
    color: #6D28D9 !important;
}
.stApp:not([data-theme="light"]):has(.av-emotion-page-anchor) .av-state-pill.tone-ready {
    background: rgba(16, 185, 129, 0.14) !important;
    border: 1px solid rgba(16, 185, 129, 0.42) !important;
    color: #34D399 !important;
}
.stApp[data-theme="light"]:has(.av-emotion-page-anchor) .av-state-pill.tone-ready {
    background: #ECFDF5 !important;
    border: 1px solid #6EE7B7 !important;
    color: #047857 !important;
}
.stApp:not([data-theme="light"]):has(.av-emotion-page-anchor) .av-state-pill.tone-error {
    background: rgba(239, 68, 68, 0.15) !important;
    border: 1px solid rgba(239, 68, 68, 0.45) !important;
    color: #FCA5A5 !important;
}
.stApp[data-theme="light"]:has(.av-emotion-page-anchor) .av-state-pill.tone-error {
    background: #FEF2F2 !important;
    border: 1px solid #FCA5A5 !important;
    color: #B91C1C !important;
}

/* Upload Card, Dropzone & File Chips */
.stApp:has(.av-emotion-page-anchor) :is(.st-key-emo_upload_display_card, .st-key-emo_camera_display_card) {
    background: var(--card-bg) !important;
    background-color: var(--card-bg) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: 14px !important;
    padding: 14px !important;
    box-shadow: var(--sp-card-shadow) !important;
}
.stApp:has(.av-emotion-page-anchor) .st-key-emo_upload_display_card [data-testid="stFileUploaderDropzone"] {
    background: var(--dropzone-bg) !important;
    background-color: var(--dropzone-bg) !important;
    border: 1.25px dashed var(--sp-dropzone-border) !important;
    border-radius: 10px !important;
    padding: 16px 18px !important;
    min-height: 78px !important;
    transition: background 0.16s ease, border-color 0.16s ease !important;
}
.stApp:has(.av-emotion-page-anchor) .st-key-emo_upload_display_card [data-testid="stFileUploaderDropzone"]:hover {
    background: var(--sp-dropzone-hover-bg) !important;
    background-color: var(--sp-dropzone-hover-bg) !important;
    border-color: var(--accent-color) !important;
}
.stApp:has(.av-emotion-page-anchor) .st-key-emo_upload_display_card [data-testid="stFileUploaderDropzone"] :not(button):not(button *) {
    color: var(--secondary-text) !important;
}
.stApp:has(.av-emotion-page-anchor) .st-key-emo_upload_display_card [data-testid="stFileUploaderDropzone"] :is(button[data-testid="stBaseButton-secondary"], button[kind="secondary"]):not(:disabled) {
    background: linear-gradient(135deg, #8754E5 0%, #7137C7 100%) !important;
    background-color: #7735E8 !important;
    border: 1px solid rgba(177, 138, 244, 0.36) !important;
    border-radius: 9px !important;
    height: 38px !important;
    min-height: 38px !important;
    padding: 0 16px !important;
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    box-shadow: 0 2px 10px rgba(119, 53, 232, 0.24) !important;
}
.stApp:has(.av-emotion-page-anchor) .st-key-emo_upload_display_card [data-testid="stFileUploaderDropzone"] :is(button[data-testid="stBaseButton-secondary"], button[kind="secondary"]):not(:disabled):hover {
    background: linear-gradient(135deg, #9464EC 0%, #7D44D4 100%) !important;
    background-color: #8448EA !important;
    border-color: #B18AF4 !important;
}
.stApp:has(.av-emotion-page-anchor) .st-key-emo_upload_display_card [data-testid="stFileUploader"] :is([data-testid="stFileUploaderFile"], [data-testid="stFileChip"]) {
    background: var(--dropzone-bg) !important;
    border: 1px solid var(--border-color) !important;
    color: var(--primary-text) !important;
    border-radius: 10px !important;
}

/* Camera Preview Container, Take Photo Button & Error Banner (unfiltered live feed) */
.stApp:has(.av-emotion-page-anchor) .st-key-emo_camera_display_card div[data-testid="stCameraInput"] div[data-testid="stCameraInputWebcamStyledBox"],
.stApp:has(.av-emotion-page-anchor) .st-key-emo_camera_display_card div[data-testid="stCameraInput"] div[data-testid="stCameraInputContent"],
.stApp:has(.av-emotion-page-anchor) .st-key-emo_camera_display_card div[data-testid="stCameraInput"] div[data-testid="stCameraInputWebcamComponent"] > div:not(:has(button)),
.stApp:has(.av-emotion-page-anchor) .st-key-emo_camera_display_card div[data-testid="stCameraInput"] div:has(> video),
.stApp:has(.av-emotion-page-anchor) .st-key-emo_camera_display_card div[data-testid="stCameraInput"] div:has(> img) {
    border-radius: 11px !important;
    border: 1px solid var(--border-color) !important;
    background: #0C0A15 !important;
    color: #F5F0FF !important;
}
.stApp:has(.av-emotion-page-anchor) .st-key-emo_camera_display_card div[data-testid="stCameraInput"] div[data-testid="stCameraInputWebcamStyledBox"] :is(p, span, div, small, strong, em, label),
.stApp:has(.av-emotion-page-anchor) .st-key-emo_camera_display_card div[data-testid="stCameraInput"] div[data-testid="stCameraInputContent"] :is(p, span, div, small, strong, em, label),
.stApp:has(.av-emotion-page-anchor) .st-key-emo_camera_display_card div[data-testid="stCameraInput"] div[data-testid="stCameraInputWebcamComponent"] > div:not(:has(button)) :is(p, span, div, small, strong, em, label) {
    color: #F5F0FF !important;
    -webkit-text-fill-color: #F5F0FF !important;
}
.stApp:has(.av-emotion-page-anchor) .st-key-emo_camera_display_card div[data-testid="stCameraInput"] div[data-testid="stCameraInputWebcamStyledBox"] a,
.stApp:has(.av-emotion-page-anchor) .st-key-emo_camera_display_card div[data-testid="stCameraInput"] div[data-testid="stCameraInputContent"] a,
.stApp:has(.av-emotion-page-anchor) .st-key-emo_camera_display_card div[data-testid="stCameraInput"] div[data-testid="stCameraInputWebcamComponent"] > div:not(:has(button)) a {
    color: #C4B5FD !important;
    -webkit-text-fill-color: #C4B5FD !important;
}
.stApp:has(.av-emotion-page-anchor) .st-key-emo_camera_display_card div[data-testid="stCameraInput"] div[data-testid="stCameraInputWebcamStyledBox"] svg,
.stApp:has(.av-emotion-page-anchor) .st-key-emo_camera_display_card div[data-testid="stCameraInput"] div[data-testid="stCameraInputContent"] svg,
.stApp:has(.av-emotion-page-anchor) .st-key-emo_camera_display_card div[data-testid="stCameraInput"] div[data-testid="stCameraInputWebcamComponent"] > div:not(:has(button)) svg {
    color: #CDC2DF !important;
    fill: currentColor !important;
}
.stApp:has(.av-emotion-page-anchor) .st-key-emo_camera_display_card div[data-testid="stCameraInput"] video {
    filter: none !important;
    opacity: 1 !important;
    border-radius: 11px !important;
}
.stApp:has(.av-emotion-page-anchor) .st-key-emo_camera_display_card div[data-testid="stCameraInput"] button[data-testid="stCameraInputButton"] {
    width: 100% !important;
    height: 44px !important;
    min-height: 44px !important;
    border-radius: 10px !important;
    margin-top: 12px !important;
    padding: 0 20px !important;
    font-size: 15px !important;
    font-weight: 600 !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    gap: 8px !important;
    color: #FFFFFF !important;
}
.stApp:not([data-theme="light"]):has(.av-emotion-page-anchor) .st-key-emo_camera_display_card div[data-testid="stCameraInput"] button[data-testid="stCameraInputButton"]:not(:disabled) {
    background: linear-gradient(135deg, #7E4CD9 0%, #6A37BE 100%) !important;
    border: 1px solid rgba(177, 138, 244, 0.36) !important;
    box-shadow: 0 3px 12px rgba(117, 69, 196, 0.28) !important;
}
.stApp[data-theme="light"]:has(.av-emotion-page-anchor) .st-key-emo_camera_display_card div[data-testid="stCameraInput"] button[data-testid="stCameraInputButton"]:not(:disabled) {
    background: linear-gradient(135deg, #8754E5 0%, #7137C7 100%) !important;
    border: 1px solid rgba(177, 138, 244, 0.42) !important;
    box-shadow: 0 3px 12px rgba(119, 53, 232, 0.24) !important;
}
.stApp:has(.av-emotion-page-anchor) .st-key-emo_camera_display_card div[data-testid="stCameraInput"] button[data-testid="stCameraInputButton"]:hover:not(:disabled) {
    background: linear-gradient(135deg, #9160EB 0%, #7C41D3 100%) !important;
    border-color: #C4B5FD !important;
    box-shadow: 0 5px 16px rgba(119, 53, 232, 0.34) !important;
}
.stApp:not([data-theme="light"]):has(.av-emotion-page-anchor) .st-key-emo_camera_display_card div[data-testid="stCameraInput"] button[data-testid="stCameraInputButton"]:disabled {
    background: #493367 !important;
    border: 1px solid rgba(177, 138, 244, 0.22) !important;
    color: rgba(245, 240, 255, 0.65) !important;
    box-shadow: none !important;
    cursor: not-allowed !important;
    opacity: 1 !important;
}
.stApp[data-theme="light"]:has(.av-emotion-page-anchor) .st-key-emo_camera_display_card div[data-testid="stCameraInput"] button[data-testid="stCameraInputButton"]:disabled {
    background: linear-gradient(135deg, #E2D6FA 0%, #D4C3F5 100%) !important;
    border: 1px solid #C6B2EE !important;
    color: #543792 !important;
    box-shadow: none !important;
    cursor: not-allowed !important;
    opacity: 1 !important;
}
.stApp:has(.av-emotion-page-anchor) .st-key-emo_camera_display_card div[data-testid="stCameraInput"] button[data-testid="stCameraInputButton"]:focus-visible {
    outline: 2px solid var(--accent-color) !important;
    outline-offset: 2px !important;
}
.stApp:has(.av-emotion-page-anchor) :is(.st-key-emo_upload_display_card, .st-key-emo_camera_display_card) .camera-preview-frame {
    margin-top: 10px !important;
    background: var(--dropzone-bg) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: 12px !important;
}
.stApp[data-theme="light"]:has(.av-emotion-page-anchor) .live-camera-error-banner {
    background: #FEF2F2 !important;
    border-color: #FCA5A5 !important;
    color: #991B1B !important;
}
.stApp[data-theme="light"]:has(.av-emotion-page-anchor) .live-camera-error-banner .error-banner-title {
    color: #991B1B !important;
}
.stApp[data-theme="light"]:has(.av-emotion-page-anchor) .live-camera-error-banner .error-banner-body {
    color: #7F1D1D !important;
}
.stApp[data-theme="light"]:has(.av-emotion-page-anchor) .live-camera-error-banner .error-banner-retry-btn {
    background: #7735E8 !important;
}

/* Right Column: Result Header, Waiting Panel, Results Card, Probability Bars & Face Chips */
.stApp:has(.av-emotion-page-anchor) .results-panel-header {
    min-height: 46px !important;
    margin-bottom: 0 !important;
}
.stApp:has(.av-emotion-page-anchor) .results-panel-title {
    font-size: 20px !important;
    font-weight: 700 !important;
    color: var(--primary-text) !important;
}
.stApp:has(.av-emotion-page-anchor) .results-count-badge,
.stApp:has(.av-emotion-page-anchor) .results-count-badge.badge-waiting {
    background: var(--sp-pill-bg) !important;
    border: 1px solid var(--sp-pill-border) !important;
    color: var(--sp-pill-text) !important;
    border-radius: 999px !important;
    font-size: 12.5px !important;
    font-weight: 600 !important;
    padding: 4px 12px !important;
}
.stApp:not([data-theme="light"]):has(.av-emotion-page-anchor) .results-count-badge.badge-analysing {
    background: #35234D !important;
    border-color: #9560E8 !important;
    color: #E9DDFB !important;
}
.stApp[data-theme="light"]:has(.av-emotion-page-anchor) .results-count-badge.badge-analysing {
    background: #EDE3FC !important;
    border-color: #C4B5FD !important;
    color: #6D28D9 !important;
}
.stApp:not([data-theme="light"]):has(.av-emotion-page-anchor) .results-count-badge.badge-live {
    background: rgba(16, 185, 129, 0.14) !important;
    border-color: rgba(16, 185, 129, 0.40) !important;
    color: #34D399 !important;
}
.stApp[data-theme="light"]:has(.av-emotion-page-anchor) .results-count-badge.badge-live {
    background: #ECFDF5 !important;
    border-color: #6EE7B7 !important;
    color: #047857 !important;
}
.stApp:not([data-theme="light"]):has(.av-emotion-page-anchor) .results-count-badge.badge-error {
    background: rgba(239, 68, 68, 0.15) !important;
    border-color: rgba(239, 68, 68, 0.45) !important;
    color: #FCA5A5 !important;
}
.stApp[data-theme="light"]:has(.av-emotion-page-anchor) .results-count-badge.badge-error {
    background: #FEF2F2 !important;
    border-color: #FCA5A5 !important;
    color: #B91C1C !important;
}
.stApp:has(.av-emotion-page-anchor) .live-empty-results-card {
    background: var(--sp-empty-bg) !important;
    background-color: var(--sp-empty-bg) !important;
    border: 1.25px dashed var(--sp-dropzone-border) !important;
    border-radius: 14px !important;
    min-height: 244px !important;
    padding: 28px 22px !important;
    box-shadow: var(--sp-card-shadow) !important;
}
.stApp:has(.av-emotion-page-anchor) .live-empty-results-card.analysing-card {
    border: 1.25px solid var(--accent-color) !important;
}
.stApp:has(.av-emotion-page-anchor) .live-empty-results-card.camera-unavailable-card {
    border: 1.25px solid rgba(239, 68, 68, 0.50) !important;
}
.stApp:has(.av-emotion-page-anchor) .empty-icon-circle {
    width: 54px !important;
    height: 54px !important;
    min-width: 54px !important;
    min-height: 54px !important;
    background: var(--sp-icon-bg) !important;
    border: 1px solid var(--sp-icon-border) !important;
    margin-bottom: 14px !important;
}
.stApp:has(.av-emotion-page-anchor) .empty-icon-circle.error-circle {
    background: rgba(239, 68, 68, 0.14) !important;
    border-color: rgba(239, 68, 68, 0.35) !important;
}
.stApp:not([data-theme="light"]):has(.av-emotion-page-anchor) .empty-icon-circle:not(.error-circle) svg {
    width: 26px !important;
    height: 26px !important;
    stroke: var(--accent-purple) !important;
}
.stApp[data-theme="light"]:has(.av-emotion-page-anchor) .empty-icon-circle:not(.error-circle) svg {
    width: 26px !important;
    height: 26px !important;
    stroke: var(--accent-color) !important;
}
.stApp:has(.av-emotion-page-anchor) .empty-results-title {
    font-size: 16.5px !important;
    font-weight: 700 !important;
    color: var(--primary-text) !important;
}
.stApp:has(.av-emotion-page-anchor) .empty-results-desc {
    font-size: 13.5px !important;
    color: var(--secondary-text) !important;
    max-width: 340px !important;
}

/* Recognized Result Card & Probability Bars */
.stApp:has(.av-emotion-page-anchor) .emotion-result-card {
    background: var(--card-bg) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: 14px !important;
    box-shadow: var(--sp-card-shadow) !important;
}
.stApp:has(.av-emotion-page-anchor) .emotion-result-subtitle {
    color: var(--secondary-text) !important;
}
.stApp:not([data-theme="light"]):has(.av-emotion-page-anchor) .emotion-result-top-class,
.stApp:not([data-theme="light"]):has(.av-emotion-page-anchor) .emotion-bar-row.is-top .emotion-bar-label {
    color: var(--accent-purple) !important;
}
.stApp[data-theme="light"]:has(.av-emotion-page-anchor) .emotion-result-top-class,
.stApp[data-theme="light"]:has(.av-emotion-page-anchor) .emotion-bar-row.is-top .emotion-bar-label {
    color: var(--accent-color) !important;
}
.stApp:has(.av-emotion-page-anchor) .emotion-conf-subtext,
.stApp:has(.av-emotion-page-anchor) .face-card-disclaimer {
    color: var(--muted-text) !important;
    border-top-color: var(--border-subtle) !important;
}
.stApp:has(.av-emotion-page-anchor) .emotion-bar-label {
    color: var(--primary-text) !important;
}
.stApp:has(.av-emotion-page-anchor) .emotion-bar-pct {
    color: var(--secondary-text) !important;
}
.stApp:has(.av-emotion-page-anchor) .emotion-bar-row.is-top .emotion-bar-pct {
    color: var(--primary-text) !important;
    font-weight: 700 !important;
}
.stApp:not([data-theme="light"]):has(.av-emotion-page-anchor) .emotion-bar-track {
    background: #271F3E !important;
}
.stApp[data-theme="light"]:has(.av-emotion-page-anchor) .emotion-bar-track {
    background: #EEE6FC !important;
}
.stApp:not([data-theme="light"]):has(.av-emotion-page-anchor) .emotion-bar-fill {
    background: #4E3D75 !important;
}
.stApp[data-theme="light"]:has(.av-emotion-page-anchor) .emotion-bar-fill {
    background: #CDBDF3 !important;
}
.stApp:has(.av-emotion-page-anchor) .emotion-bar-row.is-top .emotion-bar-fill {
    background: linear-gradient(90deg, #7735E8 0%, #9862F2 100%) !important;
}
.stApp:has(.av-emotion-page-anchor) .av-skel-card {
    background: var(--card-bg) !important;
    border-color: var(--border-color) !important;
}
.stApp:not([data-theme="light"]):has(.av-emotion-page-anchor) .av-skel {
    background: linear-gradient(90deg, #211B30 25%, #2E2447 50%, #211B30 75%) !important;
    background-size: 200% 100% !important;
}
.stApp[data-theme="light"]:has(.av-emotion-page-anchor) .av-skel {
    background: linear-gradient(90deg, #EDE5FC 25%, #F6F1FE 50%, #EDE5FC 75%) !important;
    background-size: 200% 100% !important;
}
.stApp:has(.av-emotion-page-anchor) .av-skel-caption {
    color: var(--secondary-text) !important;
}

/* Multi-Face Selector Chips & Retry Button */
.stApp:has(.av-emotion-page-anchor) div[class*="st-key-emo_chip_"] button,
.stApp:has(.av-emotion-page-anchor) div[class*="st-key-emo_retry_"] button {
    border-radius: 9px !important;
    min-height: 36px !important;
    font-weight: 600 !important;
}
.stApp:has(.av-emotion-page-anchor) div[class*="st-key-emo_retry_"] button[kind="primary"] {
    background: linear-gradient(135deg, #8754E5 0%, #7137C7 100%) !important;
    border: 1px solid rgba(177, 138, 244, 0.44) !important;
    color: #FFFFFF !important;
}
.stApp:has(.av-emotion-page-anchor) div[class*="st-key-emo_retry_"] button[kind="primary"]:hover:not(:disabled) {
    background: linear-gradient(135deg, #9464EC 0%, #7D44D4 100%) !important;
    border-color: #C4B5FD !important;
}
.stApp:has(.av-emotion-page-anchor) div[class*="st-key-emo_chip_"] button[kind="secondary"] {
    background: var(--back-btn-bg) !important;
    border: 1px solid var(--border-color) !important;
    color: var(--primary-text) !important;
}
.stApp:has(.av-emotion-page-anchor) div[class*="st-key-emo_chip_"] button[kind="secondary"]:hover:not(:disabled) {
    background: var(--back-btn-hover-bg) !important;
    border-color: var(--accent-color) !important;
    color: var(--back-btn-hover-text) !important;
}
.stApp:has(.av-emotion-page-anchor) .st-key-emo_face_chips_wrap [data-testid="stHorizontalBlock"] {
    display: flex !important;
    flex-direction: row !important;
    flex-wrap: wrap !important;
    align-items: flex-start !important;
    gap: 8px !important;
}
.stApp:has(.av-emotion-page-anchor) .st-key-emo_face_chips_wrap [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
    flex: 0 1 calc(16.66% - 8px) !important;
    width: auto !important;
    min-width: 76px !important;
    max-width: 112px !important;
}

/* Responsive Tablet & Mobile Adaptation */
@media (max-width: 960px) {
    .stApp:has(.st-key-page_root_emotion .av-page-ready[data-route="emotion"]) .stMainBlockContainer.block-container,
    .stApp:has(.st-key-page_root_emotion .av-page-ready[data-route="emotion"]) [data-testid="stMainBlockContainer"],
    .stApp:has(.st-key-page_root_emotion .av-page-ready[data-route="emotion"]) [data-testid="stAppViewContainer"] .block-container,
    .stApp:has(.av-route-intent[data-target-route="emotion"]):has(.st-key-page_root_emotion .av-page-ready[data-route="emotion"]) .stMainBlockContainer.block-container,
    .stApp:has(.av-route-intent[data-target-route="emotion"]):has(.st-key-page_root_emotion .av-page-ready[data-route="emotion"]) [data-testid="stMainBlockContainer"],
    .stApp:has(.av-route-intent[data-target-route="emotion"]):has(.st-key-page_root_emotion .av-page-ready[data-route="emotion"]) [data-testid="stAppViewContainer"] .block-container {
        padding: 44px 16px 24px !important;
    }
    .stApp:has(.av-emotion-page-anchor) .camera-header-title {
        font-size: 25px !important;
    }
    .stApp:has(.av-emotion-page-anchor) [data-testid="stHorizontalBlock"]:has(.st-key-emotion_mode_segmented) {
        gap: 18px !important;
    }
    .stApp:has(.av-emotion-page-anchor) .av-state-strip {
        flex-wrap: wrap !important;
    }
    .stApp:has(.av-emotion-page-anchor) .results-panel-header {
        min-height: 0 !important;
    }
    .stApp:has(.av-emotion-page-anchor) .st-key-emo_face_chips_wrap [data-testid="stHorizontalBlock"] {
        flex-direction: row !important;
        flex-wrap: wrap !important;
    }
    .stApp:has(.av-emotion-page-anchor) .st-key-emo_face_chips_wrap [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
        flex: 1 1 calc(33.33% - 8px) !important;
        width: calc(33.33% - 8px) !important;
        min-width: 82px !important;
        max-width: none !important;
    }
}
@media (max-width: 520px) {
    .stApp:has(.av-emotion-page-anchor) div.st-key-emotion_mode_segmented div[role="radiogroup"] label {
        padding: 8px 6px !important;
    }
    .stApp:has(.av-emotion-page-anchor) div.st-key-emotion_mode_segmented label [data-testid="stMarkdownContainer"] p {
        font-size: 13px !important;
        white-space: normal !important;
    }
}
</style>
"""


LIVE_CAMERA_PAGE_CSS = """
<style>
/* ============================================================ */
/* LIVE CAMERA PAGE — SCOPED LIGHT & DARK DESIGN SYSTEM         */
/* ============================================================ */

/* Layout container, header hierarchy & top status pill */
.stApp:has(.st-key-page_root_live_camera .av-page-ready[data-route="live_camera"]) .stMainBlockContainer.block-container,
.stApp:has(.st-key-page_root_live_camera .av-page-ready[data-route="live_camera"]) [data-testid="stMainBlockContainer"],
.stApp:has(.st-key-page_root_live_camera .av-page-ready[data-route="live_camera"]) [data-testid="stAppViewContainer"] .block-container,
.stApp:has(.av-route-intent[data-target-route="live_camera"]):has(.st-key-page_root_live_camera .av-page-ready[data-route="live_camera"]) .stMainBlockContainer.block-container,
.stApp:has(.av-route-intent[data-target-route="live_camera"]):has(.st-key-page_root_live_camera .av-page-ready[data-route="live_camera"]) [data-testid="stMainBlockContainer"],
.stApp:has(.av-route-intent[data-target-route="live_camera"]):has(.st-key-page_root_live_camera .av-page-ready[data-route="live_camera"]) [data-testid="stAppViewContainer"] .block-container {
    max-width: 1280px !important;
    padding: 16px clamp(26px, 2.8vw, 40px) 28px !important;
    position: relative !important;
    z-index: 1 !important;
}
.stApp:has(.av-live-camera-page-anchor) .live-camera-header-wrap {
    margin-bottom: 12px !important;
}
.stApp:has(.av-live-camera-page-anchor) .live-camera-top-row {
    margin-bottom: 10px !important;
}
.stApp:has(.av-live-camera-page-anchor) .header-breadcrumb {
    font-size: 13.5px !important;
}
.stApp:has(.av-live-camera-page-anchor) :is(.breadcrumb-app, .breadcrumb-parent) {
    color: var(--muted-text) !important;
    font-weight: 500 !important;
}
.stApp:has(.av-live-camera-page-anchor) .breadcrumb-sep {
    color: var(--muted-text) !important;
    opacity: 0.72 !important;
}
.stApp:has(.av-live-camera-page-anchor) .breadcrumb-current {
    color: var(--primary-text) !important;
    font-weight: 600 !important;
}
.stApp:has(.av-live-camera-page-anchor) .live-camera-status-pill {
    border-radius: 999px !important;
    font-size: 12.5px !important;
    font-weight: 600 !important;
    padding: 5px 13px !important;
}
.stApp:not([data-theme="light"]):has(.av-live-camera-page-anchor) .live-camera-status-pill.status-idle {
    background: #231B36 !important;
    border: 1px solid #49366E !important;
    color: #D4C7EC !important;
}
.stApp:not([data-theme="light"]):has(.av-live-camera-page-anchor) .live-camera-status-pill.status-idle .status-dot {
    background-color: #9E8FC4 !important;
}
.stApp[data-theme="light"]:has(.av-live-camera-page-anchor) .live-camera-status-pill.status-idle {
    background: #EFE7FC !important;
    border: 1px solid #DFD2F7 !important;
    color: #5B4B8A !important;
}
.stApp[data-theme="light"]:has(.av-live-camera-page-anchor) .live-camera-status-pill.status-idle .status-dot {
    background-color: #7B68A8 !important;
}
.stApp:not([data-theme="light"]):has(.av-live-camera-page-anchor) .live-camera-status-pill.status-ready {
    background: rgba(16, 185, 129, 0.14) !important;
    border: 1px solid rgba(16, 185, 129, 0.40) !important;
    color: #34D399 !important;
}
.stApp[data-theme="light"]:has(.av-live-camera-page-anchor) .live-camera-status-pill.status-ready {
    background: #ECFDF5 !important;
    border: 1px solid #6EE7B7 !important;
    color: #047857 !important;
}
.stApp:not([data-theme="light"]):has(.av-live-camera-page-anchor) .live-camera-status-pill.status-init {
    background: rgba(245, 158, 11, 0.14) !important;
    border: 1px solid rgba(245, 158, 11, 0.40) !important;
    color: #FBBF24 !important;
}
.stApp[data-theme="light"]:has(.av-live-camera-page-anchor) .live-camera-status-pill.status-init {
    background: #FFFBEB !important;
    border: 1px solid #FCD34D !important;
    color: #B45309 !important;
}
.stApp:not([data-theme="light"]):has(.av-live-camera-page-anchor) .live-camera-status-pill.status-processing {
    background: #35234D !important;
    border: 1px solid #9560E8 !important;
    color: #E9DDFB !important;
}
.stApp[data-theme="light"]:has(.av-live-camera-page-anchor) .live-camera-status-pill.status-processing {
    background: #EDE3FC !important;
    border: 1px solid #C4B5FD !important;
    color: #6D28D9 !important;
}
.stApp:not([data-theme="light"]):has(.av-live-camera-page-anchor) .live-camera-status-pill.status-error {
    background: rgba(239, 68, 68, 0.15) !important;
    border: 1px solid rgba(239, 68, 68, 0.45) !important;
    color: #FCA5A5 !important;
}
.stApp[data-theme="light"]:has(.av-live-camera-page-anchor) .live-camera-status-pill.status-error {
    background: #FEF2F2 !important;
    border: 1px solid #FCA5A5 !important;
    color: #B91C1C !important;
}
.stApp:has(.av-live-camera-page-anchor) .camera-title-row {
    gap: 13px !important;
    margin-bottom: 8px !important;
}
.stApp:has(.av-live-camera-page-anchor) .camera-title-icon-badge {
    width: 44px !important;
    height: 44px !important;
    min-width: 44px !important;
    min-height: 44px !important;
    border-radius: 12px !important;
    background: var(--sp-icon-bg) !important;
    border: 1px solid var(--sp-icon-border) !important;
}
.stApp:not([data-theme="light"]):has(.av-live-camera-page-anchor) .camera-title-icon-badge svg {
    stroke: var(--accent-purple) !important;
    color: var(--accent-purple) !important;
}
.stApp[data-theme="light"]:has(.av-live-camera-page-anchor) .camera-title-icon-badge svg {
    stroke: var(--accent-color) !important;
    color: var(--accent-color) !important;
}
.stApp:has(.av-live-camera-page-anchor) .camera-header-title {
    font-size: 31px !important;
    font-weight: 750 !important;
    color: var(--primary-text) !important;
    line-height: 1.2 !important;
}
.stApp:has(.av-live-camera-page-anchor) .camera-header-desc {
    font-size: 14.5px !important;
    color: var(--secondary-text) !important;
    margin: 0 0 10px 0 !important;
}

/* Privacy & Camera Information Banner */
.stApp:not([data-theme="light"]):has(.av-live-camera-page-anchor) .camera-security-banner {
    background: rgba(37, 27, 57, 0.88) !important;
    border: 1px solid #443258 !important;
    border-radius: 11px !important;
    padding: 9px 15px !important;
    color: #E2D8F5 !important;
}
.stApp:not([data-theme="light"]):has(.av-live-camera-page-anchor) .camera-security-banner svg,
.stApp:not([data-theme="light"]):has(.av-live-camera-page-anchor) .camera-security-banner .banner-info-icon {
    color: var(--accent-purple) !important;
    stroke: var(--accent-purple) !important;
}
.stApp[data-theme="light"]:has(.av-live-camera-page-anchor) .camera-security-banner {
    background: #F0E8FC !important;
    border: 1px solid #DFD2F7 !important;
    border-radius: 11px !important;
    padding: 9px 15px !important;
    color: #3D2473 !important;
}
.stApp[data-theme="light"]:has(.av-live-camera-page-anchor) .camera-security-banner svg,
.stApp[data-theme="light"]:has(.av-live-camera-page-anchor) .camera-security-banner .banner-info-icon {
    color: var(--accent-color) !important;
    stroke: var(--accent-color) !important;
}

/* Two-Column Alignment */
.stApp:has(.av-live-camera-page-anchor) [data-testid="stHorizontalBlock"]:has(.st-key-camera_mode_segmented) {
    align-items: flex-start !important;
    gap: clamp(28px, 3vw, 48px) !important;
}
.stApp:has(.av-live-camera-page-anchor) [data-testid="stHorizontalBlock"]:has(.st-key-camera_mode_segmented) > [data-testid="stColumn"] > [data-testid="stVerticalBlock"] {
    gap: 14px !important;
}

/* Live Stream & Snapshot Tabs */
.stApp:not([data-theme="light"]):has(.av-live-camera-page-anchor) div.st-key-camera_mode_segmented div[role="radiogroup"] {
    background: #1B1628 !important;
    border: 1px solid #443258 !important;
    border-radius: 12px !important;
    padding: 4px !important;
    gap: 4px !important;
    min-height: 46px !important;
}
.stApp[data-theme="light"]:has(.av-live-camera-page-anchor) div.st-key-camera_mode_segmented div[role="radiogroup"] {
    background: #FFFFFF !important;
    border: 1px solid #DFD2F7 !important;
    border-radius: 12px !important;
    padding: 4px !important;
    gap: 4px !important;
    min-height: 46px !important;
    box-shadow: 0 2px 8px rgba(83, 42, 145, 0.05) !important;
}
.stApp:has(.av-live-camera-page-anchor) div.st-key-camera_mode_segmented div[role="radiogroup"] label {
    padding: 8px 12px !important;
    border-radius: 9px !important;
    min-height: 36px !important;
}
.stApp:not([data-theme="light"]):has(.av-live-camera-page-anchor) div.st-key-camera_mode_segmented div[role="radiogroup"] label:not([data-selected="true"]):not(:has(input:checked)):hover {
    background: rgba(168, 121, 245, 0.10) !important;
}
.stApp[data-theme="light"]:has(.av-live-camera-page-anchor) div.st-key-camera_mode_segmented div[role="radiogroup"] label:not([data-selected="true"]):not(:has(input:checked)):hover {
    background: #F5F0FF !important;
}
.stApp:not([data-theme="light"]):has(.av-live-camera-page-anchor) div.st-key-camera_mode_segmented label:not([data-selected="true"]):not(:has(input:checked)) [data-testid="stMarkdownContainer"] p {
    color: #CDC2DF !important;
    font-weight: 550 !important;
}
.stApp[data-theme="light"]:has(.av-live-camera-page-anchor) div.st-key-camera_mode_segmented label:not([data-selected="true"]):not(:has(input:checked)) [data-testid="stMarkdownContainer"] p {
    color: #51476B !important;
    font-weight: 550 !important;
}
.stApp:not([data-theme="light"]):has(.av-live-camera-page-anchor) div.st-key-camera_mode_segmented div[role="radiogroup"] div[data-selected="true"] label,
.stApp:not([data-theme="light"]):has(.av-live-camera-page-anchor) div.st-key-camera_mode_segmented label[data-selected="true"],
.stApp:not([data-theme="light"]):has(.av-live-camera-page-anchor) div.st-key-camera_mode_segmented label:has(input:checked) {
    background: linear-gradient(180deg, #432B66 0%, #35234D 100%) !important;
    border: 1px solid #8E5CE6 !important;
    box-shadow: 0 1px 4px rgba(0, 0, 0, 0.22) !important;
}
.stApp:not([data-theme="light"]):has(.av-live-camera-page-anchor) div.st-key-camera_mode_segmented div[role="radiogroup"] div[data-selected="true"] label [data-testid="stMarkdownContainer"] p,
.stApp:not([data-theme="light"]):has(.av-live-camera-page-anchor) div.st-key-camera_mode_segmented label[data-selected="true"] [data-testid="stMarkdownContainer"] p,
.stApp:not([data-theme="light"]):has(.av-live-camera-page-anchor) div.st-key-camera_mode_segmented label:has(input:checked) [data-testid="stMarkdownContainer"] p {
    color: #F5F0FF !important;
    font-weight: 650 !important;
}
.stApp[data-theme="light"]:has(.av-live-camera-page-anchor) div.st-key-camera_mode_segmented div[role="radiogroup"] div[data-selected="true"] label,
.stApp[data-theme="light"]:has(.av-live-camera-page-anchor) div.st-key-camera_mode_segmented label[data-selected="true"],
.stApp[data-theme="light"]:has(.av-live-camera-page-anchor) div.st-key-camera_mode_segmented label:has(input:checked) {
    background: #EDE3FC !important;
    border: 1px solid #8A52EA !important;
    box-shadow: none !important;
}
.stApp[data-theme="light"]:has(.av-live-camera-page-anchor) div.st-key-camera_mode_segmented div[role="radiogroup"] div[data-selected="true"] label [data-testid="stMarkdownContainer"] p,
.stApp[data-theme="light"]:has(.av-live-camera-page-anchor) div.st-key-camera_mode_segmented label[data-selected="true"] [data-testid="stMarkdownContainer"] p,
.stApp[data-theme="light"]:has(.av-live-camera-page-anchor) div.st-key-camera_mode_segmented label:has(input:checked) [data-testid="stMarkdownContainer"] p {
    color: #4C1D95 !important;
    font-weight: 650 !important;
}
.stApp:has(.av-live-camera-page-anchor) div.st-key-camera_mode_segmented label:has(input:focus-visible) {
    outline: 2px solid var(--accent-color) !important;
    outline-offset: 2px !important;
}

/* Primary Left Cards: Live Stream & Snapshot Preview */
.stApp:has(.av-live-camera-page-anchor) :is(.st-key-live-camera-stream-card, .st-key-live_camera_display_card) {
    background: var(--card-bg) !important;
    background-color: var(--card-bg) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: 16px !important;
    padding: 14px !important;
    box-shadow: var(--sp-card-shadow) !important;
}

/* Live Stream Stage, Idle Overlay & Start/Stop Control */
.stApp:has(.av-live-camera-page-anchor) .av-live-stage {
    max-width: none !important;
    border-radius: 12px !important;
}
.stApp:not([data-theme="light"]):has(.av-live-camera-page-anchor) .av-live-stage {
    background: #140F22 !important;
    border: 1px solid #3D2F58 !important;
}
.stApp[data-theme="light"]:has(.av-live-camera-page-anchor) .av-live-stage {
    background: #F5F0FC !important;
    border: 1px solid #DFD2F7 !important;
}
.stApp[data-theme="light"]:has(.av-live-camera-page-anchor) .av-live-stage.is-streaming {
    background: #0C0A15 !important;
}
.stApp:has(.av-live-camera-page-anchor) .av-live-native-video {
    filter: none !important;
    opacity: 1 !important;
}
.stApp:not([data-theme="light"]):has(.av-live-camera-page-anchor) .av-live-stage-status {
    background: radial-gradient(circle at 50% 44%, rgba(118, 56, 226, 0.18) 0%, rgba(20, 15, 34, 0.96) 74%) !important;
    color: #F5F0FF !important;
}
.stApp[data-theme="light"]:has(.av-live-camera-page-anchor) .av-live-stage-status {
    background: radial-gradient(circle at 50% 44%, #F4EEFF 0%, #ECE3FB 78%) !important;
    color: #191331 !important;
}
.stApp:not([data-theme="light"]):has(.av-live-camera-page-anchor) .av-live-stage-icon {
    background: #302344 !important;
    border: 1px solid #4C3770 !important;
    color: #9560E8 !important;
}
.stApp[data-theme="light"]:has(.av-live-camera-page-anchor) .av-live-stage-icon {
    background: #E8DCFC !important;
    border: 1px solid #CDB5F7 !important;
    color: #7735E8 !important;
}
.stApp:has(.av-live-camera-page-anchor) .av-live-controls-bar {
    max-width: none !important;
    margin: 12px 0 2px 0 !important;
}
.stApp:has(.av-live-camera-page-anchor) .av-live-toggle-btn {
    border-radius: 9px !important;
    min-height: 38px !important;
    padding: 8px 22px !important;
    font-size: 13.5px !important;
    font-weight: 600 !important;
    transition: background 150ms ease, border-color 150ms ease, box-shadow 150ms ease, scale 150ms ease !important;
}
.stApp:not([data-theme="light"]):has(.av-live-camera-page-anchor) .av-live-toggle-btn.is-start {
    background: linear-gradient(135deg, #8754E5 0%, #6D34D4 100%) !important;
    border: 1px solid rgba(177, 138, 244, 0.36) !important;
    color: #FFFFFF !important;
    box-shadow: 0 3px 10px rgba(117, 69, 196, 0.28) !important;
}
.stApp[data-theme="light"]:has(.av-live-camera-page-anchor) .av-live-toggle-btn.is-start {
    background: linear-gradient(135deg, #8754E5 0%, #7137C7 100%) !important;
    border: 1px solid rgba(177, 138, 244, 0.42) !important;
    color: #FFFFFF !important;
    box-shadow: 0 3px 10px rgba(119, 53, 232, 0.24) !important;
}
.stApp:has(.av-live-camera-page-anchor) .av-live-toggle-btn.is-start:hover:not(:disabled) {
    background: linear-gradient(135deg, #9464EC 0%, #7D44D4 100%) !important;
    border-color: #C4B5FD !important;
    box-shadow: 0 5px 14px rgba(119, 53, 232, 0.36) !important;
}
.stApp:has(.av-live-camera-page-anchor) .av-live-toggle-btn:active:not(:disabled) {
    scale: 0.97 !important;
}
.stApp:has(.av-live-camera-page-anchor) .av-live-toggle-btn:focus-visible {
    outline: 2px solid var(--accent-color) !important;
    outline-offset: 2px !important;
}
.stApp:not([data-theme="light"]):has(.av-live-camera-page-anchor) .av-live-toggle-btn.is-stop {
    background: rgba(239, 68, 68, 0.16) !important;
    border-color: rgba(239, 68, 68, 0.50) !important;
    color: #FCA5A5 !important;
}
.stApp[data-theme="light"]:has(.av-live-camera-page-anchor) .av-live-toggle-btn.is-stop {
    background: #FEF2F2 !important;
    border-color: #FCA5A5 !important;
    color: #B91C1C !important;
}

/* Camera Device Selector Panel */
.stApp:not([data-theme="light"]):has(.av-live-camera-page-anchor) .device-select-container {
    background: #211B30 !important;
    border: 1px solid #3D2F58 !important;
    border-radius: 12px !important;
    padding: 12px 14px !important;
    margin-top: 12px !important;
}
.stApp[data-theme="light"]:has(.av-live-camera-page-anchor) .device-select-container {
    background: #FCFAFF !important;
    border: 1px solid #DFD2F7 !important;
    border-radius: 12px !important;
    padding: 12px 14px !important;
    margin-top: 12px !important;
}
.stApp:not([data-theme="light"]):has(.av-live-camera-page-anchor) .device-select-label {
    color: #B18AF4 !important;
    font-size: 11.5px !important;
    font-weight: 700 !important;
    letter-spacing: 0.05em !important;
}
.stApp[data-theme="light"]:has(.av-live-camera-page-anchor) .device-select-label {
    color: #7735E8 !important;
    font-size: 11.5px !important;
    font-weight: 700 !important;
    letter-spacing: 0.05em !important;
}
.stApp:has(.av-live-camera-page-anchor) .device-select-refresh-btn {
    border-radius: 7px !important;
    padding: 4px 12px !important;
    min-height: 28px !important;
    font-size: 12px !important;
    font-weight: 600 !important;
    transition: background 150ms ease, border-color 150ms ease !important;
}
.stApp:not([data-theme="light"]):has(.av-live-camera-page-anchor) .device-select-refresh-btn {
    background: #2B2040 !important;
    border: 1px solid #523E78 !important;
    color: #E5DCFA !important;
}
.stApp:not([data-theme="light"]):has(.av-live-camera-page-anchor) .device-select-refresh-btn:hover {
    background: #392A56 !important;
    border-color: #8E5CE6 !important;
}
.stApp[data-theme="light"]:has(.av-live-camera-page-anchor) .device-select-refresh-btn {
    background: #FFFFFF !important;
    border: 1px solid #C8B2F5 !important;
    color: #6D28D9 !important;
}
.stApp[data-theme="light"]:has(.av-live-camera-page-anchor) .device-select-refresh-btn:hover {
    background: #F3ECFE !important;
    border-color: #7735E8 !important;
}
.stApp:has(.av-live-camera-page-anchor) .device-select-refresh-btn:focus-visible {
    outline: 2px solid var(--accent-color) !important;
    outline-offset: 2px !important;
}
.stApp:has(.av-live-camera-page-anchor) .device-select-dropdown {
    -webkit-appearance: none !important;
    -moz-appearance: none !important;
    appearance: none !important;
    display: block !important;
    width: 100% !important;
    height: 40px !important;
    min-height: 40px !important;
    line-height: 38px !important;
    border-radius: 9px !important;
    padding: 0 36px 0 12px !important;
    font-size: 13.5px !important;
    font-weight: 500 !important;
    white-space: nowrap !important;
    overflow: hidden !important;
    text-overflow: ellipsis !important;
    background-repeat: no-repeat !important;
    background-position: right 12px center !important;
    background-size: 15px 15px !important;
    cursor: pointer !important;
}
.stApp:has(.av-live-camera-page-anchor) .device-select-dropdown::picker-icon {
    display: none !important;
    content: none !important;
}
.stApp:has(.av-live-camera-page-anchor) .device-select-dropdown::-ms-expand {
    display: none !important;
}
@supports (appearance: base-select) {
    .stApp:has(.av-live-camera-page-anchor) .device-select-dropdown,
    .stApp:has(.av-live-camera-page-anchor) .device-select-dropdown::picker(select) {
        appearance: base-select !important;
    }
    .stApp:has(.av-live-camera-page-anchor) .device-select-dropdown {
        display: flex !important;
        align-items: center !important;
        justify-content: space-between !important;
        gap: 10px !important;
        padding: 0 12px !important;
        background-image: none !important;
    }
    .stApp:has(.av-live-camera-page-anchor) .device-select-dropdown::picker-icon {
        display: block !important;
        content: "" !important;
        width: 15px !important;
        height: 15px !important;
        flex: 0 0 15px !important;
        margin-inline-start: auto !important;
        background-repeat: no-repeat !important;
        background-position: center !important;
        background-size: 15px 15px !important;
    }
    .stApp:not([data-theme="light"]):has(.av-live-camera-page-anchor) .device-select-dropdown::picker-icon {
        background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23CDC2DF' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpolyline points='6 9 12 15 18 9'/%3E%3C/svg%3E") !important;
    }
    .stApp[data-theme="light"]:has(.av-live-camera-page-anchor) .device-select-dropdown::picker-icon {
        background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%2351476B' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpolyline points='6 9 12 15 18 9'/%3E%3C/svg%3E") !important;
    }
    .stApp:not([data-theme="light"]):has(.av-live-camera-page-anchor) .device-select-dropdown::picker(select) {
        background: #1B1628 !important;
        border: 1px solid #4B396E !important;
        border-radius: 10px !important;
        padding: 4px !important;
        color: #F5F0FF !important;
    }
    .stApp[data-theme="light"]:has(.av-live-camera-page-anchor) .device-select-dropdown::picker(select) {
        background: #FFFFFF !important;
        border: 1px solid #DFD2F7 !important;
        border-radius: 10px !important;
        padding: 4px !important;
        color: #191331 !important;
        box-shadow: 0 8px 20px rgba(83, 42, 145, 0.12) !important;
    }
    .stApp:has(.av-live-camera-page-anchor) .device-select-dropdown option {
        padding: 8px 10px !important;
        border-radius: 7px !important;
    }
}
.stApp:not([data-theme="light"]):has(.av-live-camera-page-anchor) .device-select-dropdown {
    color-scheme: dark !important;
    background-color: #1B1628 !important;
    border: 1px solid #4B396E !important;
    color: #F5F0FF !important;
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23CDC2DF' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpolyline points='6 9 12 15 18 9'/%3E%3C/svg%3E") !important;
}
.stApp[data-theme="light"]:has(.av-live-camera-page-anchor) .device-select-dropdown {
    color-scheme: light !important;
    background-color: #FFFFFF !important;
    border: 1px solid #DFD2F7 !important;
    color: #191331 !important;
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%2351476B' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpolyline points='6 9 12 15 18 9'/%3E%3C/svg%3E") !important;
}
.stApp:has(.av-live-camera-page-anchor) .device-select-dropdown:hover {
    border-color: var(--accent-color) !important;
}
.stApp:has(.av-live-camera-page-anchor) .device-select-dropdown:focus-visible {
    outline: 2px solid var(--accent-color) !important;
    outline-offset: 2px !important;
}
.stApp:has(.av-live-camera-page-anchor) .device-select-help {
    color: var(--secondary-text) !important;
    font-size: 12px !important;
    margin-top: 7px !important;
}

/* Camera Performance Metrics Strip (4-cell desktop / 2x2 mobile, tabular numbers) */
.stApp:not([data-theme="light"]):has(.av-live-camera-page-anchor) .live-stats-strip {
    background: #211B30 !important;
    border: 1px solid #3D2F58 !important;
    border-radius: 12px !important;
    padding: 12px 6px !important;
    gap: 0 !important;
    margin-top: 12px !important;
}
.stApp[data-theme="light"]:has(.av-live-camera-page-anchor) .live-stats-strip {
    background: #F5F0FC !important;
    border: 1px solid #E2D5F8 !important;
    border-radius: 12px !important;
    padding: 12px 6px !important;
    gap: 0 !important;
    margin-top: 12px !important;
}
.stApp:has(.av-live-camera-page-anchor) .live-stats-strip .stat-cell {
    padding: 2px 8px !important;
    min-width: 0 !important;
}
.stApp:not([data-theme="light"]):has(.av-live-camera-page-anchor) .live-stats-strip .stat-cell:not(:first-child) {
    border-inline-start: 1px solid #35284E !important;
}
.stApp[data-theme="light"]:has(.av-live-camera-page-anchor) .live-stats-strip .stat-cell:not(:first-child) {
    border-inline-start: 1px solid #DFD2F7 !important;
}
.stApp:has(.av-live-camera-page-anchor) .live-stats-strip .stat-val {
    color: var(--primary-text) !important;
    font-variant-numeric: tabular-nums !important;
    font-size: 18px !important;
    font-weight: 700 !important;
}
.stApp:has(.av-live-camera-page-anchor) .live-stats-strip .stat-lbl {
    color: var(--muted-text) !important;
    font-size: 11px !important;
    font-weight: 600 !important;
    letter-spacing: 0.04em !important;
    margin-top: 3px !important;
}

/* Stream Divider & Facial Expression Settings Card */
.stApp:has(.av-live-camera-page-anchor) .live-stream-divider {
    background: var(--border-color) !important;
    opacity: 0.45 !important;
    margin: 12px 0 10px 0 !important;
}
.stApp:not([data-theme="light"]):has(.av-live-camera-page-anchor) .st-key-live_camera_expr_container_stream {
    background: #211B30 !important;
    border: 1px solid #3D2F58 !important;
    border-radius: 12px !important;
    padding: 12px 16px 13px 16px !important;
    margin-top: 0 !important;
    gap: 2px !important;
}
.stApp[data-theme="light"]:has(.av-live-camera-page-anchor) .st-key-live_camera_expr_container_stream {
    background: #FCFAFF !important;
    border: 1px solid #E2D5F8 !important;
    border-radius: 12px !important;
    padding: 12px 16px 13px 16px !important;
    margin-top: 0 !important;
    gap: 2px !important;
}
.stApp:has(.av-live-camera-page-anchor) .st-key-live_camera_expr_container {
    background: var(--card-bg) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: 12px !important;
    padding: 12px 16px 13px 16px !important;
    margin-top: 6px !important;
    box-shadow: var(--sp-card-shadow) !important;
    gap: 2px !important;
}
.stApp:has(.av-live-camera-page-anchor) :is(.st-key-live_camera_expr_container, .st-key-live_camera_expr_container_stream) :is([data-testid="stElementContainer"], [data-testid="stMarkdown"], [data-testid="stMarkdownContainer"]) {
    margin: 0 !important;
    margin-bottom: 0 !important;
    padding: 0 !important;
    height: auto !important;
    min-height: 0 !important;
}
.stApp:has(.av-live-camera-page-anchor) :is(.st-key-live_camera_expr_container, .st-key-live_camera_expr_container_stream) [data-testid="stCheckbox"] {
    margin: 0 !important;
    padding: 0 !important;
    min-height: 0 !important;
}
.stApp:has(.av-live-camera-page-anchor) :is(.st-key-live_camera_expr_container, .st-key-live_camera_expr_container_stream) [data-testid="stCheckbox"] input[type="checkbox"] {
    accent-color: var(--accent-color) !important;
}
.stApp:has(.av-live-camera-page-anchor) :is(.st-key-live_camera_expr_container, .st-key-live_camera_expr_container_stream) [data-testid="stCheckbox"] label {
    min-block-size: 24px !important;
    min-height: 24px !important;
    padding: 0 !important;
    margin: 0 !important;
    cursor: pointer !important;
}
.stApp:has(.av-live-camera-page-anchor) :is(.st-key-live_camera_expr_container, .st-key-live_camera_expr_container_stream) [data-testid="stCheckbox"] label span[data-testid="stMarkdownContainer"] p {
    color: var(--primary-text) !important;
    font-size: 13.5px !important;
    font-weight: 600 !important;
}
.stApp:has(.av-live-camera-page-anchor) :is(.st-key-live_camera_expr_container, .st-key-live_camera_expr_container_stream) [data-testid="stCheckbox"]:not(:has(input[role="switch"])) label > span:first-child + div,
.stApp:has(.av-live-camera-page-anchor) :is(.st-key-live_camera_expr_container, .st-key-live_camera_expr_container_stream) [data-testid="stCheckbox"] [data-baseweb="checkbox"] > span:first-child {
    background: var(--dropzone-bg) !important;
    background-color: var(--dropzone-bg) !important;
    border-color: var(--sp-dropzone-border) !important;
    border-radius: 4px !important;
}
.stApp:has(.av-live-camera-page-anchor) :is(.st-key-live_camera_expr_container, .st-key-live_camera_expr_container_stream) [data-testid="stCheckbox"]:not(:has(input[role="switch"])) label:has(input:checked) > span:first-child + div,
.stApp:has(.av-live-camera-page-anchor) :is(.st-key-live_camera_expr_container, .st-key-live_camera_expr_container_stream) [data-testid="stCheckbox"] [data-baseweb="checkbox"] input:checked + div {
    background: var(--accent-color) !important;
    background-color: var(--accent-color) !important;
    border-color: var(--accent-color) !important;
    color: #FFFFFF !important;
}
.stApp:has(.av-live-camera-page-anchor) :is(.st-key-live_camera_expr_container, .st-key-live_camera_expr_container_stream) [data-testid="stCheckbox"] label:has(input:focus-visible) > span:first-child + div {
    outline: 2px solid var(--accent-color) !important;
    outline-offset: 2px !important;
}
.stApp:has(.av-live-camera-page-anchor) .expression-card-desc {
    color: var(--secondary-text) !important;
    font-size: 12.5px !important;
    margin: 0 0 0 26px !important;
    padding: 0 !important;
    line-height: 1.4 !important;
    display: block !important;
}

/* Snapshot Mode: Camera Feed (unfiltered), Take Photo CTA, Retake/Clear & State Strip */
.stApp:has(.av-live-camera-page-anchor) .st-key-live_camera_display_card div[data-testid="stCameraInput"] div[data-testid="stCameraInputWebcamStyledBox"],
.stApp:has(.av-live-camera-page-anchor) .st-key-live_camera_display_card div[data-testid="stCameraInput"] div[data-testid="stCameraInputContent"],
.stApp:has(.av-live-camera-page-anchor) .st-key-live_camera_display_card div[data-testid="stCameraInput"] div[data-testid="stCameraInputWebcamComponent"] > div:not(:has(button)),
.stApp:has(.av-live-camera-page-anchor) .st-key-live_camera_display_card div[data-testid="stCameraInput"] div:has(> video),
.stApp:has(.av-live-camera-page-anchor) .st-key-live_camera_display_card div[data-testid="stCameraInput"] div:has(> img) {
    border-radius: 11px !important;
    border: 1px solid var(--border-color) !important;
    background: #0C0A15 !important;
    color: #F5F0FF !important;
    max-width: none !important;
}
.stApp:has(.av-live-camera-page-anchor) .st-key-live_camera_display_card div[data-testid="stCameraInput"] div[data-testid="stCameraInputWebcamStyledBox"] :is(p, span, div, small, strong, em, label),
.stApp:has(.av-live-camera-page-anchor) .st-key-live_camera_display_card div[data-testid="stCameraInput"] div[data-testid="stCameraInputContent"] :is(p, span, div, small, strong, em, label),
.stApp:has(.av-live-camera-page-anchor) .st-key-live_camera_display_card div[data-testid="stCameraInput"] div[data-testid="stCameraInputWebcamComponent"] > div:not(:has(button)) :is(p, span, div, small, strong, em, label) {
    color: #F5F0FF !important;
    -webkit-text-fill-color: #F5F0FF !important;
}
.stApp:has(.av-live-camera-page-anchor) .st-key-live_camera_display_card div[data-testid="stCameraInput"] div[data-testid="stCameraInputWebcamStyledBox"] a,
.stApp:has(.av-live-camera-page-anchor) .st-key-live_camera_display_card div[data-testid="stCameraInput"] div[data-testid="stCameraInputContent"] a,
.stApp:has(.av-live-camera-page-anchor) .st-key-live_camera_display_card div[data-testid="stCameraInput"] div[data-testid="stCameraInputWebcamComponent"] > div:not(:has(button)) a {
    color: #C4B5FD !important;
    -webkit-text-fill-color: #C4B5FD !important;
}
.stApp:has(.av-live-camera-page-anchor) .st-key-live_camera_display_card div[data-testid="stCameraInput"] div[data-testid="stCameraInputWebcamStyledBox"] svg,
.stApp:has(.av-live-camera-page-anchor) .st-key-live_camera_display_card div[data-testid="stCameraInput"] div[data-testid="stCameraInputContent"] svg,
.stApp:has(.av-live-camera-page-anchor) .st-key-live_camera_display_card div[data-testid="stCameraInput"] div[data-testid="stCameraInputWebcamComponent"] > div:not(:has(button)) svg {
    color: #CDC2DF !important;
    fill: currentColor !important;
}
.stApp:has(.av-live-camera-page-anchor) .st-key-live_camera_display_card div[data-testid="stCameraInput"] {
    max-width: none !important;
}
.stApp:has(.av-live-camera-page-anchor) .st-key-live_camera_display_card div[data-testid="stCameraInput"] video {
    filter: none !important;
    opacity: 1 !important;
    border-radius: 11px !important;
}
.stApp:has(.av-live-camera-page-anchor) .st-key-live_camera_display_card div[data-testid="stCameraInput"] button[data-testid="stCameraInputButton"] {
    width: 100% !important;
    height: 44px !important;
    min-height: 44px !important;
    border-radius: 10px !important;
    margin-top: 12px !important;
    padding: 0 20px !important;
    font-size: 15px !important;
    font-weight: 600 !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    gap: 8px !important;
    color: #FFFFFF !important;
}
.stApp:not([data-theme="light"]):has(.av-live-camera-page-anchor) .st-key-live_camera_display_card div[data-testid="stCameraInput"] button[data-testid="stCameraInputButton"]:not(:disabled) {
    background: linear-gradient(135deg, #7E4CD9 0%, #6A37BE 100%) !important;
    border: 1px solid rgba(177, 138, 244, 0.36) !important;
    box-shadow: 0 3px 12px rgba(117, 69, 196, 0.28) !important;
}
.stApp[data-theme="light"]:has(.av-live-camera-page-anchor) .st-key-live_camera_display_card div[data-testid="stCameraInput"] button[data-testid="stCameraInputButton"]:not(:disabled) {
    background: linear-gradient(135deg, #8754E5 0%, #7137C7 100%) !important;
    border: 1px solid rgba(177, 138, 244, 0.42) !important;
    box-shadow: 0 3px 12px rgba(119, 53, 232, 0.24) !important;
}
.stApp:has(.av-live-camera-page-anchor) .st-key-live_camera_display_card div[data-testid="stCameraInput"] button[data-testid="stCameraInputButton"]:hover:not(:disabled) {
    background: linear-gradient(135deg, #9160EB 0%, #7C41D3 100%) !important;
    border-color: #C4B5FD !important;
    box-shadow: 0 5px 16px rgba(119, 53, 232, 0.34) !important;
}
.stApp:not([data-theme="light"]):has(.av-live-camera-page-anchor) .st-key-live_camera_display_card div[data-testid="stCameraInput"] button[data-testid="stCameraInputButton"]:disabled {
    background: #493367 !important;
    border: 1px solid rgba(177, 138, 244, 0.22) !important;
    color: rgba(245, 240, 255, 0.65) !important;
    box-shadow: none !important;
    cursor: not-allowed !important;
    opacity: 1 !important;
}
.stApp[data-theme="light"]:has(.av-live-camera-page-anchor) .st-key-live_camera_display_card div[data-testid="stCameraInput"] button[data-testid="stCameraInputButton"]:disabled {
    background: linear-gradient(135deg, #E2D6FA 0%, #D4C3F5 100%) !important;
    border: 1px solid #C6B2EE !important;
    color: #543792 !important;
    box-shadow: none !important;
    cursor: not-allowed !important;
    opacity: 1 !important;
}
.stApp:has(.av-live-camera-page-anchor) .st-key-live_camera_display_card div[data-testid="stCameraInput"] button[data-testid="stCameraInputButton"]:focus-visible {
    outline: 2px solid var(--accent-color) !important;
    outline-offset: 2px !important;
}
.stApp:has(.av-live-camera-page-anchor) .st-key-live_camera_display_card .camera-preview-frame {
    margin-top: 6px !important;
    max-width: none !important;
    background: var(--dropzone-bg) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: 12px !important;
}
.stApp:not([data-theme="light"]):has(.av-live-camera-page-anchor) div.st-key-camera_view_toggle div[role="radiogroup"] {
    background: #211B30 !important;
    border: 1px solid #443258 !important;
}
.stApp[data-theme="light"]:has(.av-live-camera-page-anchor) div.st-key-camera_view_toggle div[role="radiogroup"] {
    background: #F5F0FC !important;
    border: 1px solid #DFD2F7 !important;
}
.stApp[data-theme="light"]:has(.av-live-camera-page-anchor) div.st-key-camera_view_toggle label [data-testid="stMarkdownContainer"] p {
    color: #51476B !important;
}
.stApp:has(.av-live-camera-page-anchor) div.st-key-camera_view_toggle div[role="radiogroup"] div[data-selected="true"] label,
.stApp:has(.av-live-camera-page-anchor) div.st-key-camera_view_toggle label[data-selected="true"],
.stApp:has(.av-live-camera-page-anchor) div.st-key-camera_view_toggle label:has(input:checked) {
    background: #7735E8 !important;
}
.stApp:has(.av-live-camera-page-anchor) div.st-key-camera_view_toggle div[role="radiogroup"] div[data-selected="true"] label [data-testid="stMarkdownContainer"] p,
.stApp:has(.av-live-camera-page-anchor) div.st-key-camera_view_toggle label[data-selected="true"] [data-testid="stMarkdownContainer"] p,
.stApp:has(.av-live-camera-page-anchor) div.st-key-camera_view_toggle label:has(input:checked) [data-testid="stMarkdownContainer"] p {
    color: #FFFFFF !important;
    font-weight: 600 !important;
}
.stApp:has(.av-live-camera-page-anchor) div.st-key-btn_retake_snapshot button,
.stApp:has(.av-live-camera-page-anchor) div.st-key-snap_retry_btn button {
    height: 40px !important;
    min-height: 40px !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    background: linear-gradient(135deg, #8754E5 0%, #7137C7 100%) !important;
    border: 1px solid rgba(177, 138, 244, 0.42) !important;
    color: #FFFFFF !important;
    box-shadow: 0 3px 10px rgba(119, 53, 232, 0.24) !important;
}
.stApp:has(.av-live-camera-page-anchor) div.st-key-btn_retake_snapshot button:hover,
.stApp:has(.av-live-camera-page-anchor) div.st-key-snap_retry_btn button:hover {
    background: linear-gradient(135deg, #9464EC 0%, #7D44D4 100%) !important;
    border-color: #C4B5FD !important;
}
.stApp:has(.av-live-camera-page-anchor) div.st-key-btn_clear_photo button {
    height: 40px !important;
    min-height: 40px !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    background: var(--back-btn-bg) !important;
    border: 1px solid var(--border-color) !important;
    color: var(--primary-text) !important;
}
.stApp:has(.av-live-camera-page-anchor) div.st-key-btn_clear_photo button:hover {
    background: var(--back-btn-hover-bg) !important;
    border-color: var(--accent-color) !important;
    color: var(--back-btn-hover-text) !important;
}
.stApp:has(.av-live-camera-page-anchor) .av-state-strip {
    background: var(--sp-status-bg) !important;
    background-color: var(--sp-status-bg) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: 12px !important;
    padding: 10px 14px !important;
    min-height: 46px !important;
    box-shadow: var(--sp-card-shadow) !important;
}
.stApp:has(.av-live-camera-page-anchor) .av-state-strip-label {
    color: var(--secondary-text) !important;
    font-size: 13px !important;
}
.stApp:has(.av-live-camera-page-anchor) .av-state-pill.tone-waiting {
    background: var(--sp-pill-bg) !important;
    background-color: var(--sp-pill-bg) !important;
    border: 1px solid var(--sp-pill-border) !important;
    color: var(--sp-pill-text) !important;
}
.stApp:not([data-theme="light"]):has(.av-live-camera-page-anchor) .av-state-pill.tone-working {
    background: #35234D !important;
    border-color: #9560E8 !important;
    color: #E9DDFB !important;
}
.stApp[data-theme="light"]:has(.av-live-camera-page-anchor) .av-state-pill.tone-working {
    background: #EDE3FC !important;
    border-color: #C4B5FD !important;
    color: #6D28D9 !important;
}
.stApp:not([data-theme="light"]):has(.av-live-camera-page-anchor) .av-state-pill.tone-ready {
    background: rgba(16, 185, 129, 0.14) !important;
    border: 1px solid rgba(16, 185, 129, 0.42) !important;
    color: #34D399 !important;
}
.stApp[data-theme="light"]:has(.av-live-camera-page-anchor) .av-state-pill.tone-ready {
    background: #ECFDF5 !important;
    border: 1px solid #6EE7B7 !important;
    color: #047857 !important;
}
.stApp:not([data-theme="light"]):has(.av-live-camera-page-anchor) .av-state-pill.tone-error {
    background: rgba(239, 68, 68, 0.15) !important;
    border: 1px solid rgba(239, 68, 68, 0.45) !important;
    color: #FCA5A5 !important;
}
.stApp[data-theme="light"]:has(.av-live-camera-page-anchor) .av-state-pill.tone-error {
    background: #FEF2F2 !important;
    border: 1px solid #FCA5A5 !important;
    color: #B91C1C !important;
}
.stApp[data-theme="light"]:has(.av-live-camera-page-anchor) .live-camera-error-banner {
    background: #FEF2F2 !important;
    border-color: #FCA5A5 !important;
    color: #991B1B !important;
}
.stApp[data-theme="light"]:has(.av-live-camera-page-anchor) .live-camera-error-banner .error-banner-title {
    color: #991B1B !important;
}
.stApp[data-theme="light"]:has(.av-live-camera-page-anchor) .live-camera-error-banner .error-banner-body {
    color: #7F1D1D !important;
}
.stApp[data-theme="light"]:has(.av-live-camera-page-anchor) .live-camera-error-banner .error-banner-retry-btn {
    background: #7735E8 !important;
}

/* Right Column: Detected Faces / Results Header, Badges, Waiting State & Face Cards */
.stApp:has(.av-live-camera-page-anchor) .results-panel-header {
    min-height: 46px !important;
    margin-bottom: 0 !important;
    gap: 8px !important;
    flex-wrap: wrap !important;
    align-items: center !important;
}
.stApp:has(.av-live-camera-page-anchor) .results-panel-title {
    font-size: 20px !important;
    font-weight: 700 !important;
    color: var(--primary-text) !important;
}
.stApp:has(.av-live-camera-page-anchor) .results-count-badge {
    white-space: nowrap !important;
    flex-shrink: 0 !important;
}
.stApp:not([data-theme="light"]):has(.av-live-camera-page-anchor) .results-count-badge,
.stApp:not([data-theme="light"]):has(.av-live-camera-page-anchor) .results-count-badge.badge-waiting {
    background: #251D38 !important;
    border: 1px solid #443258 !important;
    color: #D7C8F5 !important;
    border-radius: 999px !important;
    font-size: 12.5px !important;
    font-weight: 600 !important;
    padding: 4px 12px !important;
}
.stApp[data-theme="light"]:has(.av-live-camera-page-anchor) .results-count-badge,
.stApp[data-theme="light"]:has(.av-live-camera-page-anchor) .results-count-badge.badge-waiting {
    background: #EEE5FC !important;
    border: 1px solid #DFD2F7 !important;
    color: #5B21B6 !important;
    border-radius: 999px !important;
    font-size: 12.5px !important;
    font-weight: 600 !important;
    padding: 4px 12px !important;
}
.stApp:not([data-theme="light"]):has(.av-live-camera-page-anchor) .results-count-badge.badge-analysing {
    background: #35234D !important;
    border-color: #9560E8 !important;
    color: #E9DDFB !important;
}
.stApp[data-theme="light"]:has(.av-live-camera-page-anchor) .results-count-badge.badge-analysing {
    background: #EDE3FC !important;
    border-color: #C4B5FD !important;
    color: #6D28D9 !important;
}
.stApp:not([data-theme="light"]):has(.av-live-camera-page-anchor) .results-count-badge.badge-live {
    background: rgba(16, 185, 129, 0.14) !important;
    border-color: rgba(16, 185, 129, 0.40) !important;
    color: #34D399 !important;
}
.stApp[data-theme="light"]:has(.av-live-camera-page-anchor) .results-count-badge.badge-live {
    background: #ECFDF5 !important;
    border-color: #6EE7B7 !important;
    color: #047857 !important;
}
.stApp:not([data-theme="light"]):has(.av-live-camera-page-anchor) .results-count-badge.badge-error {
    background: rgba(239, 68, 68, 0.15) !important;
    border-color: rgba(239, 68, 68, 0.45) !important;
    color: #FCA5A5 !important;
}
.stApp[data-theme="light"]:has(.av-live-camera-page-anchor) .results-count-badge.badge-error {
    background: #FEF2F2 !important;
    border-color: #FCA5A5 !important;
    color: #B91C1C !important;
}
.stApp:has(.av-live-camera-page-anchor) .live-empty-results-card {
    background: var(--sp-empty-bg) !important;
    background-color: var(--sp-empty-bg) !important;
    border: 1.5px dashed var(--sp-dropzone-border) !important;
    border-radius: 14px !important;
    min-height: 244px !important;
    padding: 28px 22px !important;
    box-shadow: var(--sp-card-shadow) !important;
}
.stApp[data-theme="light"]:has(.av-live-camera-page-anchor) .live-empty-results-card:not(.analysing-card):not(.camera-unavailable-card) {
    border-color: #C4A7F5 !important;
}
.stApp:has(.av-live-camera-page-anchor) .live-empty-results-card.analysing-card {
    border: 1.25px solid var(--accent-color) !important;
}
.stApp:has(.av-live-camera-page-anchor) .live-empty-results-card.camera-unavailable-card {
    border: 1.25px solid rgba(239, 68, 68, 0.50) !important;
}
.stApp:has(.av-live-camera-page-anchor) .empty-icon-circle {
    width: 54px !important;
    height: 54px !important;
    min-width: 54px !important;
    min-height: 54px !important;
    background: var(--sp-icon-bg) !important;
    border: 1px solid var(--sp-icon-border) !important;
    margin-bottom: 14px !important;
}
.stApp:has(.av-live-camera-page-anchor) .empty-icon-circle.error-circle {
    background: rgba(239, 68, 68, 0.14) !important;
    border-color: rgba(239, 68, 68, 0.35) !important;
}
.stApp:not([data-theme="light"]):has(.av-live-camera-page-anchor) .empty-icon-circle:not(.error-circle) svg {
    width: 26px !important;
    height: 26px !important;
    stroke: var(--accent-purple) !important;
}
.stApp[data-theme="light"]:has(.av-live-camera-page-anchor) .empty-icon-circle:not(.error-circle) svg {
    width: 26px !important;
    height: 26px !important;
    stroke: var(--accent-color) !important;
}
.stApp:has(.av-live-camera-page-anchor) .empty-results-title {
    font-size: 16.5px !important;
    font-weight: 700 !important;
    color: var(--primary-text) !important;
}
.stApp:has(.av-live-camera-page-anchor) .empty-results-desc {
    font-size: 13.5px !important;
    color: var(--secondary-text) !important;
    max-width: 340px !important;
}
.stApp:has(.av-live-camera-page-anchor) .live-face-result-card {
    background: var(--card-bg) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: 14px !important;
    box-shadow: var(--sp-card-shadow) !important;
}
.stApp:has(.av-live-camera-page-anchor) .face-avatar-circle {
    border-color: var(--accent-color) !important;
    background: var(--dropzone-bg) !important;
}
.stApp:has(.av-live-camera-page-anchor) :is(.face-card-title, .age-stat-value, .gender-conf-val) {
    color: var(--primary-text) !important;
    font-variant-numeric: tabular-nums !important;
}
.stApp:has(.av-live-camera-page-anchor) :is(.age-stat-label, .age-stat-unit, .gender-conf-label) {
    color: var(--secondary-text) !important;
}
.stApp:not([data-theme="light"]):has(.av-live-camera-page-anchor) .face-pill-gender {
    background: #302344 !important;
    border: 1px solid #8E5CE6 !important;
    color: #F5F0FF !important;
}
.stApp[data-theme="light"]:has(.av-live-camera-page-anchor) .face-pill-gender {
    background: #EDE3FC !important;
    border: 1px solid #C4B5FD !important;
    color: #5B21B6 !important;
}
.stApp:not([data-theme="light"]):has(.av-live-camera-page-anchor) .face-pill-emotion {
    background: rgba(16, 185, 129, 0.14) !important;
    border-color: rgba(16, 185, 129, 0.40) !important;
    color: #34D399 !important;
}
.stApp[data-theme="light"]:has(.av-live-camera-page-anchor) .face-pill-emotion {
    background: #ECFDF5 !important;
    border-color: #6EE7B7 !important;
    color: #047857 !important;
}
.stApp:has(.av-live-camera-page-anchor) .age-group-pill {
    background: var(--sp-pill-bg) !important;
    border: 1px solid var(--sp-pill-border) !important;
    color: var(--sp-pill-text) !important;
}
.stApp:not([data-theme="light"]):has(.av-live-camera-page-anchor) .gender-conf-bar-track {
    background: #271F3E !important;
}
.stApp[data-theme="light"]:has(.av-live-camera-page-anchor) .gender-conf-bar-track {
    background: #EEE6FC !important;
}
.stApp:has(.av-live-camera-page-anchor) .gender-conf-bar-fill {
    background: linear-gradient(90deg, #7735E8 0%, #9862F2 100%) !important;
}
.stApp:has(.av-live-camera-page-anchor) .face-card-disclaimer {
    color: var(--muted-text) !important;
    border-top-color: var(--border-subtle) !important;
}
.stApp:has(.av-live-camera-page-anchor) .av-skel-card {
    background: var(--card-bg) !important;
    border-color: var(--border-color) !important;
}
.stApp:not([data-theme="light"]):has(.av-live-camera-page-anchor) .av-skel {
    background: linear-gradient(90deg, #211B30 25%, #2E2447 50%, #211B30 75%) !important;
    background-size: 200% 100% !important;
}
.stApp[data-theme="light"]:has(.av-live-camera-page-anchor) .av-skel {
    background: linear-gradient(90deg, #EDE5FC 25%, #F6F1FE 50%, #EDE5FC 75%) !important;
    background-size: 200% 100% !important;
}
.stApp:has(.av-live-camera-page-anchor) .av-skel-caption {
    color: var(--secondary-text) !important;
}

/* Responsive Tablet & Mobile Adaptation */
@media (max-width: 960px) {
    .stApp:has(.st-key-page_root_live_camera .av-page-ready[data-route="live_camera"]) .stMainBlockContainer.block-container,
    .stApp:has(.st-key-page_root_live_camera .av-page-ready[data-route="live_camera"]) [data-testid="stMainBlockContainer"],
    .stApp:has(.st-key-page_root_live_camera .av-page-ready[data-route="live_camera"]) [data-testid="stAppViewContainer"] .block-container,
    .stApp:has(.av-route-intent[data-target-route="live_camera"]):has(.st-key-page_root_live_camera .av-page-ready[data-route="live_camera"]) .stMainBlockContainer.block-container,
    .stApp:has(.av-route-intent[data-target-route="live_camera"]):has(.st-key-page_root_live_camera .av-page-ready[data-route="live_camera"]) [data-testid="stMainBlockContainer"],
    .stApp:has(.av-route-intent[data-target-route="live_camera"]):has(.st-key-page_root_live_camera .av-page-ready[data-route="live_camera"]) [data-testid="stAppViewContainer"] .block-container {
        padding: 44px 16px 24px !important;
    }
    .stApp:has(.av-live-camera-page-anchor) .camera-header-title {
        font-size: 25px !important;
    }
    .stApp:has(.av-live-camera-page-anchor) [data-testid="stHorizontalBlock"]:has(.st-key-camera_mode_segmented) {
        gap: 18px !important;
    }
    .stApp:has(.av-live-camera-page-anchor) .av-state-strip {
        flex-wrap: wrap !important;
    }
    .stApp:has(.av-live-camera-page-anchor) .results-panel-header {
        min-height: 0 !important;
    }
}
@media (max-width: 600px) {
    .stApp:has(.av-live-camera-page-anchor) .device-select-dropdown {
        font-size: 12.2px !important;
    }
    .stApp:has(.av-live-camera-page-anchor) div.st-key-camera_mode_segmented div[role="radiogroup"] label {
        padding: 8px 6px !important;
    }
    .stApp:has(.av-live-camera-page-anchor) div.st-key-camera_mode_segmented label [data-testid="stMarkdownContainer"] p {
        font-size: 13px !important;
        white-space: normal !important;
    }
    .stApp:has(.av-live-camera-page-anchor) .live-stats-strip {
        grid-template-columns: repeat(2, 1fr) !important;
        gap: 10px 0 !important;
        padding: 12px 8px !important;
    }
    .stApp:has(.av-live-camera-page-anchor) .live-stats-strip .stat-cell:nth-child(odd) {
        border-inline-start: none !important;
    }
    .stApp:not([data-theme="light"]):has(.av-live-camera-page-anchor) .live-stats-strip .stat-cell:nth-child(n+3) {
        border-top: 1px solid #35284E !important;
        padding-top: 10px !important;
    }
    .stApp[data-theme="light"]:has(.av-live-camera-page-anchor) .live-stats-strip .stat-cell:nth-child(n+3) {
        border-top: 1px solid #DFD2F7 !important;
        padding-top: 10px !important;
    }
}
</style>
"""


from ui.settings_ui import (
    build_model_runtime_summary_html,
    build_privacy_row_html,
    build_settings_hero_html,
    build_settings_section_header_html,
    build_settings_wave_data_uris,
)

_SETTINGS_SVG_ASSETS = build_settings_wave_data_uris()

_SETTINGS_PAGE_CSS_TEMPLATE = """
<style>
/* ============================================================ */
/* SETTINGS PAGE — ABOUT-AI ALIGNED DESIGN SYSTEM               */
/* ============================================================ */

/* Seamless Continuous Wave Canvas (Zero horizontal cutoff across full scroll height) */
.stApp:not([data-theme="light"]):has(.st-key-page_root_settings .av-page-ready[data-route="settings"]) [data-testid="stMain"],
.stApp:not([data-theme="light"]):has(.av-route-intent[data-target-route="settings"]):has(.st-key-page_root_settings .av-page-ready[data-route="settings"]) [data-testid="stMain"] {
    background: #181425 !important;
    background-color: #181425 !important;
    display: block !important;
    overflow-x: hidden !important;
    overflow-y: auto !important;
}
.stApp[data-theme="light"]:has(.st-key-page_root_settings .av-page-ready[data-route="settings"]) [data-testid="stMain"],
.stApp[data-theme="light"]:has(.av-route-intent[data-target-route="settings"]):has(.st-key-page_root_settings .av-page-ready[data-route="settings"]) [data-testid="stMain"] {
    background: #F7F4FD !important;
    background-color: #F7F4FD !important;
    display: block !important;
    overflow-x: hidden !important;
    overflow-y: auto !important;
}

.stApp:has(.st-key-page_root_settings .av-page-ready[data-route="settings"]) .stMainBlockContainer.block-container,
.stApp:has(.st-key-page_root_settings .av-page-ready[data-route="settings"]) [data-testid="stMainBlockContainer"],
.stApp:has(.st-key-page_root_settings .av-page-ready[data-route="settings"]) [data-testid="stAppViewContainer"] .block-container,
.stApp:has(.av-route-intent[data-target-route="settings"]):has(.st-key-page_root_settings .av-page-ready[data-route="settings"]) .stMainBlockContainer.block-container,
.stApp:has(.av-route-intent[data-target-route="settings"]):has(.st-key-page_root_settings .av-page-ready[data-route="settings"]) [data-testid="stMainBlockContainer"],
.stApp:has(.av-route-intent[data-target-route="settings"]):has(.st-key-page_root_settings .av-page-ready[data-route="settings"]) [data-testid="stAppViewContainer"] .block-container {
    display: block !important;
    flex: none !important;
    width: 100% !important;
    max-width: 100% !important;
    height: auto !important;
    max-height: none !important;
    min-height: 100% !important;
    margin: 0 !important;
    padding: 14px 0 36px !important;
    box-sizing: border-box !important;
    position: relative !important;
    z-index: 1 !important;
}

.stApp:not([data-theme="light"]):has(.st-key-page_root_settings .av-page-ready[data-route="settings"]) [data-testid="stMainBlockContainer"]::before,
.stApp:not([data-theme="light"]):has(.av-route-intent[data-target-route="settings"]):has(.st-key-page_root_settings .av-page-ready[data-route="settings"]) [data-testid="stMainBlockContainer"]::before {
    content: "" !important;
    position: absolute !important;
    inset: 0 !important;
    width: 100% !important;
    height: 100% !important;
    background: url("__SETTINGS_WAVES_DARK__") no-repeat center top / 100% 100% !important;
    pointer-events: none !important;
    z-index: 0 !important;
}
.stApp[data-theme="light"]:has(.st-key-page_root_settings .av-page-ready[data-route="settings"]) [data-testid="stMainBlockContainer"]::before,
.stApp[data-theme="light"]:has(.av-route-intent[data-target-route="settings"]):has(.st-key-page_root_settings .av-page-ready[data-route="settings"]) [data-testid="stMainBlockContainer"]::before {
    content: "" !important;
    position: absolute !important;
    inset: 0 !important;
    width: 100% !important;
    height: 100% !important;
    background: url("__SETTINGS_WAVES_LIGHT__") no-repeat center top / 100% 100% !important;
    pointer-events: none !important;
    z-index: 0 !important;
}

/* Inner Content Bounds Matched to About AI (1320px outer / 1240px inner + clamp margins) */
.stApp:has(.st-key-page_root_settings .av-page-ready[data-route="settings"]) [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"],
.stApp:has(.av-route-intent[data-target-route="settings"]):has(.st-key-page_root_settings .av-page-ready[data-route="settings"]) [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] {
    width: 100% !important;
    max-width: 1320px !important;
    margin-inline: auto !important;
    padding-inline: clamp(24px, 2.4vw, 40px) !important;
    box-sizing: border-box !important;
    position: relative !important;
    z-index: 1 !important;
}

.stApp:has(.av-settings-page-anchor) :is(.st-key-settings-page-container, .st-key-settings-page-container > [data-testid="stVerticalBlock"], .st-key-settings-page-container [data-testid="stLayoutWrapper"]) {
    width: 100% !important;
    max-width: 1240px !important;
    min-width: 0 !important;
    margin-inline: auto !important;
    box-sizing: border-box !important;
}
.stApp:has(.av-settings-page-anchor) .st-key-settings-page-container > [data-testid="stVerticalBlock"] {
    gap: 24px !important;
}

/* Settings Breadcrumb (aligned to About AI typography) */
.stApp:has(.av-settings-page-anchor) .header-breadcrumb {
    margin: 0 0 8px 0 !important;
    font-size: 13px !important;
}
.stApp:has(.av-settings-page-anchor) :is(.breadcrumb-app, .breadcrumb-parent) {
    color: var(--muted-text) !important;
    font-weight: 500 !important;
}
.stApp:has(.av-settings-page-anchor) .breadcrumb-sep {
    color: var(--muted-text) !important;
    opacity: 0.72 !important;
}
.stApp:has(.av-settings-page-anchor) .breadcrumb-current {
    color: var(--primary-text) !important;
    font-weight: 700 !important;
}

/* Sidebar Sub-Navigation Hierarchy inside Settings */
.stApp:not([data-theme="light"]):has(.av-settings-page-anchor) section[data-testid="stSidebar"] [class*="st-key-subnav_"] {
    border-left-color: rgba(198, 176, 236, 0.18) !important;
}
.stApp[data-theme="light"]:has(.av-settings-page-anchor) section[data-testid="stSidebar"] [class*="st-key-subnav_"] {
    border-left-color: #DFD2F7 !important;
}

/* Compact Top Settings Hero Banner */
.stApp:not([data-theme="light"]):has(.av-settings-page-anchor) {
    --settings-hero-bg: linear-gradient(135deg, #211938 0%, #2B1F4A 62%, #39225D 100%);
    --settings-pill-bg: rgba(149, 96, 232, 0.16);
    --settings-pill-border: rgba(177, 138, 244, 0.34);
    --settings-pill-text: #DFC7FE;
}
.stApp[data-theme="light"]:has(.av-settings-page-anchor) {
    --settings-hero-bg: linear-gradient(135deg, #FFFFFF 0%, #F6F1FE 62%, #ECE1FC 100%);
    --settings-pill-bg: #EFE5FC;
    --settings-pill-border: #DFD2F7;
    --settings-pill-text: #5B21B6;
}

.stApp:has(.av-settings-page-anchor) .settings-hero-banner {
    display: grid !important;
    grid-template-columns: minmax(0, 1fr) 170px !important;
    align-items: center !important;
    gap: 20px !important;
    background: var(--settings-hero-bg) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: 16px !important;
    box-shadow: var(--sp-card-shadow) !important;
    padding: 20px 26px !important;
    min-height: 118px !important;
    max-width: 1240px !important;
    margin: 0 auto 8px auto !important;
    box-sizing: border-box !important;
}
.stApp:has(.av-settings-page-anchor) .settings-hero-copy {
    display: flex !important;
    flex-direction: column !important;
    gap: 6px !important;
    min-width: 0 !important;
}
.stApp:has(.av-settings-page-anchor) .settings-title {
    margin: 0 !important;
    font-size: clamp(28px, 2.2vw, 35px) !important;
    font-weight: 800 !important;
    line-height: 1.14 !important;
    letter-spacing: -0.025em !important;
    color: var(--primary-text) !important;
}
.stApp:has(.av-settings-page-anchor) .settings-subtitle {
    margin: 0 !important;
    font-size: 14.5px !important;
    line-height: 1.48 !important;
    color: var(--secondary-text) !important;
}
.stApp:has(.av-settings-page-anchor) .settings-hero-pills {
    display: flex !important;
    flex-wrap: wrap !important;
    align-items: center !important;
    gap: 8px !important;
    margin-top: 6px !important;
}
.stApp:has(.av-settings-page-anchor) .settings-hero-pill {
    display: inline-flex !important;
    align-items: center !important;
    padding: 4px 10px !important;
    border-radius: 999px !important;
    font-size: 12px !important;
    font-weight: 600 !important;
    background: var(--settings-pill-bg) !important;
    border: 1px solid var(--settings-pill-border) !important;
    color: var(--settings-pill-text) !important;
    line-height: 1.25 !important;
    white-space: nowrap !important;
}
.stApp:not([data-theme="light"]):has(.av-settings-page-anchor) .settings-hero-pill--ready {
    background: rgba(16, 185, 129, 0.16) !important;
    border-color: rgba(52, 211, 153, 0.36) !important;
    color: #6EE7B7 !important;
}
.stApp[data-theme="light"]:has(.av-settings-page-anchor) .settings-hero-pill--ready {
    background: #ECFDF5 !important;
    border-color: #A7F3D0 !important;
    color: #047857 !important;
}
.stApp:not([data-theme="light"]):has(.av-settings-page-anchor) .settings-hero-pill--warn {
    background: rgba(245, 158, 11, 0.16) !important;
    border-color: rgba(251, 191, 36, 0.38) !important;
    color: #FCD34D !important;
}
.stApp[data-theme="light"]:has(.av-settings-page-anchor) .settings-hero-pill--warn {
    background: #FFFBEB !important;
    border-color: #FDE68A !important;
    color: #B45309 !important;
}
.stApp:has(.av-settings-page-anchor) .settings-hero-art {
    display: flex !important;
    align-items: center !important;
    justify-content: flex-end !important;
    pointer-events: none !important;
}
.stApp:has(.av-settings-page-anchor) .settings-hero-svg {
    width: 162px !important;
    height: auto !important;
    display: block !important;
}

/* Section Wrappers & About-AI Accent Bar Headings */
.stApp:has(.av-settings-page-anchor) :is(.st-key-settings-card-appearance, .st-key-settings-card-privacy, .st-key-settings-card-model) {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    border-radius: 0 !important;
    padding: 0 !important;
    width: 100% !important;
    max-width: none !important;
    min-width: 0 !important;
    box-sizing: border-box !important;
}
.stApp:has(.av-settings-page-anchor) :is(.st-key-settings-card-appearance, .st-key-settings-card-privacy, .st-key-settings-card-model) > [data-testid="stVerticalBlock"] {
    gap: 14px !important;
}

.stApp:has(.av-settings-page-anchor) .settings-sec-head {
    display: flex !important;
    flex-direction: column !important;
    gap: 4px !important;
    margin-bottom: 6px !important;
}
.stApp:has(.av-settings-page-anchor) .settings-sec-title-row {
    display: flex !important;
    align-items: center !important;
    gap: 10px !important;
}
.stApp:has(.av-settings-page-anchor) .settings-accent-bar {
    display: inline-block !important;
    width: 4px !important;
    height: 22px !important;
    border-radius: 4px !important;
    background: linear-gradient(180deg, var(--accent-purple), var(--accent-color)) !important;
    flex-shrink: 0 !important;
}
.stApp:has(.av-settings-page-anchor) .settings-sec-title {
    margin: 0 !important;
    font-size: clamp(19px, 1.35vw, 22px) !important;
    font-weight: 700 !important;
    line-height: 1.25 !important;
    color: var(--primary-text) !important;
    letter-spacing: -0.015em !important;
}
.stApp:has(.av-settings-page-anchor) .settings-sec-subtitle {
    margin: 0 !important;
    padding-left: 14px !important;
    font-size: 13.5px !important;
    line-height: 1.45 !important;
    color: var(--secondary-text) !important;
}

/* Shared Surface Card Styling (Matches Dark #1B1628 / Light #FFFFFF) */
.stApp:has(.av-settings-page-anchor) :is(.st-key-settings-privacy-box, .st-key-settings-model-spec-box, .settings-runtime-card) {
    background: var(--card-bg) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: 15px !important;
    box-shadow: var(--sp-card-shadow) !important;
    box-sizing: border-box !important;
    min-width: 0 !important;
}

/* Appearance Choice Cards (Side-by-side equal grid with crisp UI wireframe thumbnails) */
.stApp:has(.av-settings-page-anchor) .st-key-settings-card-appearance [data-testid="stHorizontalBlock"] {
    display: grid !important;
    grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
    gap: 18px !important;
    width: 100% !important;
}
.stApp:has(.av-settings-page-anchor) .st-key-settings-card-appearance [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
    width: auto !important;
    min-width: 0 !important;
}

.stApp:has(.av-settings-page-anchor) .st-key-theme_light button,
.stApp:has(.av-settings-page-anchor) .st-key-theme_dark button {
    position: relative !important;
    height: auto !important;
    min-height: 174px !important;
    border-radius: 15px !important;
    padding: 112px 104px 16px 18px !important;
    display: flex !important;
    flex-direction: column !important;
    justify-content: flex-end !important;
    align-items: flex-start !important;
    text-align: left !important;
    box-shadow: var(--sp-card-shadow) !important;
    transition: transform 0.16s ease, background-color 0.16s ease !important;
}
.stApp:has(.av-settings-page-anchor) .st-key-theme_light button:hover,
.stApp:has(.av-settings-page-anchor) .st-key-theme_dark button:hover {
    transform: translateY(-1px) !important;
}
.stApp:has(.av-settings-page-anchor) .st-key-theme_light button:focus-visible,
.stApp:has(.av-settings-page-anchor) .st-key-theme_dark button:focus-visible {
    outline: 2px solid var(--accent-color) !important;
    outline-offset: 2px !important;
}

.stApp:has(.av-settings-page-anchor) .st-key-theme_light button {
    background: #FFFFFF !important;
}
.stApp:has(.av-settings-page-anchor) .st-key-theme_light button:hover {
    background: #FAF7FF !important;
}
.stApp:has(.av-settings-page-anchor) .st-key-theme_dark button {
    background: #1B1628 !important;
}
.stApp:has(.av-settings-page-anchor) .st-key-theme_dark button:hover {
    background: #231C35 !important;
}

/* Active non-jumping border selection + accessible Active badge */
.stApp[data-theme="light"]:has(.av-settings-page-anchor) .st-key-theme_light button {
    border: 2px solid #7735E8 !important;
    box-shadow: 0 0 0 3px rgba(119, 53, 232, 0.14), var(--sp-card-shadow) !important;
}
.stApp[data-theme="light"]:has(.av-settings-page-anchor) .st-key-theme_dark button {
    border: 2px solid #DFD2F7 !important;
}
.stApp:not([data-theme="light"]):has(.av-settings-page-anchor) .st-key-theme_light button {
    border: 2px solid #443258 !important;
}
.stApp:not([data-theme="light"]):has(.av-settings-page-anchor) .st-key-theme_dark button {
    border: 2px solid #9560E8 !important;
    box-shadow: 0 0 0 3px rgba(149, 96, 232, 0.22), var(--sp-card-shadow) !important;
}

/* Wireframe Theme Thumbnail inside button::before */
.stApp:has(.av-settings-page-anchor) .st-key-theme_light button::before {
    content: "" !important;
    position: absolute !important;
    top: 12px !important;
    left: 12px !important;
    right: 12px !important;
    width: auto !important;
    height: 86px !important;
    border-radius: 10px !important;
    border: 1px solid #DFD2F7 !important;
    box-shadow: none !important;
    background: url("__SETTINGS_PREVIEW_LIGHT__") no-repeat center / 100% 100% !important;
}
.stApp:has(.av-settings-page-anchor) .st-key-theme_dark button::before {
    content: "" !important;
    position: absolute !important;
    top: 12px !important;
    left: 12px !important;
    right: 12px !important;
    width: auto !important;
    height: 86px !important;
    border-radius: 10px !important;
    border: 1px solid #39284F !important;
    box-shadow: none !important;
    background: url("__SETTINGS_PREVIEW_DARK__") no-repeat center / 100% 100% !important;
}

/* Active / Select Pill Badge inside button::after */
.stApp:has(.av-settings-page-anchor) :is(.st-key-theme_light, .st-key-theme_dark) button::after {
    position: absolute !important;
    right: 16px !important;
    bottom: 18px !important;
    padding: 4px 10px !important;
    border-radius: 999px !important;
    font-size: 11.5px !important;
    font-weight: 700 !important;
    line-height: 1.2 !important;
    pointer-events: none !important;
}
.stApp[data-theme="light"]:has(.av-settings-page-anchor) .st-key-theme_light button::after {
    content: "✓ Active" !important;
    background: #EFE5FC !important;
    color: #5B21B6 !important;
    border: 1px solid #CDB5F7 !important;
}
.stApp[data-theme="light"]:has(.av-settings-page-anchor) .st-key-theme_dark button::after {
    content: "Select" !important;
    background: #2B2240 !important;
    color: #DFC7FE !important;
    border: 1px solid #4B3969 !important;
}
.stApp:not([data-theme="light"]):has(.av-settings-page-anchor) .st-key-theme_dark button::after {
    content: "✓ Active" !important;
    background: rgba(149, 96, 232, 0.24) !important;
    color: #DFC7FE !important;
    border: 1px solid rgba(177, 138, 244, 0.48) !important;
}
.stApp:not([data-theme="light"]):has(.av-settings-page-anchor) .st-key-theme_light button::after {
    content: "Select" !important;
    background: #F5F0FC !important;
    color: #51476B !important;
    border: 1px solid #DFD2F7 !important;
}

/* Card Typography inside Theme Swatch Buttons */
.stApp:has(.av-settings-page-anchor) :is(.st-key-theme_light, .st-key-theme_dark) button :is(div, p, span) {
    white-space: normal !important;
    overflow: visible !important;
    text-overflow: clip !important;
}
.stApp:has(.av-settings-page-anchor) .st-key-theme_light button [data-testid="stMarkdownContainer"] p {
    color: #51476B !important;
    -webkit-text-fill-color: #51476B !important;
    font-size: 12.5px !important;
    font-weight: 500 !important;
    line-height: 1.38 !important;
    margin: 0 !important;
}
.stApp:has(.av-settings-page-anchor) .st-key-theme_light button [data-testid="stMarkdownContainer"] p strong {
    display: block !important;
    color: #191331 !important;
    -webkit-text-fill-color: #191331 !important;
    font-size: 15.5px !important;
    font-weight: 700 !important;
    margin-bottom: 2px !important;
}
.stApp:has(.av-settings-page-anchor) .st-key-theme_dark button [data-testid="stMarkdownContainer"] p {
    color: #CDC2DF !important;
    -webkit-text-fill-color: #CDC2DF !important;
    font-size: 12.5px !important;
    font-weight: 500 !important;
    line-height: 1.38 !important;
    margin: 0 !important;
}
.stApp:has(.av-settings-page-anchor) .st-key-theme_dark button [data-testid="stMarkdownContainer"] p strong {
    display: block !important;
    color: #F5F0FF !important;
    -webkit-text-fill-color: #F5F0FF !important;
    font-size: 15.5px !important;
    font-weight: 700 !important;
    margin-bottom: 2px !important;
}

/* Privacy Surface Box & Semantic Icon Rows */
.stApp:has(.av-settings-page-anchor) .st-key-settings-privacy-box {
    padding: 8px 22px !important;
    width: 100% !important;
}
.stApp:has(.av-settings-page-anchor) .st-key-settings-privacy-box > [data-testid="stVerticalBlock"] {
    gap: 0 !important;
}
.stApp:has(.av-settings-page-anchor) .st-key-settings-privacy-box .settings-divider {
    margin: 0 !important;
}
.stApp:has(.av-settings-page-anchor) .st-key-settings-privacy-box [data-testid="stHorizontalBlock"] {
    display: flex !important;
    flex-direction: row !important;
    flex-wrap: nowrap !important;
    align-items: center !important;
    justify-content: space-between !important;
    gap: 18px !important;
    width: 100% !important;
    padding: 14px 0 !important;
}
.stApp:has(.av-settings-page-anchor) .st-key-settings-privacy-box [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:first-child {
    flex: 1 1 auto !important;
    width: auto !important;
    min-width: 0 !important;
}
.stApp:has(.av-settings-page-anchor) .st-key-settings-privacy-box [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:last-child {
    flex: 0 0 auto !important;
    width: auto !important;
    min-width: 52px !important;
    display: flex !important;
    justify-content: flex-end !important;
    align-items: center !important;
}
.stApp:has(.av-settings-page-anchor) .settings-privacy-item {
    display: flex !important;
    align-items: center !important;
    gap: 14px !important;
    min-width: 0 !important;
}
.stApp:has(.av-settings-page-anchor) .settings-icon-tile {
    width: 38px !important;
    height: 38px !important;
    border-radius: 10px !important;
    background: var(--sp-icon-bg) !important;
    border: 1px solid var(--sp-icon-border) !important;
    color: var(--accent-purple) !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    flex-shrink: 0 !important;
}
.stApp:has(.av-settings-page-anchor) .settings-icon-tile svg {
    width: 19px !important;
    height: 19px !important;
    stroke: currentColor !important;
    display: block !important;
}
.stApp:has(.av-settings-page-anchor) .settings-row-title {
    color: var(--primary-text) !important;
    font-size: 14.5px !important;
    font-weight: 600 !important;
    line-height: 1.3 !important;
}
.stApp:has(.av-settings-page-anchor) .settings-row-desc {
    color: var(--muted-text) !important;
    font-size: 13px !important;
    line-height: 1.42 !important;
}

.stApp:has(.av-settings-page-anchor) :is(.st-key-toggle_keep_history, .st-key-toggle_expr_default, .st-key-toggle_dev_show_live_timing) {
    width: auto !important;
    margin-inline-start: auto !important;
}
.stApp:has(.av-settings-page-anchor) :is(.st-key-toggle_keep_history, .st-key-toggle_expr_default, .st-key-toggle_dev_show_live_timing) label {
    width: auto !important;
    min-height: 34px !important;
    height: auto !important;
    gap: 0 !important;
    padding-inline-end: 0 !important;
    margin-inline-end: 0 !important;
    justify-content: flex-end !important;
}

/* Card Dividers */
.stApp:not([data-theme="light"]):has(.av-settings-page-anchor) .settings-divider {
    background: #352A46 !important;
}
.stApp[data-theme="light"]:has(.av-settings-page-anchor) .settings-divider {
    background: #E8DFF5 !important;
}

/* Toggle Switches (Dark & Light, On & Off) */
.stApp:not([data-theme="light"]):has(.av-settings-page-anchor) [data-testid="stCheckbox"]:has(input[role="switch"]:not(:checked)) > label > div:first-of-type {
    background: #3D3254 !important;
    background-color: #3D3254 !important;
    border-color: #554575 !important;
}
.stApp:not([data-theme="light"]):has(.av-settings-page-anchor) [data-testid="stCheckbox"]:has(input[role="switch"]:checked) > label > div:first-of-type {
    background: #7735E8 !important;
    background-color: #7735E8 !important;
    border-color: #9560E8 !important;
}
.stApp[data-theme="light"]:has(.av-settings-page-anchor) [data-testid="stCheckbox"]:has(input[role="switch"]:not(:checked)) > label > div:first-of-type {
    background: #D6C8EF !important;
    background-color: #D6C8EF !important;
    border-color: #C3B1E6 !important;
}
.stApp[data-theme="light"]:has(.av-settings-page-anchor) [data-testid="stCheckbox"]:has(input[role="switch"]:checked) > label > div:first-of-type {
    background: #7735E8 !important;
    background-color: #7735E8 !important;
    border-color: #6E33DB !important;
}
.stApp:has(.av-settings-page-anchor) [data-testid="stCheckbox"]:has(input[role="switch"]:focus-visible) > label > div:first-of-type {
    outline: 2px solid var(--accent-color) !important;
    outline-offset: 2px !important;
}

/* Model Two-Column Layout (1.45fr Specs & Tools | 1fr Active Runtime Card) */
.stApp:has(.av-settings-page-anchor) .st-key-settings-card-model [data-testid="stHorizontalBlock"]:has(.st-key-settings-model-spec-box) {
    display: grid !important;
    grid-template-columns: minmax(0, 1.45fr) minmax(0, 1fr) !important;
    gap: 18px !important;
    align-items: stretch !important;
    width: 100% !important;
}
.stApp:has(.av-settings-page-anchor) .st-key-settings-card-model [data-testid="stHorizontalBlock"]:has(.st-key-settings-model-spec-box) > [data-testid="stColumn"] {
    width: auto !important;
    min-width: 0 !important;
    display: flex !important;
    flex-direction: column !important;
    align-items: stretch !important;
}
.stApp:has(.av-settings-page-anchor) .st-key-settings-card-model [data-testid="stHorizontalBlock"]:has(.st-key-settings-model-spec-box) > [data-testid="stColumn"] div:has(.st-key-settings-model-summary-box),
.stApp:has(.av-settings-page-anchor) .st-key-settings-card-model [data-testid="stHorizontalBlock"]:has(.st-key-settings-model-spec-box) > [data-testid="stColumn"] div:has(.st-key-settings-model-spec-box),
.stApp:has(.av-settings-page-anchor) .st-key-settings-model-spec-box,
.stApp:has(.av-settings-page-anchor) .st-key-settings-model-summary-box,
.stApp:has(.av-settings-page-anchor) .st-key-settings-model-summary-box div:has(.settings-runtime-card) {
    flex: 1 1 auto !important;
    height: auto !important;
    min-height: 0 !important;
    min-width: 0 !important;
    display: flex !important;
    flex-direction: column !important;
}
.stApp:has(.av-settings-page-anchor) .st-key-settings-model-summary-box > [data-testid="stVerticalBlock"],
.stApp:has(.av-settings-page-anchor) .st-key-settings-model-summary-box div:has(.settings-runtime-card) {
    gap: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
}

/* Equal height binding for right Active Runtime summary card */
.stApp:has(.av-settings-page-anchor) .st-key-settings-model-summary-box .settings-runtime-card {
    flex: 1 1 0% !important;
    height: 100% !important;
    min-height: 0 !important;
}

/* Left Card: Specs & Diagnostics */
.stApp:has(.av-settings-page-anchor) .st-key-settings-model-spec-box {
    padding: 14px 22px 20px !important;
}
.stApp:has(.av-settings-page-anchor) .st-key-settings-model-spec-box > [data-testid="stVerticalBlock"] {
    gap: 0 !important;
}
.stApp:has(.av-settings-page-anchor) .st-key-settings-model-spec-box :is(.settings-model-row, [data-testid="stElementContainer"], [data-testid="stMarkdownContainer"], [data-testid="stExpander"]) {
    width: 100% !important;
    max-width: none !important;
    min-width: 0 !important;
    box-sizing: border-box !important;
}
.stApp:has(.av-settings-page-anchor) .st-key-settings-model-spec-box .settings-model-row {
    display: grid !important;
    grid-template-columns: minmax(120px, 34%) minmax(0, 1fr) !important;
    gap: 12px !important;
    align-items: center !important;
    padding: 10px 0 !important;
    min-height: 40px !important;
}
.stApp:has(.av-settings-page-anchor) .settings-model-key {
    color: var(--secondary-text) !important;
    font-size: 13.5px !important;
    font-weight: 600 !important;
}
.stApp:has(.av-settings-page-anchor) .settings-model-value {
    color: var(--primary-text) !important;
    font-size: 13.5px !important;
    font-weight: 600 !important;
    text-align: right !important;
    display: flex !important;
    justify-content: flex-end !important;
    align-items: center !important;
    min-width: 0 !important;
    word-break: break-word !important;
}
.stApp:has(.av-settings-page-anchor) .st-key-settings-model-spec-box .settings-divider {
    margin: 0 !important;
}

/* Status Pill (Dynamic state indicator: Ready / Not tested / Attention) */
.stApp:has(.av-settings-page-anchor) .settings-status-pill {
    display: inline-flex !important;
    align-items: center !important;
    gap: 6px !important;
    padding: 3px 10px !important;
    border-radius: 999px !important;
    font-size: 12px !important;
    font-weight: 700 !important;
    line-height: 1.25 !important;
    width: fit-content !important;
}
.stApp:has(.av-settings-page-anchor) .settings-status-dot {
    width: 7px !important;
    height: 7px !important;
    border-radius: 50% !important;
    background: currentColor !important;
    flex-shrink: 0 !important;
}
.stApp:not([data-theme="light"]):has(.av-settings-page-anchor) .settings-status-pill--neutral {
    background: #2A213F !important;
    border: 1px solid #4B3969 !important;
    color: #D7C8F5 !important;
}
.stApp[data-theme="light"]:has(.av-settings-page-anchor) .settings-status-pill--neutral {
    background: #EEE5FC !important;
    border: 1px solid #DFD2F7 !important;
    color: #5B21B6 !important;
}
.stApp:not([data-theme="light"]):has(.av-settings-page-anchor) .settings-status-pill--ready {
    background: rgba(16, 185, 129, 0.16) !important;
    border: 1px solid rgba(52, 211, 153, 0.36) !important;
    color: #6EE7B7 !important;
}
.stApp[data-theme="light"]:has(.av-settings-page-anchor) .settings-status-pill--ready {
    background: #ECFDF5 !important;
    border: 1px solid #A7F3D0 !important;
    color: #047857 !important;
}
.stApp:not([data-theme="light"]):has(.av-settings-page-anchor) .settings-status-pill--warn {
    background: rgba(245, 158, 11, 0.16) !important;
    border: 1px solid rgba(251, 191, 36, 0.38) !important;
    color: #FCD34D !important;
}
.stApp[data-theme="light"]:has(.av-settings-page-anchor) .settings-status-pill--warn {
    background: #FFFBEB !important;
    border: 1px solid #FDE68A !important;
    color: #B45309 !important;
}

/* Action Buttons inside Model Spec Card */
.stApp:has(.av-settings-page-anchor) .st-key-settings-model-spec-box [data-testid="stHorizontalBlock"] {
    display: grid !important;
    grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
    gap: 12px !important;
    width: 100% !important;
    margin-top: 14px !important;
    margin-bottom: 12px !important;
}
.stApp:has(.av-settings-page-anchor) .st-key-settings-model-spec-box [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
    width: auto !important;
    min-width: 0 !important;
}
.stApp:has(.av-settings-page-anchor) .st-key-btn_run_model_diagnostics button {
    height: 44px !important;
    min-height: 44px !important;
    border-radius: 11px !important;
    font-size: 14px !important;
    font-weight: 600 !important;
    background: linear-gradient(135deg, #8754E5 0%, #7137C7 100%) !important;
    border: 1px solid rgba(177, 138, 244, 0.42) !important;
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    box-shadow: 0 3px 10px rgba(119, 53, 232, 0.24) !important;
}
.stApp:has(.av-settings-page-anchor) .st-key-btn_run_model_diagnostics button *,
.stApp:has(.av-settings-page-anchor) .st-key-btn_run_model_diagnostics button p {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}
.stApp:has(.av-settings-page-anchor) .st-key-btn_run_model_diagnostics button:hover {
    background: linear-gradient(135deg, #9560E8 0%, #7C44D4 100%) !important;
    border-color: #C4B5FD !important;
}

.stApp:not([data-theme="light"]):has(.av-settings-page-anchor) .st-key-btn_reinit_models button {
    height: 44px !important;
    min-height: 44px !important;
    border-radius: 11px !important;
    font-size: 14px !important;
    font-weight: 600 !important;
    background: #211B30 !important;
    border: 1px solid #443258 !important;
    color: #F5F0FF !important;
    -webkit-text-fill-color: #F5F0FF !important;
    box-shadow: none !important;
}
.stApp:not([data-theme="light"]):has(.av-settings-page-anchor) .st-key-btn_reinit_models button:hover {
    background: #2B2240 !important;
    border-color: #9560E8 !important;
}
.stApp[data-theme="light"]:has(.av-settings-page-anchor) .st-key-btn_reinit_models button {
    height: 44px !important;
    min-height: 44px !important;
    border-radius: 11px !important;
    font-size: 14px !important;
    font-weight: 600 !important;
    background: #FAF7FF !important;
    border: 1px solid #DFD2F7 !important;
    color: #3D2E63 !important;
    -webkit-text-fill-color: #3D2E63 !important;
    box-shadow: none !important;
}
.stApp[data-theme="light"]:has(.av-settings-page-anchor) .st-key-btn_reinit_models button:hover {
    background: #F2EAFC !important;
    border-color: #7735E8 !important;
    color: #4C1D95 !important;
    -webkit-text-fill-color: #4C1D95 !important;
}

/* Right Card: Compact Active Runtime Summary (About AI Model Preview match) */
.stApp:has(.av-settings-page-anchor) .settings-runtime-card {
    padding: 20px 22px !important;
    display: flex !important;
    flex-direction: column !important;
    justify-content: space-between !important;
    gap: 16px !important;
    flex: 1 1 auto !important;
    height: auto !important;
    min-height: 0 !important;
}
.stApp:has(.av-settings-page-anchor) .settings-runtime-top {
    display: flex !important;
    align-items: center !important;
    gap: 16px !important;
}
.stApp:has(.av-settings-page-anchor) .settings-runtime-face-wrap {
    width: 84px !important;
    height: 84px !important;
    border-radius: 14px !important;
    background: var(--sp-icon-bg) !important;
    border: 1px solid var(--sp-icon-border) !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    flex-shrink: 0 !important;
    padding: 6px !important;
    box-sizing: border-box !important;
}
.stApp:has(.av-settings-page-anchor) .settings-runtime-face-img {
    width: 100% !important;
    height: 100% !important;
    object-fit: contain !important;
    display: block !important;
}
.stApp:has(.av-settings-page-anchor) .settings-runtime-meta {
    display: flex !important;
    flex-direction: column !important;
    gap: 6px !important;
    min-width: 0 !important;
}
.stApp:has(.av-settings-page-anchor) .settings-runtime-eyebrow {
    font-size: 11px !important;
    font-weight: 700 !important;
    letter-spacing: 0.08em !important;
    color: var(--muted-text) !important;
}
.stApp:has(.av-settings-page-anchor) .settings-runtime-title-row {
    display: flex !important;
    flex-wrap: wrap !important;
    align-items: center !important;
    gap: 8px !important;
}
.stApp:has(.av-settings-page-anchor) .settings-runtime-name {
    font-size: 18px !important;
    font-weight: 750 !important;
    color: var(--primary-text) !important;
    line-height: 1.2 !important;
}
.stApp:has(.av-settings-page-anchor) .settings-version-pill {
    font-size: 11.5px !important;
    font-weight: 700 !important;
    padding: 2px 8px !important;
    border-radius: 6px !important;
    background: var(--sp-pill-bg) !important;
    border: 1px solid var(--sp-pill-border) !important;
    color: var(--sp-pill-text) !important;
}
.stApp:has(.av-settings-page-anchor) .settings-runtime-stats {
    display: flex !important;
    flex-direction: column !important;
    gap: 8px !important;
}
.stApp:has(.av-settings-page-anchor) .settings-runtime-stat {
    display: flex !important;
    align-items: center !important;
    justify-content: space-between !important;
    gap: 10px !important;
    padding: 9px 12px !important;
    border-radius: 10px !important;
    background: var(--dropzone-bg) !important;
    border: 1px solid var(--border-subtle) !important;
}
.stApp:has(.av-settings-page-anchor) .settings-runtime-stat-label {
    font-size: 12.5px !important;
    font-weight: 500 !important;
    color: var(--muted-text) !important;
}
.stApp:has(.av-settings-page-anchor) .settings-runtime-stat-val {
    font-size: 12.5px !important;
    font-weight: 700 !important;
    color: var(--primary-text) !important;
    text-align: right !important;
}
.stApp:has(.av-settings-page-anchor) .settings-runtime-note {
    margin: 0 !important;
    font-size: 12.5px !important;
    line-height: 1.45 !important;
    color: var(--muted-text) !important;
}

/* Developer Diagnostics Expander & Reinit Notice */
.stApp:has(.av-settings-page-anchor) .st-key-settings-card-model [data-testid="stExpander"] {
    border: none !important;
    background: transparent !important;
    margin-top: 2px !important;
}
.stApp:not([data-theme="light"]):has(.av-settings-page-anchor) .st-key-settings-card-model [data-testid="stExpander"] details {
    background: #211B30 !important;
    border: 1px solid #443258 !important;
    border-radius: 11px !important;
    overflow: hidden !important;
}
.stApp:not([data-theme="light"]):has(.av-settings-page-anchor) .st-key-settings-card-model [data-testid="stExpander"] details summary {
    background: #211B30 !important;
    color: #F5F0FF !important;
    font-size: 14px !important;
    font-weight: 600 !important;
    padding: 13px 16px !important;
}
.stApp:not([data-theme="light"]):has(.av-settings-page-anchor) .st-key-settings-card-model [data-testid="stExpander"] details > div[data-testid="stExpanderDetails"] {
    background: #1B1628 !important;
    border-top: 1px solid #352A46 !important;
    padding: 14px 16px !important;
}
.stApp:not([data-theme="light"]):has(.av-settings-page-anchor) .st-key-settings-card-model [data-testid="stExpander"] details > div[data-testid="stExpanderDetails"] p,
.stApp:not([data-theme="light"]):has(.av-settings-page-anchor) .st-key-settings-card-model [data-testid="stExpander"] details > div[data-testid="stExpanderDetails"] span {
    color: #CDC2DF !important;
}
.stApp:not([data-theme="light"]):has(.av-settings-page-anchor) .st-key-settings-card-model [data-testid="stExpander"] details > div[data-testid="stExpanderDetails"] strong {
    color: #F5F0FF !important;
}
.stApp:not([data-theme="light"]):has(.av-settings-page-anchor) .st-key-settings-card-model [data-testid="stExpander"] details > div[data-testid="stExpanderDetails"] code,
.stApp:not([data-theme="light"]):has(.av-settings-page-anchor) .st-key-settings-card-model [data-testid="stExpander"] details > div[data-testid="stExpanderDetails"] pre {
    background: #28203B !important;
    background-color: #28203B !important;
    color: #E2D4FA !important;
    border: 1px solid #443258 !important;
    border-radius: 6px !important;
}

.stApp[data-theme="light"]:has(.av-settings-page-anchor) .st-key-settings-card-model [data-testid="stExpander"] details {
    background: #F5F0FC !important;
    border: 1px solid #DFD2F7 !important;
    border-radius: 11px !important;
    overflow: hidden !important;
}
.stApp[data-theme="light"]:has(.av-settings-page-anchor) .st-key-settings-card-model [data-testid="stExpander"] details summary {
    background: #F5F0FC !important;
    color: #191331 !important;
    font-size: 14px !important;
    font-weight: 600 !important;
    padding: 13px 16px !important;
}
.stApp[data-theme="light"]:has(.av-settings-page-anchor) .st-key-settings-card-model [data-testid="stExpander"] details > div[data-testid="stExpanderDetails"] {
    background: #FAF7FF !important;
    border-top: 1px solid #E8DFF5 !important;
    padding: 14px 16px !important;
}
.stApp[data-theme="light"]:has(.av-settings-page-anchor) .st-key-settings-card-model [data-testid="stExpander"] details > div[data-testid="stExpanderDetails"] p,
.stApp[data-theme="light"]:has(.av-settings-page-anchor) .st-key-settings-card-model [data-testid="stExpander"] details > div[data-testid="stExpanderDetails"] span {
    color: #51476B !important;
}
.stApp[data-theme="light"]:has(.av-settings-page-anchor) .st-key-settings-card-model [data-testid="stExpander"] details > div[data-testid="stExpanderDetails"] strong {
    color: #191331 !important;
}
.stApp[data-theme="light"]:has(.av-settings-page-anchor) .st-key-settings-card-model [data-testid="stExpander"] details > div[data-testid="stExpanderDetails"] code,
.stApp[data-theme="light"]:has(.av-settings-page-anchor) .st-key-settings-card-model [data-testid="stExpander"] details > div[data-testid="stExpanderDetails"] pre {
    background: #EFE7FC !important;
    background-color: #EFE7FC !important;
    color: #5B21B6 !important;
    border: 1px solid #DFD2F7 !important;
    border-radius: 6px !important;
}

.stApp:not([data-theme="light"]):has(.av-settings-page-anchor) [data-testid="stAlert"] {
    background: #231C38 !important;
    border: 1px solid #4E3975 !important;
    border-radius: 12px !important;
    color: #EFE7FF !important;
    margin-bottom: 10px !important;
}
.stApp[data-theme="light"]:has(.av-settings-page-anchor) [data-testid="stAlert"] {
    background: #F3ECFE !important;
    border: 1px solid #DFD2F7 !important;
    border-radius: 12px !important;
    color: #3D2473 !important;
    margin-bottom: 10px !important;
}

/* Responsive Settings Tablet & Mobile */
@media (max-width: 960px) {
    .stApp:has(.st-key-page_root_settings .av-page-ready[data-route="settings"]) [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"],
    .stApp:has(.av-route-intent[data-target-route="settings"]):has(.st-key-page_root_settings .av-page-ready[data-route="settings"]) [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] {
        padding-inline: 16px !important;
    }
    .stApp:has(.st-key-page_root_settings .av-page-ready[data-route="settings"]) .stMainBlockContainer.block-container,
    .stApp:has(.st-key-page_root_settings .av-page-ready[data-route="settings"]) [data-testid="stMainBlockContainer"],
    .stApp:has(.st-key-page_root_settings .av-page-ready[data-route="settings"]) [data-testid="stAppViewContainer"] .block-container,
    .stApp:has(.av-route-intent[data-target-route="settings"]):has(.st-key-page_root_settings .av-page-ready[data-route="settings"]) .stMainBlockContainer.block-container,
    .stApp:has(.av-route-intent[data-target-route="settings"]):has(.st-key-page_root_settings .av-page-ready[data-route="settings"]) [data-testid="stMainBlockContainer"],
    .stApp:has(.av-route-intent[data-target-route="settings"]):has(.st-key-page_root_settings .av-page-ready[data-route="settings"]) [data-testid="stAppViewContainer"] .block-container {
        padding: 44px 0 24px !important;
    }
    .stApp:has(.av-settings-page-anchor) .st-key-settings-card-model [data-testid="stHorizontalBlock"]:has(.st-key-settings-model-spec-box) {
        grid-template-columns: minmax(0, 1fr) !important;
    }
    .stApp:has(.av-settings-page-anchor) :is(.st-key-settings-model-spec-box, .st-key-settings-model-summary-box, .settings-runtime-card) {
        min-height: 0 !important;
        height: auto !important;
        flex: 0 0 auto !important;
    }
}
@media (max-width: 640px) {
    .stApp:has(.av-settings-page-anchor) .settings-hero-banner {
        grid-template-columns: minmax(0, 1fr) !important;
        padding: 18px 20px !important;
    }
    .stApp:has(.av-settings-page-anchor) .settings-hero-art {
        display: none !important;
    }
    .stApp:has(.av-settings-page-anchor) .st-key-settings-card-appearance [data-testid="stHorizontalBlock"],
    .stApp:has(.av-settings-page-anchor) .st-key-settings-model-spec-box [data-testid="stHorizontalBlock"] {
        grid-template-columns: minmax(0, 1fr) !important;
        gap: 12px !important;
    }
    .stApp:has(.av-settings-page-anchor) .st-key-theme_light button,
    .stApp:has(.av-settings-page-anchor) .st-key-theme_dark button {
        min-height: 156px !important;
        padding: 102px 94px 14px 16px !important;
    }
    .stApp:has(.av-settings-page-anchor) .st-key-settings-privacy-box {
        padding: 6px 16px !important;
    }
    .stApp:has(.av-settings-page-anchor) .st-key-settings-model-spec-box {
        padding: 12px 16px 16px !important;
    }
    .stApp:has(.av-settings-page-anchor) .st-key-settings-model-spec-box .settings-model-row {
        grid-template-columns: minmax(0, 1fr) !important;
        gap: 4px !important;
    }
    .stApp:has(.av-settings-page-anchor) .settings-model-value {
        text-align: left !important;
        justify-content: flex-start !important;
    }
}
</style>
"""

SETTINGS_PAGE_CSS = (
    _SETTINGS_PAGE_CSS_TEMPLATE
    .replace("__SETTINGS_WAVES_DARK__", _SETTINGS_SVG_ASSETS["waves_dark"])
    .replace("__SETTINGS_WAVES_LIGHT__", _SETTINGS_SVG_ASSETS["waves_light"])
    .replace("__SETTINGS_PREVIEW_LIGHT__", _SETTINGS_SVG_ASSETS["preview_light"])
    .replace("__SETTINGS_PREVIEW_DARK__", _SETTINGS_SVG_ASSETS["preview_dark"])
)


def _chart_colors():
    if st.session_state.get("theme_preference", "Dark") == "Dark":
        return "transparent", "#E2E8F0", "rgba(148, 163, 184, 0.16)"
    return "transparent", "#1E293B", "rgba(15, 23, 42, 0.10)"


def render_bar_chart(data):
    """Render a compact bar chart with transparent canvas and violet accent."""
    _ensure_pandas()
    _ensure_altair()
    background, foreground, grid = _chart_colors()
    if isinstance(data, pd.Series):
        series = data.copy()
        frame = pd.DataFrame({"category": series.index.map(str), "value": series.to_numpy()})
    else:
        frame = data.copy()
        numeric_columns = list(frame.select_dtypes(include="number").columns)
        if not numeric_columns:
            return
        value_column = numeric_columns[0]
        frame = pd.DataFrame({"category": frame.index.map(str), "value": frame[value_column].to_numpy()})
    upper_val = max(1.0, float(frame["value"].max() or 0) * 1.15)
    chart = (
        alt.Chart(frame)
        .mark_bar(color="#8B5CF6", cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
        .encode(
            x=alt.X(
                "category:N",
                sort=None,
                title=None,
                axis=alt.Axis(labelColor=foreground, labelAngle=0, labelLimit=180, domainColor=grid, tickColor=grid),
            ),
            y=alt.Y(
                "value:Q",
                title="Faces",
                scale=alt.Scale(domain=[0, upper_val]),
                axis=alt.Axis(
                    labelColor=foreground,
                    titleColor=foreground,
                    gridColor=grid,
                    domainColor=grid,
                    tickColor=grid,
                    tickMinStep=1,
                    format="d",
                ),
            ),
            tooltip=[
                alt.Tooltip("category:N", title="Category"),
                alt.Tooltip("value:Q", title="Count", format="d"),
            ],
        )
        .properties(height=260, background=background)
        .configure_view(fill=background, stroke="transparent")
        .configure_axis(labelFontSize=12, titleFontSize=12)
    )
    st.altair_chart(chart, width="stretch", theme=None)


def render_emotion_probability_chart_html(probabilities: dict[str, float]) -> str:
    """Render a clean, responsive HTML/CSS bar chart for the 7 emotion classes matching reference UI."""
    normalized: dict[str, float] = {}
    for key, val in probabilities.items():
        v = float(val)
        if v > 1.0:
            v /= 100.0
        normalized[str(key).lower()] = v

    # Sort descending by probability
    sorted_probs = sorted(normalized.items(), key=lambda item: item[1], reverse=True)
    max_val = max(normalized.values()) if normalized else 0.4

    if max_val <= 0.4:
        y_max = 0.4
        ticks = [0.4, 0.3, 0.2, 0.1, 0.0]
    elif max_val <= 0.6:
        y_max = 0.6
        ticks = [0.6, 0.45, 0.3, 0.15, 0.0]
    elif max_val <= 0.8:
        y_max = 0.8
        ticks = [0.8, 0.6, 0.4, 0.2, 0.0]
    else:
        y_max = 1.0
        ticks = [1.0, 0.75, 0.5, 0.25, 0.0]

    grid_rows = []
    for tick in ticks:
        grid_rows.append(
            f'<div class="chart-grid-line-row">'
            f'<span class="chart-y-tick">{tick:.1f}</span>'
            f'<div class="chart-grid-line"></div>'
            f'</div>'
        )
    grid_lines_html = "".join(grid_rows)

    bar_cols = []
    for emotion_name, prob in sorted_probs:
        height_pct = min(100.0, max(2.5, (prob / y_max) * 100.0))
        pct_label = f"{prob * 100.0:.1f}%"
        bar_cols.append(
            f'<div class="chart-bar-column">'
            f'<span class="chart-bar-value">{pct_label}</span>'
            f'<div class="chart-bar-fill" style="height: {height_pct:.1f}%;"></div>'
            f'<span class="chart-bar-label">{emotion_name}</span>'
            f'</div>'
        )
    bars_html = "".join(bar_cols)

    return (
        f'<div class="emotion-custom-chart-container">'
        f'<div class="chart-grid-overlay">{grid_lines_html}</div>'
        f'<div class="chart-bars-container">{bars_html}</div>'
        f'</div>'
    )


def render_distribution_chart(data, preferred_order, show_empty_bins=False):
    """Render Group Analysis counts with transparent bg, violet bars, and integer Y ticks."""
    _ensure_pandas()
    _ensure_altair()
    background, foreground, grid = _chart_colors()
    is_light = st.session_state.get("theme_preference", "Dark") == "Light"
    counts = {str(category): int(value) for category, value in data.items()}
    categories = [c for c in preferred_order if c in counts] + sorted(set(counts) - set(preferred_order))
    if not categories:
        categories = list(preferred_order)
    frame = pd.DataFrame({
        "category": categories,
        "value": [counts.get(category, 0) for category in categories],
    })
    max_val = int(frame["value"].max() or 0)
    upper_bound = max(2, max_val + 1)
    bar_color = "#6D28D9" if is_light else "#8B5CF6"
    lbl_size = 12
    x_axis = alt.X(
        "category:N", sort=categories, title=None,
        axis=alt.Axis(
            labelAngle=0, labelColor=foreground, labelFontSize=lbl_size,
            labelFontWeight=400,
            labelLimit=140, domainColor=grid, tickColor=grid,
        ),
    )
    y_axis = alt.Y(
        "value:Q", title="Faces", scale=alt.Scale(domain=[0, upper_bound], nice=False),
        axis=alt.Axis(
            labelColor=foreground, titleColor=foreground, labelFontSize=lbl_size,
            titleFontSize=lbl_size,
            gridColor=grid, domainColor=grid, tickColor=grid,
            tickMinStep=1, format="d",
        ),
    )
    mark_kwargs = {"color": bar_color, "cornerRadiusTopLeft": 6, "cornerRadiusTopRight": 6}
    bars = alt.Chart(frame).mark_bar(**mark_kwargs).encode(
        x=x_axis,
        y=y_axis,
        tooltip=[alt.Tooltip("category:N", title="Category"),
                 alt.Tooltip("value:Q", title="Faces", format="d")],
    )
    labels = alt.Chart(frame).mark_text(
        align="center", baseline="bottom", dy=-6, color=foreground,
        fontSize=13, fontWeight="bold",
    ).encode(
        x=x_axis,
        y=y_axis,
        text=alt.Text("value:Q", format="d"),
    )
    chart = (
        alt.layer(bars, labels)
        .properties(height=330, background=background)
        .configure_view(fill=background, stroke="transparent")
        .configure_axis(labelFontSize=lbl_size, titleFontSize=lbl_size)
    )
    st.altair_chart(chart, width="stretch", theme=None)


def render_line_chart(data):
    """Render time-series data with readable axes and integer ticks in both app themes."""
    _ensure_pandas()
    _ensure_altair()
    background, foreground, grid = _chart_colors()
    frame = data.copy().reset_index()
    x_field = frame.columns[0]
    frame[x_field] = frame[x_field].astype(str)
    melted = frame.melt(id_vars=[x_field], var_name="series", value_name="value")
    order = frame[x_field].drop_duplicates().tolist()
    palette = ["#8b5cf6", "#22d3ee", "#f59e0b", "#34d399", "#fb7185", "#60a5fa"]
    chart = (
        alt.Chart(melted)
        .mark_line(point=True, strokeWidth=3)
        .encode(
            x=alt.X(f"{x_field}:O", sort=order, title=None, axis=alt.Axis(labelColor=foreground, labelAngle=-25, domainColor=grid, tickColor=grid)),
            y=alt.Y("value:Q", title="Count", axis=alt.Axis(labelColor=foreground, titleColor=foreground, gridColor=grid, domainColor=grid, tickColor=grid, tickMinStep=1, format="d")),
            color=alt.Color("series:N", scale=alt.Scale(range=palette), legend=alt.Legend(labelColor=foreground, titleColor=foreground)),
            tooltip=[alt.Tooltip(f"{x_field}:O", title="Date"), alt.Tooltip("series:N", title="Series"), alt.Tooltip("value:Q", title="Count", format="d")],
        )
        .properties(height=280, background=background)
        .configure_view(fill=background, stroke="transparent")
        .configure_axis(labelFontSize=12, titleFontSize=12)
    )
    st.altair_chart(chart, width="stretch", theme=None)


# ============================================================
# AGE GROUP
# ============================================================

def get_age_group(age):

    age = int(round(age))

    if age < 10:
        return "0-9"

    elif age < 20:
        return "10-19"

    elif age < 30:
        return "20-29"

    elif age < 40:
        return "30-39"

    elif age < 50:
        return "40-49"

    elif age < 60:
        return "50-59"

    elif age < 70:
        return "60-69"

    elif age < 80:
        return "70-79"

    elif age < 90:
        return "80-89"

    elif age < 100:
        return "90-99"

    elif age < 110:
        return "100-109"

    else:
        return "110-116"


# ============================================================
# MODEL LOADING
# ============================================================

def _record_runtime_model_error(model_id: str, exc: BaseException, *, expected_file: Path | None = None) -> tuple[str, str]:
    """Classify and persist latest model/detector error in session state without poisoning cache_resource."""
    from services.model_diagnostics import classify_exception

    status, detail = classify_exception(exc, expected_file=expected_file)
    if model_id == "expression_v1":
        detail = "Facial expression estimation is temporarily unavailable."
    try:
        errs = st.session_state.setdefault("_model_runtime_errors", {})
        errs[model_id] = {"status": status, "detail": detail}
    except Exception:
        pass
    return status, detail


def _clear_runtime_model_error(model_id: str) -> None:
    try:
        errs = st.session_state.get("_model_runtime_errors")
        if isinstance(errs, dict):
            errs.pop(model_id, None)
    except Exception:
        pass


def _clear_all_streamlit_model_caches(*, only_if_errored: bool = False) -> None:
    """Clear Streamlit resource caches for failed (or all) models and reset diagnostic flags."""
    errs = {}
    try:
        errs = dict(st.session_state.get("_model_runtime_errors") or {})
    except Exception:
        errs = {}
    if only_if_errored and not errs:
        return
    for fn in (_load_model_cached, _load_clientscan_model_cached, _load_group_face_detector_cached):
        try:
            fn.clear()
        except Exception as exc:
            LOGGER.warning("streamlit_cache_clear_failed error_type=%s", type(exc).__name__)
    try:
        from services.model_diagnostics import clear_all_runtime_model_caches

        _cached_emotion_predictor_inner.clear()
        clear_all_runtime_model_caches()
        st.session_state.pop("_model_runtime_errors", None)
        st.session_state.pop("_model_diag_report", None)
    except Exception as exc:
        LOGGER.warning("runtime_model_cache_clear_failed error_type=%s", type(exc).__name__)


@st.cache_resource(show_spinner="Loading the AI model for your first analysis…")
def _load_model_cached():
    from services.face_pipeline import get_cached_gra_net_engine

    return get_cached_gra_net_engine(BASE_DIR, MODEL_REGISTRY)


def load_model():
    try:
        model = _load_model_cached()
        _clear_runtime_model_error("gra_net_compact")
        return model
    except Exception as e:
        LOGGER.error("gra_model_load_failed error_type=%s", type(e).__name__, exc_info=True)
        _record_runtime_model_error("gra_net_compact", e, expected_file=resolve_model_path(BASE_DIR, MODEL_REGISTRY["models"]["gra_net_compact"]))
        try:
            _load_model_cached.clear()
        except Exception:
            pass
        return None


load_model.clear = _load_model_cached.clear


@st.cache_resource(show_spinner="Loading local AgeVision AI ONNX model on first analysis…")
def _load_clientscan_model_cached():
    from services.face_pipeline import get_cached_agevision_engine

    return get_cached_agevision_engine(BASE_DIR, MODEL_REGISTRY)


def load_clientscan_model():
    try:
        engine = _load_clientscan_model_cached()
        _clear_runtime_model_error("agevision_onnx")
        return engine
    except Exception as exc:
        LOGGER.error("agevision_model_load_failed error_type=%s", type(exc).__name__, exc_info=True)
        expected = resolve_model_path(BASE_DIR, MODEL_REGISTRY["models"]["agevision_onnx"])
        _status, detail = _record_runtime_model_error("agevision_onnx", exc, expected_file=expected)
        try:
            _load_clientscan_model_cached.clear()
        except Exception:
            pass
        if isinstance(exc, RuntimeError) and "weights" in str(exc).lower():
            raise
        raise RuntimeError("AgeVision AI could not be initialized. Open Settings → Model to check runtime status.") from exc


load_clientscan_model.clear = _load_clientscan_model_cached.clear


# ============================================================
# FACE DETECTOR
# ============================================================

@st.cache_resource
def load_face_detector():

    cascade_path = (
        cv2.data.haarcascades
        + "haarcascade_frontalface_default.xml"
    )

    detector = cv2.CascadeClassifier(
        cascade_path
    )

    return detector


MAX_DETECT_DIMENSION = MAX_DETECT_SIDE


# YuNet detector used only by Group Analysis. The existing detector remains
# available to Image Analysis without changing the prediction pipeline.
@st.cache_resource
def _load_group_face_detector_cached():
    from services.face_pipeline import get_cached_detector

    return get_cached_detector(BASE_DIR, MODEL_REGISTRY)


def load_group_face_detector():
    try:
        detector = _load_group_face_detector_cached()
        if detector is None:
            raise FileNotFoundError("YuNet face detector returned None.")
        _clear_runtime_model_error("yunet")
        return detector
    except Exception as exc:
        LOGGER.warning("yunet_detector_load_failed error_type=%s", type(exc).__name__, exc_info=True)
        _record_runtime_model_error("yunet", exc, expected_file=resolve_model_path(BASE_DIR, MODEL_REGISTRY["models"]["yunet"]))
        try:
            _load_group_face_detector_cached.clear()
        except Exception:
            pass
        return None


load_group_face_detector.clear = _load_group_face_detector_cached.clear


def detect_group_faces(image):
    """Detect image faces via the shared canonical YuNet detector."""
    from services.face_pipeline import detect_faces_shared

    detector = load_group_face_detector()
    if detector is None:
        return detect_faces(image)
    return detect_faces_shared(
        image,
        detector=detector,
        max_detect_side=MAX_DETECT_DIMENSION,
        root=BASE_DIR,
        registry=MODEL_REGISTRY,
    )

# ============================================================
# FACE DETECTION
# ============================================================

def detect_faces(image):
    """
    Group-friendly face detection.

    Uses multiple Haar detection passes so that smaller faces
    in group photographs are not missed.
    """

    face_cascade = load_face_detector()
    img = np.array(image.convert("RGB"))
    original_height, original_width = img.shape[:2]

    # Limit very large uploads before the three Haar passes; scale boxes back
    # to source coordinates below so prediction crops remain full resolution.
    detection_scale = min(1.0, 1600.0 / max(original_width, original_height))
    if detection_scale < 1.0:
        img = cv2.resize(
            img,
            (int(round(original_width * detection_scale)), int(round(original_height * detection_scale))),
            interpolation=cv2.INTER_AREA
        )

    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    height, width = gray.shape

    # --------------------------------------------------------
    # Prepare multiple versions of the image
    # --------------------------------------------------------

    gray_equalized = cv2.equalizeHist(gray)

    # Slightly enlarged image helps detect smaller faces
    scale_up = 1.5
    enlarged = cv2.resize(
        gray_equalized,
        None,
        fx=scale_up,
        fy=scale_up,
        interpolation=cv2.INTER_CUBIC
    )

    all_faces = []

    # --------------------------------------------------------
    # Detection PASS 1 - normal image
    # --------------------------------------------------------

    faces1 = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.08,
        minNeighbors=5,
        minSize=(35, 35)
    )

    if faces1 is not None:
        for x, y, w, h in faces1:
            all_faces.append((int(x), int(y), int(w), int(h)))

    # --------------------------------------------------------
    # Detection PASS 2 - equalized image
    # --------------------------------------------------------

    faces2 = face_cascade.detectMultiScale(
        gray_equalized,
        scaleFactor=1.08,
        minNeighbors=4,
        minSize=(30, 30)
    )

    if faces2 is not None:
        for x, y, w, h in faces2:
            all_faces.append((int(x), int(y), int(w), int(h)))

    # --------------------------------------------------------
    # Detection PASS 3 - enlarged image
    # --------------------------------------------------------

    faces3 = face_cascade.detectMultiScale(
        enlarged,
        scaleFactor=1.08,
        minNeighbors=4,
        minSize=(30, 30)
    )

    if faces3 is not None:
        for x, y, w, h in faces3:
            x = int(x / scale_up)
            y = int(y / scale_up)
            w = int(w / scale_up)
            h = int(h / scale_up)
            all_faces.append((x, y, w, h))

    # --------------------------------------------------------
    # If nothing detected
    # --------------------------------------------------------

    if not all_faces:
        return []

    # Restore source-image coordinates for crop extraction and annotations.
    if detection_scale < 1.0:
        inverse_scale = 1.0 / detection_scale
        all_faces = [
            (int(round(x * inverse_scale)), int(round(y * inverse_scale)),
             int(round(w * inverse_scale)), int(round(h * inverse_scale)))
            for x, y, w, h in all_faces
        ]
        width, height = original_width, original_height

    # --------------------------------------------------------
    # Basic filtering
    # --------------------------------------------------------

    filtered = []
    image_area = width * height

    for x, y, w, h in all_faces:
        if w <= 0 or h <= 0:
            continue

        # Smaller faces are allowed for group photographs
        if w < 28 or h < 28:
            continue

        ratio = w / float(h)
        if ratio < 0.55 or ratio > 1.80:
            continue

        area = w * h
        area_ratio = area / float(image_area)
        if area_ratio < 0.0008:
            continue

        x = max(0, x)
        y = max(0, y)
        w = min(w, width - x)
        h = min(h, height - y)

        if w <= 0 or h <= 0:
            continue

        filtered.append((x, y, w, h))

    # --------------------------------------------------------
    # Remove overlapping duplicates
    # --------------------------------------------------------

    filtered = remove_duplicate_faces(filtered, threshold=0.35)

    # --------------------------------------------------------
    # Sort faces: top-to-bottom, then left-to-right
    # --------------------------------------------------------

    filtered.sort(key=lambda b: (b[1], b[0]))

    return filtered


# ============================================================
# REMOVE DUPLICATES
# ============================================================

def calculate_iou(box1, box2):

    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2

    left = max(
        x1,
        x2
    )

    top = max(
        y1,
        y2
    )

    right = min(
        x1 + w1,
        x2 + w2
    )

    bottom = min(
        y1 + h1,
        y2 + h2
    )

    inter_w = max(
        0,
        right - left
    )

    inter_h = max(
        0,
        bottom - top
    )

    intersection = (
        inter_w * inter_h
    )

    area1 = w1 * h1
    area2 = w2 * h2

    union = (
        area1
        + area2
        - intersection
    )

    if union <= 0:
        return 0

    return (
        intersection
        / float(union)
    )


def remove_duplicate_faces(
    faces,
    threshold=0.30
):

    if len(faces) <= 1:
        return faces

    # Largest first
    faces = sorted(
        faces,
        key=lambda b: b[2] * b[3],
        reverse=True
    )

    keep = []

    for face in faces:

        duplicate = False

        for existing in keep:

            if calculate_iou(
                face,
                existing
            ) > threshold:

                duplicate = True
                break

        if not duplicate:

            keep.append(
                face
            )

    return keep


# ============================================================
# CROP FACE
# ============================================================

def crop_with_padding(
    image,
    box,
    padding=0.20
):

    x, y, w, h = box

    image_width, image_height = (
        image.size
    )

    pad_x = int(
        w * padding
    )

    pad_y = int(
        h * padding
    )

    x1 = max(
        0,
        x - pad_x
    )

    y1 = max(
        0,
        y - pad_y
    )

    x2 = min(
        image_width,
        x + w + pad_x
    )

    y2 = min(
        image_height,
        y + h + pad_y
    )

    return image.crop(
        (
            x1,
            y1,
            x2,
            y2
        )
    )


# ============================================================
# PREPROCESS FACE
# ============================================================

def preprocess_face(face_image, size=(32, 32)):

    if face_image.mode != "RGB":
        face_image = face_image.convert("RGB")

    face_image = face_image.resize(size)

    arr = np.asarray(
        face_image,
        dtype=np.float32
    )

    arr = arr / 255.0

    arr = np.expand_dims(
        arr,
        axis=0
    )

    return arr


# ============================================================
# MODEL PREDICTION
# ============================================================

GENDER_FEMALE_THRESHOLD = 0.32


def confidence_band_label(score) -> tuple[str, float]:
    """Return display-only qualitative band and capped percentage (max 98.0%)."""
    val = float(score)
    band = "High" if val >= 85.0 else ("Medium" if val >= 60.0 else "Low")
    return band, min(98.0, max(0.0, val))


def format_confidence_display(score) -> str:
    """Display-only confidence string; never alters raw model/DB/CSV values."""
    if score is None:
        return "Not provided"
    band, capped = confidence_band_label(score)
    return f"{band} ({capped:.0f}%)"


def format_age_range_display(age) -> str:
    """Display-only age estimate as +/-3 yr MAE band alongside point estimate."""
    center = int(round(float(age)))
    low = max(0, center - 3)
    high = min(116, center + 3)
    return f"{low}–{high} years (est. {center})"


def format_age_short_range(age) -> str:
    center = int(round(float(age)))
    return f"{max(0, center - 3)}–{min(116, center + 3)} yrs"


def age_confidence_text(prediction):
    value = prediction.get("age_confidence")
    if value is None:
        return "Not provided by this model"
    band, capped = confidence_band_label(value)
    return f"{band} ({capped:.0f}% · ±5 yr window)"


def gender_confidence_text(prediction):
    value = prediction.get("gender_confidence")
    if value is None:
        return "Not provided"
    return format_confidence_display(value)


def _format_local_timestamp(ts_value) -> str:
    """Format an ISO/UTC timestamp into user-local readable format ('26 Nov 2026, 12:30 AM')."""
    _ensure_pandas()
    if ts_value is None or (isinstance(ts_value, float) and pd.isna(ts_value)):
        return "—"
    try:
        dt = pd.to_datetime(ts_value, utc=True, errors="coerce")
        if pd.isna(dt):
            return str(ts_value)
        local_tz = datetime.now().astimezone().tzinfo
        local_dt = dt.to_pydatetime().astimezone(local_tz)
        return local_dt.strftime("%d %b %Y, %#I:%M %p") if os.name == "nt" else local_dt.strftime("%d %b %Y, %-I:%M %p")
    except Exception:
        return str(ts_value)


def _render_light_history_table(frame) -> None:
    """Render readable HTML table in Light Theme so Glide dark canvas does not bleed through."""
    import html as _html_mod
    import pandas as _pd
    if frame is None or frame.empty:
        return
    headers = "".join(f"<th>{_html_mod.escape(str(col))}</th>" for col in frame.columns)
    rows_html = []
    for _, rec in frame.iterrows():
        cells = "".join(
            f"<td>{_html_mod.escape('—' if _pd.isna(rec[col]) else str(rec[col]))}</td>"
            for col in frame.columns
        )
        rows_html.append(f"<tr>{cells}</tr>")
    st.markdown(
        f'<div class="av-history-table-wrap"><div class="av-history-table-scroll"><table class="av-history-table"><thead><tr>{headers}</tr></thead><tbody>{"".join(rows_html)}</tbody></table></div></div>',
        unsafe_allow_html=True,
    )


@st.dialog("Delete All History")
def _confirm_delete_all_history_dialog():
    """Light-theme modal confirmation dialog preserving delete-all safety checkbox & keys."""
    st.write("Are you sure you want to permanently delete all of your saved prediction history?")
    confirm_delete = st.checkbox(
        "I understand this permanently deletes all my saved prediction history.",
        key="delete_history_all_confirm",
    )
    if st.button(
        "Delete all my history",
        type="secondary",
        disabled=not confirm_delete,
        width="stretch",
        key="delete_history_all",
    ):
        try:
            delete_user_history()
            st.success("Your saved history was deleted.")
            st.rerun()
        except Exception:
            st.error("History could not be deleted. Please try again later.")


def _apply_history_filters() -> None:
    """Commit staged History filter values into active filter state."""
    raw_dates = st.session_state.get("history_date_range", ())
    if isinstance(raw_dates, (list, tuple)):
        dates_tuple = tuple(raw_dates)
    elif raw_dates:
        dates_tuple = (raw_dates, raw_dates)
    else:
        dates_tuple = ()
    if len(dates_tuple) == 1:
        dates_tuple = (dates_tuple[0], dates_tuple[0])
    st.session_state["history_applied_filters"] = {
        "search": str(st.session_state.get("history_search_text", "") or ""),
        "gender": st.session_state.get("history_gender_filter", "All"),
        "age_range": tuple(st.session_state.get("history_age_range", (0, 100))),
        "expression": st.session_state.get("history_expression_filter", "All"),
        "dates": dates_tuple,
    }
    st.session_state["history_page"] = 1
    st.session_state.pop("_history_pending_delete_target", None)


def _reset_history_filters(default_dates) -> None:
    """Restore History filter controls and active filters to defaults and reset to page 1."""
    st.session_state["history_date_range"] = tuple(default_dates)
    st.session_state["history_search_text"] = ""
    st.session_state["history_gender_filter"] = "All"
    st.session_state["history_age_range"] = (0, 100)
    st.session_state["history_expression_filter"] = "All"
    st.session_state["history_applied_filters"] = {
        "search": "",
        "gender": "All",
        "age_range": (0, 100),
        "expression": "All",
        "dates": tuple(default_dates),
    }
    st.session_state["history_page"] = 1
    st.session_state.pop("_history_pending_delete_target", None)


def _step_history_page(delta: int, page_count: int) -> None:
    """Move History pagination backward or forward within [1, page_count]."""
    cur = int(st.session_state.get("history_page", 1))
    st.session_state["history_page"] = max(1, min(int(page_count), cur + int(delta)))
    st.session_state.pop("_history_pending_delete_target", None)


def classify_gender_probabilities(probabilities):
    """Use the validation-selected threshold for the female output class."""
    values = np.asarray(probabilities, dtype=np.float32).reshape(-1)
    if values.size == 0:
        return 0
    if values.size < 2 or not np.all(np.isfinite(values[:2])):
        return int(np.argmax(np.nan_to_num(values)))
    # UTKFace label 0 is male and label 1 is female.
    return 1 if float(values[1]) >= GENDER_FEMALE_THRESHOLD else 0

def predict_clientscan_face(face_image, source_image=None, bbox=None):
    """Use AgeVision AI's documented 224px ImageNet and CORAL inference contract."""
    session, input_name = load_clientscan_model()
    if source_image is not None and bbox is not None:
        face_image = crop_with_padding(source_image, bbox, padding=0.10)
    rgb_img = face_image if face_image.mode == "RGB" else face_image.convert("RGB")
    rgb = np.asarray(rgb_img, dtype=np.uint8)
    if rgb.size == 0:
        raise ValueError("The detected face crop is empty.")
    resized = rgb_img.resize((224, 224), Image.Resampling.BICUBIC)
    pixels = np.asarray(resized, dtype=np.float32) / 255.0
    mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
    tensor = np.ascontiguousarray(((pixels - mean) / std).transpose(2, 0, 1)[None, ...])
    age_logits, gender_logits = session.run(None, {input_name: tensor})
    age_logits = np.asarray(age_logits, dtype=np.float32).reshape(1, -1)
    gender_logits = np.asarray(gender_logits, dtype=np.float32).reshape(1, -1)
    if age_logits.shape[1] != 100 or gender_logits.shape[1] != 2:
        raise ValueError("AgeVision AI returned unexpected prediction dimensions.")
    age_probabilities = 1.0 / (1.0 + np.exp(-np.clip(age_logits[0], -88.0, 88.0)))
    estimated_age = float(np.clip(age_probabilities.sum(), 0.0, 100.0))

    # Convert the model's cumulative CORAL probabilities into an age distribution.
    # Report the probability mass within +/- 5 years of the displayed estimate.
    # This is model-derived confidence, not an independently calibrated score.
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
    shifted = gender_logits[0] - float(np.max(gender_logits[0]))
    gender_probabilities = np.exp(shifted)
    gender_probabilities /= max(float(gender_probabilities.sum()), 1e-12)
    gender_index = int(np.argmax(gender_probabilities))  # 0=female, 1=male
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


def predict_face(face_image, show_errors=True, backend="gra_net", source_image=None, bbox=None):

    if backend == "clientscan":
        try:
            return predict_clientscan_face(face_image, source_image=source_image, bbox=bbox)
        except Exception as exc:
            LOGGER.error("agevision_inference_failed error_type=%s", type(exc).__name__)
            if show_errors:
                st.error("AgeVision AI could not produce a result. Check the local model status in Settings.")
                return None
            raise

    # Load TensorFlow only when a prediction is requested. This lets the login
    # and dashboard render immediately instead of blocking app startup.
    model = load_model()
    if model is None:
        if show_errors:
            st.error("The local age/gender model could not be loaded. Check the Model section in Settings.")
            return None
        raise RuntimeError("The local GRA_Net model could not be loaded. Check the Model section in Settings.")

    try:

        # ====================================================
        # PREPROCESS
        # ====================================================

        input_shape = getattr(model, "input_shape", (None, 32, 32, 3))
        if isinstance(input_shape, list):
            input_shape = input_shape[0]
        model_size = tuple(int(value) for value in input_shape[1:3])
        x = preprocess_face(face_image, size=model_size)

        outputs = model.predict(
            x,
            verbose=0
        )

        if len(outputs) < 3:
            if show_errors:
                return None
            raise RuntimeError("The local GRA_Net model returned incomplete outputs.")

        # ====================================================
        # OUTPUT 0 = GENDER
        # ====================================================

        gender_probs = np.asarray(
            outputs[0][0],
            dtype=np.float32
        ).flatten()

        # Make sure probabilities are valid
        gender_probs = np.nan_to_num(
            gender_probs,
            nan=0.0,
            posinf=0.0,
            neginf=0.0
        )

        gender_index = classify_gender_probabilities(gender_probs)

        gender_confidence = (
            float(
                gender_probs[gender_index]
            ) * 100.0
        )

        # IMPORTANT:
        # Model output:
        # index 0 = Male
        # index 1 = Female

        if gender_index == 0:
            gender = "Male"
        else:
            gender = "Female"

        # Low confidence should not be presented
        # as a strong prediction.
        if gender_confidence < 55:
            gender_status = "Uncertain"
        else:
            gender_status = gender

        # ====================================================
        # OUTPUT 1 = AGE CLASSIFICATION
        # ====================================================

        age_class_probs = np.asarray(
            outputs[1][0],
            dtype=np.float32
        ).flatten()

        age_class_probs = np.nan_to_num(
            age_class_probs,
            nan=0.0,
            posinf=0.0,
            neginf=0.0
        )

        age_class_index = int(
            np.argmax(age_class_probs)
        )

        age_confidence = (
            float(
                age_class_probs[
                    age_class_index
                ]
            ) * 100.0
        )

        # The class represents decades:
        #
        # 0 = 0-9
        # 1 = 10-19
        # 2 = 20-29
        # 3 = 30-39
        # ...
        # 9 = 90-99

        class_low = age_class_index * 10
        class_high = (
            class_low + 9
        )

        # ====================================================
        # OUTPUT 2 = AGE REGRESSION
        # ====================================================

        regression_value = float(
            np.asarray(
                outputs[2]
            ).reshape(-1)[0]
        )

        regression_value = float(
            np.nan_to_num(
                regression_value,
                nan=25.0,
                posinf=116.0,
                neginf=0.0
            )
        )

        paper_age_head = "age_remainder" in getattr(model, "output_names", [])
        research_age_head = getattr(model, "name", "") == "ResearchAgeGenderMobileNetV3"

        if paper_age_head:
            # Paper protocol: output 2 is a normalized 0-1 remainder within
            # the selected decade, so decode it back to 0-9 before combining
            # it with the age-class prediction.
            remainder = float(np.clip(regression_value * 9.0, 0.0, 9.0))
            estimated_age = float(np.clip(class_low + remainder, 0.0, 116.0))
            regression_inside_class = True
        elif research_age_head:
            # The optional MobileNetV3 research candidate trains the direct
            # age head on a stable 0-1 target and decodes it here.
            estimated_age = float(np.clip(regression_value * 116.0, 0.0, 116.0))
            regression_inside_class = class_low <= estimated_age <= class_high
        else:
            # Existing production models expose a direct age-regression head.
            regression_value = float(np.clip(regression_value, 0, 116))
            estimated_age = regression_value
            regression_inside_class = class_low <= estimated_age <= class_high

        # ====================================================
        # AGE ESTIMATION
        # ====================================================
        #
        # Use the regression output directly.
        #
        # DO NOT do:
        #
        # decade * 10 + 9
        #
        # That was causing:
        #
        # 34 -> 29
        # 51 -> 69
        # 23 -> 29
        #
        # The regression output itself is the exact-age
        # estimate.
        # ====================================================

        # ====================================================
        # SANITY CHECK BETWEEN CLASSIFICATION AND REGRESSION
        # ====================================================
        #
        # If regression and classification strongly disagree,
        # don't silently invent an age.
        #
        # Example:
        #
        # classification = 20-29
        # regression = 28
        #
        # -> perfectly consistent
        #
        # classification = 20-29
        # regression = 67
        #
        # -> inconsistent
        #
        # In inconsistent cases we report the regression
        # result but reduce the age confidence.
        # ====================================================

        if regression_inside_class:

            final_age_confidence = age_confidence

        else:

            # The two age heads disagree.
            # Reduce confidence rather than changing
            # the actual regression prediction.

            final_age_confidence = min(
                age_confidence,
                50.0
            )

        # ====================================================
        # FINAL AGE
        # ====================================================

        final_age = int(
            round(
                estimated_age
            )
        )

        final_age = int(
            np.clip(
                final_age,
                0,
                116
            )
        )

        # ====================================================
        # AGE GROUP
        # ====================================================

        age_group = get_age_group(
            final_age
        )

        # ====================================================
        # RETURN
        # ====================================================

        return {

            "gender": gender,

            "gender_display":
                gender_status,

            "gender_confidence":
                round(
                    gender_confidence,
                    1
                ),

            "age":
                final_age,

            "age_raw":
                round(
                    estimated_age,
                    2
                ),

            "age_group":
                age_group,

            "age_class":
                age_class_index,

            "age_class_range":
                f"{class_low}-{class_high}",

            "age_confidence":
                round(
                    final_age_confidence,
                    1
                ),

            "age_consistent":
                regression_inside_class
        }

    except Exception as e:
        LOGGER.error("gra_net_inference_failed error_type=%s", type(e).__name__, exc_info=True)
        if show_errors:
            st.error(
                f"Prediction error: {e}"
            )
            return None
        raise
    # --------------------------------------------------------
    # Gender
    # --------------------------------------------------------

    gender_index = classify_gender_probabilities(gender_probs)

    if gender_index == 0:

        gender = "Male"

    else:

        gender = "Female"

    gender_confidence = (
        float(
            gender_probs[
                gender_index
            ]
        )
        * 100
    )

    # --------------------------------------------------------
    # AGE
    #
    # IMPORTANT:
    #
    # Use regression output DIRECTLY.
    #
    # Do NOT do:
    # decade * 10 + digit
    #
    # because the regression output is already producing
    # values such as 23, 34, 51 etc.
    # --------------------------------------------------------

    age = float(
        np.clip(
            age_regression,
            0,
            116
        )
    )

    age = round(
        age
    )

    # --------------------------------------------------------
    # Age classification confidence
    # --------------------------------------------------------

    age_class_index = int(
        np.argmax(
            age_class_probs
        )
    )

    age_confidence = (
        float(
            age_class_probs[
                age_class_index
            ]
        )
        * 100
    )

    age_group = get_age_group(
        age
    )

    return {

        "gender": gender,

        "gender_confidence":
            gender_confidence,

        "age": int(age),

        "age_group":
            age_group,

        "age_confidence":
            age_confidence
    }


# ============================================================
# DRAW DETECTIONS
# ============================================================

def draw_detections(
    image,
    faces,
    predictions=None
):

    output = image.copy()

    draw = ImageDraw.Draw(
        output
    )

    for i, box in enumerate(
        faces,
        start=1
    ):

        x, y, w, h = box

        # Green box
        draw.rectangle(
            [
                x,
                y,
                x + w,
                y + h
            ],
            outline=(0, 255, 120),
            width=4
        )

        # Label
        if (
            predictions
            and i - 1 < len(predictions)
        ):

            pred = predictions[
                i - 1
            ]

            label = (
                f"Face {i} | "
                f"{pred['gender']} | "
                f"{pred['age']} yrs"
                + (f" | {pred['emotion']}" if pred.get("emotion") else "")
            )

        else:

            label = (
                f"Face {i}"
            )

        # Font
        try:

            font = ImageFont.truetype(
                "arial.ttf",
                16
            )

        except:

            font = ImageFont.load_default()

        # Text box
        bbox = draw.textbbox(
            (
                0,
                0
            ),
            label,
            font=font
        )

        text_width = (
            bbox[2] - bbox[0]
        )

        text_height = (
            bbox[3] - bbox[1]
        )

        label_y = max(
            0,
            y - text_height - 10
        )

        draw.rectangle(
            [
                x,
                label_y,
                x + text_width + 12,
                label_y + text_height + 8
            ],
            fill=(0, 255, 120)
        )

        draw.text(
            (
                x + 6,
                label_y + 3
            ),
            label,
            fill=(0, 0, 0),
            font=font
        )

    return output


# ============================================================
# HISTORY
# ============================================================

def get_database_engine():
    """Create the local or hosted database and initialize private history."""
    from sqlalchemy import create_engine, text

    database_url = os.getenv("DATABASE_URL", "").strip()
    if not database_url:
        try:
            database_url = str(st.secrets.get("database", {}).get("url", "")).strip()
        except Exception:
            database_url = ""

    if not database_url:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        database_url = f"sqlite:///{(DATA_DIR / 'app.db').as_posix()}"

    if database_url.startswith("postgres://"):
        database_url = "postgresql+psycopg://" + database_url[len("postgres://"):]
    elif database_url.startswith("postgresql://"):
        database_url = "postgresql+psycopg://" + database_url[len("postgresql://"):]

    if database_url.startswith("sqlite:"):
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        engine = create_engine(database_url, connect_args={"check_same_thread": False, "timeout": 30})
        from sqlalchemy import event

        @event.listens_for(engine, "connect")
        def _set_sqlite_pragmas(dbapi_connection, _connection_record):
            cursor = dbapi_connection.cursor()
            try:
                cursor.execute("PRAGMA journal_mode=WAL")
                cursor.execute("PRAGMA synchronous=NORMAL")
                cursor.execute("PRAGMA busy_timeout=5000")
            except Exception:
                pass
            finally:
                cursor.close()
    else:
        engine = create_engine(database_url, pool_pre_ping=True)

    with engine.begin() as connection:
        connection.execute(text("""
            CREATE TABLE IF NOT EXISTS prediction_history (
                user_id TEXT NOT NULL,
                analysis_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                mode TEXT NOT NULL,
                face_index INTEGER NOT NULL,
                gender TEXT NOT NULL,
                gender_confidence REAL NOT NULL,
                estimated_age INTEGER NOT NULL,
                age_group TEXT NOT NULL,
                age_confidence REAL NOT NULL,
                UNIQUE (user_id, analysis_id, face_index)
            )
        """))
        connection.execute(text("""
            CREATE TABLE IF NOT EXISTS emotion_prediction_history (
                user_id TEXT NOT NULL,
                analysis_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                face_index INTEGER NOT NULL,
                emotion TEXT NOT NULL,
                confidence REAL NOT NULL,
                inference_mode TEXT NOT NULL,
                model_id TEXT NOT NULL,
                UNIQUE (user_id, analysis_id, face_index)
            )
        """))
        connection.execute(text("""
            CREATE TABLE IF NOT EXISTS user_consent (
                user_id TEXT PRIMARY KEY,
                consent_version TEXT NOT NULL,
                accepted_at TEXT NOT NULL
            )
        """))
        connection.execute(text("""
            CREATE TABLE IF NOT EXISTS user_preferences (
                user_id TEXT PRIMARY KEY,
                retention_days INTEGER NOT NULL DEFAULT 0
            )
        """))
        connection.execute(text("""
            CREATE TABLE IF NOT EXISTS app_users (
                user_id TEXT PRIMARY KEY,
                full_name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """))
        connection.execute(text("""
            CREATE TABLE IF NOT EXISTS legacy_account_claims (
                claim_id TEXT PRIMARY KEY,
                legacy_user_id TEXT NOT NULL UNIQUE,
                claimed_by_user_id TEXT NOT NULL,
                verification_method TEXT NOT NULL,
                verification_evidence TEXT NOT NULL,
                status TEXT NOT NULL CHECK(status IN ('pending', 'verified', 'revoked')),
                claimed_at TEXT NOT NULL,
                verified_at TEXT,
                ip_or_agent TEXT,
                audit_notes TEXT NOT NULL,
                FOREIGN KEY (claimed_by_user_id) REFERENCES app_users(user_id)
            )
        """))
        connection.execute(text("CREATE INDEX IF NOT EXISTS ix_legacy_claims_user ON legacy_account_claims(claimed_by_user_id, status)"))
        connection.execute(text("CREATE INDEX IF NOT EXISTS ix_legacy_claims_legacy ON legacy_account_claims(legacy_user_id)"))
        additions = {
            "model_id": "TEXT NOT NULL DEFAULT 'unknown'",
            "model_version": "TEXT NOT NULL DEFAULT 'unknown'",
            "source_type": "TEXT NOT NULL DEFAULT 'image'",
            "uncertain": "INTEGER NOT NULL DEFAULT 0",
            "quality_score": "REAL NOT NULL DEFAULT 100",
            "quality_flags": "TEXT NOT NULL DEFAULT '[]'",
        }
        if engine.dialect.name == "sqlite":
            columns = {row[1] for row in connection.execute(text("PRAGMA table_info(prediction_history)")).fetchall()}
            for name, declaration in additions.items():
                if name not in columns:
                    connection.execute(text(f"ALTER TABLE prediction_history ADD COLUMN {name} {declaration}"))
        else:
            for name, declaration in additions.items():
                connection.execute(text(f"ALTER TABLE prediction_history ADD COLUMN IF NOT EXISTS {name} {declaration}"))
        connection.execute(text("CREATE INDEX IF NOT EXISTS ix_prediction_user_created ON prediction_history(user_id, created_at)"))
        connection.execute(text("CREATE INDEX IF NOT EXISTS ix_emotion_user_created ON emotion_prediction_history(user_id, created_at)"))
    return engine


@st.cache_resource
def _cached_database_engine_by_url(database_schema_revision: str, database_url_key: str):
    return get_database_engine()


def cached_database_engine(database_schema_revision: str = "accounts-v1"):
    """Cache the engine by schema revision and target DB URL so URL changes never reuse a stale engine."""
    raw_url = os.getenv("DATABASE_URL", "").strip()
    if not raw_url:
        try:
            raw_url = str(st.secrets.get("database", {}).get("url", "")).strip()
        except Exception:
            raw_url = ""
    url_key = hashlib.sha256((raw_url or str(DATA_DIR / "app.db")).encode("utf-8")).hexdigest()[:16]
    return _cached_database_engine_by_url(database_schema_revision, url_key)


cached_database_engine.clear = _cached_database_engine_by_url.clear


def _safe_html_bridge(html_content: str, height: int = 0, width: int | None = None, *, target=None):
    """Render HTML/JS bridge safely without deprecation warnings (BUG-DEPR-01)."""
    kwargs_dict = {}
    if width is not None:
        kwargs_dict["width"] = width
    try:
        (st._main if target is None else target)._html(html_content, height=height, **kwargs_dict)
    except Exception:
        import streamlit.components.v1 as _comp
        if target is None:
            _comp.html(html_content, height=height, **kwargs_dict)
        else:
            with target:
                _comp.html(html_content, height=height, **kwargs_dict)


from ui.auth_styles import calculate_password_strength, inject_auth_css, render_brand_panel


def _revoke_current_live_session() -> None:
    """Revoke live tokens, stop coordinator streams, and purge timing telemetry for the active session."""
    live_sid = st.session_state.get("_av_live_session_id")
    if not live_sid:
        return
    try:
        from services.live_auth import revoke_live_session, session_timing_prefix

        revoke_live_session(live_sid)
        prefix = session_timing_prefix(live_sid)
        from services.live_pipeline import get_live_coordinator

        get_live_coordinator().stop_sessions_for_prefix(prefix)
        from services.live_timing import get_live_timing_tracker

        get_live_timing_tracker().clear_prefix(prefix)
    except Exception as exc:
        LOGGER.warning("live_session_revoke_cleanup_failed error_type=%s", type(exc).__name__)


def _start_guest_session():
    _revoke_current_live_session()
    for key in (
        "authenticated_user_id",
        "authenticated_user_name",
        "authenticated_user_email",
        "auth_signin_email_value",
        "auth_signin_email_input",
        "auth_signin_password_input",
        "auth_register_name_value",
        "auth_register_name_input",
        "auth_register_email_input",
        "auth_register_password_input",
        "auth_register_confirm_password_input",
        "_auth_signin_attempted",
        "_av_live_session_id",
    ):
        st.session_state.pop(key, None)
    st.session_state["guest_mode"] = True
    st.session_state["guest_consent_accepted"] = True
    st.session_state.setdefault("guest_prediction_history", [])
    st.session_state.setdefault("guest_emotion_history", [])
    st.session_state["navigation_page"] = "🏠 Home"
    st.session_state["auth_entry_mode"] = "welcome"


def _get_or_init_live_session_id() -> str:
    """Return a cryptographically random per-Streamlit-session ID for Live endpoints."""
    sid = st.session_state.get("_av_live_session_id")
    if not sid or not isinstance(sid, str) or len(sid) < 16:
        import secrets as _secrets
        sid = _secrets.token_urlsafe(18)
        st.session_state["_av_live_session_id"] = sid
    return sid


def _return_to_auth_entry():
    _revoke_current_live_session()
    theme = st.session_state.get("theme_preference", "Dark")
    st.session_state.clear()
    st.session_state["theme_preference"] = theme
    st.session_state["navigation_page"] = "🏠 Home"
    st.session_state["auth_entry_mode"] = "welcome"
    for key in (
        "auth_signin_email_value",
        "auth_signin_email_input",
        "auth_signin_password_input",
        "auth_register_name_value",
        "auth_register_name_input",
        "auth_register_email_input",
        "auth_register_password_input",
        "auth_register_confirm_password_input",
        "_auth_signin_attempted",
        "_av_live_session_id",
    ):
        st.session_state.pop(key, None)


def _get_current_st_session_id() -> str | None:
    """Return the active Streamlit server WebSocket session ID if running inside Streamlit."""
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        ctx = get_script_run_ctx()
        sid = getattr(ctx, "session_id", None) if ctx is not None else None
        return str(sid).strip() if sid else None
    except Exception:
        return None


def _get_peer_remote_ip() -> str | None:
    """Inspect direct connection peer IP without reading spoofable HTTP headers."""
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        from streamlit.runtime.runtime import Runtime

        ctx = get_script_run_ctx()
        if ctx is not None and Runtime.exists():
            client = Runtime.instance().get_client(ctx.session_id)
            cctx = getattr(client, "client_context", None) if client is not None else None
            remote_ip = getattr(cctx, "remote_ip", None) if cctx is not None else None
            if remote_ip:
                return str(remote_ip).strip()
    except Exception:
        return None
    try:
        ip_ctx = getattr(getattr(st, "context", None), "ip_address", None)
        if ip_ctx:
            return str(ip_ctx).strip()
    except Exception:
        return None
    return None


def _get_auth_source_id() -> str:
    """Return an anonymized client source identifier ignoring untrusted proxy headers."""
    from services.accounts import resolve_trusted_client_ip

    peer_ip = _get_peer_remote_ip()
    try:
        headers = getattr(st, "context", None) and getattr(st.context, "headers", None)
    except Exception as exc:
        LOGGER.debug("auth_context_headers_unavailable error_type=%s", type(exc).__name__)
        headers = None
    resolved_ip = resolve_trusted_client_ip(peer_ip=peer_ip, headers=headers)
    if resolved_ip:
        return f"ip:{hashlib.sha256(resolved_ip.encode('utf-8')).hexdigest()[:24]}"
    return f"sess:{_get_or_init_live_session_id()}"


def _start_account_session(account):
    _revoke_current_live_session()
    for key in (
        "guest_mode",
        "guest_prediction_history",
        "guest_emotion_history",
        "auth_signin_email_value",
        "auth_signin_email_input",
        "auth_signin_password_input",
        "auth_register_name_value",
        "auth_register_name_input",
        "auth_register_email_input",
        "auth_register_password_input",
        "auth_register_confirm_password_input",
        "_auth_signin_attempted",
        "_av_live_session_id",
    ):
        st.session_state.pop(key, None)
    st.session_state["authenticated_user_id"] = account["user_id"]
    st.session_state["authenticated_user_name"] = account["full_name"]
    st.session_state["authenticated_user_email"] = account["email"]
    st.session_state["navigation_page"] = "🏠 Home"
    st.session_state["auth_entry_mode"] = "welcome"
    st.rerun()


# ---------------------------------------------------------------------------
# on_click callbacks for auth mode switching (must be top-level, not nested)
# ---------------------------------------------------------------------------

def _auth_switch_to_register():
    """Switch to Create Account."""
    st.session_state.pop("auth_signin_password_input", None)
    email_val = st.session_state.get("auth_signin_email_input", "")
    if email_val and email_val.strip().lower() != "admin":
        st.session_state["auth_signin_email_value"] = email_val.strip()
    else:
        st.session_state.pop("auth_signin_email_value", None)
    st.session_state["auth_entry_mode"] = "register"


def _auth_switch_to_signin():
    """Return to Sign In and discard outgoing password values."""
    st.session_state.pop("auth_signin_password_input", None)
    st.session_state.pop("auth_register_password_input", None)
    st.session_state.pop("auth_register_confirm_password_input", None)
    st.session_state.pop("auth_signin_email_value", None)
    st.session_state.pop("_auth_signin_attempted", None)
    st.session_state["auth_entry_mode"] = "signin"


def _render_auth_entry():
    if IS_LOGGED_IN or IS_GUEST:
        return

    mode = "register" if st.session_state.get("auth_entry_mode") == "register" else "signin"
    inject_auth_css()

    _safe_html_bridge(
        "<script>try{const pw=window.parent||window;const pd=pw.document;if(pw.location&&pw.location.hash){pw.history.replaceState(null,'',pw.location.pathname+pw.location.search);}const m=pd.querySelector('[data-testid=\"stMain\"]');if(m)m.scrollTop=0;pw.scrollTo(0,0);}catch(e){}</script>",
        height=0,
    )
    def _render_auth_brand_col(target_col):
        """Render the branded auth panel inside the assigned layout column."""
        with target_col:
            with st.container(key="auth-brand-panel"):
                if mode == "signin":
                    render_brand_panel(
                        headline="Age, gender and<br>emotion from a<br><span class=\"auth-headline-highlight\">single face.</span>",
                        description="Upload a photo or open your camera. Analyze and snapshot predictions are saved to your history, while live stream stays in memory.",
                        bullets=[
                            ("Analyze photos for age and gender", "users"),
                            ("Detect seven facial emotions", "smile"),
                            ("In-memory live stream & saved snapshots", "camera"),
                        ],
                    )
                else:
                    render_brand_panel(
                        headline="Keep every analysis<br>in <span class=\"auth-headline-highlight\">one place.</span>",
                        description="With an account, photo analyses and snapshots are saved to your private history, while live camera streams stay in memory only.",
                        bullets=[
                            ("Age and gender from any photo", "users"),
                            ("Seven facial emotions", "smile"),
                            ("In-memory live stream & saved snapshots", "camera"),
                        ],
                        svg_id_prefix="auth-register",
                    )

    def _render_auth_form_col(target_col):
        """Render the Sign In or Create Account form panel inside the assigned column."""
        with target_col:
            with st.container(key="auth-form-panel"):
                st.markdown('<div class="auth-form-panel"></div>', unsafe_allow_html=True)

                if mode == "signin":
                    # ---- Sign In Form ----
                    st.markdown(
                        """
                        <div class="auth-form-header">
                            <h2 class="auth-form-title">Welcome back</h2>
                            <p class="auth-form-subtitle">Sign in to see your saved analyses.</p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    notice = st.session_state.pop("auth_notice", None)
                    if notice:
                        st.success(notice)

                    default_email = st.session_state.get("auth_signin_email_value", "")
                    if default_email.strip().lower() == "admin":
                        default_email = ""
                        st.session_state.pop("auth_signin_email_value", None)

                    with st.form("auth_signin_form", clear_on_submit=False, border=False):
                        email = st.text_input(
                            "Email Address",
                            value=default_email,
                            placeholder="you@example.com",
                            max_chars=254,
                            key="auth_signin_email_input",
                            autocomplete="off",
                        )
                        password = st.text_input(
                            "Password",
                            placeholder="Enter your password",
                            type="password",
                            max_chars=256,
                            key="auth_signin_password_input",
                            autocomplete="off",
                        )
                        signin_submit = st.form_submit_button("Sign In", type="primary", width="stretch")

                    if signin_submit:
                        st.session_state["_auth_signin_attempted"] = True
                        email_clean = email.strip()
                        if email_clean.lower() != "admin":
                            st.session_state["auth_signin_email_value"] = email_clean
                        else:
                            st.session_state.pop("auth_signin_email_value", None)
                        if not email_clean or not password:
                            st.error("Please enter both your email address and password.")
                        else:
                            from services.accounts import AuthenticationRateLimitError, authenticate_account
                            try:
                                with st.spinner("Signing in…"):
                                    account = authenticate_account(
                                        cached_database_engine(),
                                        email_clean,
                                        password,
                                        source_id=_get_auth_source_id(),
                                    )
                            except AuthenticationRateLimitError as rl_exc:
                                st.error(str(rl_exc))
                            except Exception as exc:
                                LOGGER.error("account_signin_failed error_type=%s", type(exc).__name__)
                                st.error("Sign-in is temporarily unavailable. Please try again.")
                            else:
                                if account:
                                    st.session_state.pop("auth_signin_email_value", None)
                                    st.session_state.pop("auth_signin_email_input", None)
                                    st.session_state.pop("auth_signin_password_input", None)
                                    st.session_state.pop("_auth_signin_attempted", None)
                                    _start_account_session(account)
                                else:
                                    st.error("Email or password is incorrect.")

                    st.markdown(
                        """
                        <div class="auth-or-divider">
                            <div class="auth-or-line"></div>
                            <span class="auth-or-text">or</span>
                            <div class="auth-or-line"></div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    if st.button("Continue as Guest", width="stretch", key="auth_continue_guest",
                                 on_click=_start_guest_session):
                        pass

                    if st.button("Create Account", type="tertiary", width="stretch", key="auth_signin_to_register",
                                 on_click=_auth_switch_to_register):
                        pass  # on_click handles the state; rerun happens automatically

                else:
                    # ---- Create Account Form ----
                    if st.button("Back", key="auth_register_back_home",
                                 on_click=_auth_switch_to_signin):
                        pass  # on_click handles the state; rerun happens automatically

                    st.markdown(
                        """
                        <div class="auth-form-header auth-form-header-register">
                            <h2 class="auth-form-title auth-form-title-left">Create <span class="auth-form-title-highlight">account</span></h2>
                            <p class="auth-form-subtitle auth-form-subtitle-left">Create your account to save your analysis history.</p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    with st.form("auth_register_form", clear_on_submit=False, border=False):
                        # Decoy inputs to sink browser autofill and prevent pre-populating actual registration credentials
                        st.markdown(
                            """
                            <div style="position:absolute;left:-9999px;top:-9999px;width:0;height:0;overflow:hidden;opacity:0;pointer-events:none;" aria-hidden="true">
                                <input type="text" name="fake_reg_username_sink" tabindex="-1" autocomplete="username" />
                                <input type="password" name="fake_reg_password_sink" tabindex="-1" autocomplete="current-password" />
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        default_name = st.session_state.get("auth_register_name_value", "")
                        default_email = st.session_state.get("auth_signin_email_value", "")
                        if default_email.strip().lower() == "admin":
                            default_email = ""
                        full_name = st.text_input("Full Name", value=default_name, placeholder="Enter your full name", max_chars=120, key="auth_register_name_input")
                        email = st.text_input("Email Address", value=default_email, placeholder="you@example.com", max_chars=254, key="auth_register_email_input", autocomplete="off")
                        password = st.text_input("Password (12–256 characters)", placeholder="At least 12 characters", type="password", max_chars=256, key="auth_register_password_input", autocomplete="new-password")

                        # 3-segment strength bar
                        score, strength_label = calculate_password_strength(password)
                        st.markdown(
                            f"""
                            <div class="auth-strength-container">
                                <div class="auth-strength-bar">
                                    <div class="strength-segment {'filled' if score >= 1 else ''}"></div>
                                    <div class="strength-segment {'filled' if score >= 2 else ''}"></div>
                                    <div class="strength-segment {'filled' if score >= 3 else ''}"></div>
                                </div>
                                <div class="auth-strength-label">{strength_label}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                        confirm_password = st.text_input("Confirm Password", placeholder="Confirm your password", type="password", max_chars=256, key="auth_register_confirm_password_input", autocomplete="new-password")
                        register_submit = st.form_submit_button("Create Account", type="primary", width="stretch")

                    if confirm_password and confirm_password != password:
                        st.markdown('<div class="auth-inline-confirm-error">Passwords do not match.</div>', unsafe_allow_html=True)

                    if register_submit:
                        name_clean = full_name.strip()
                        email_clean = email.strip()
                        st.session_state["auth_register_name_value"] = name_clean
                        st.session_state["auth_signin_email_value"] = email_clean

                        from services.accounts import (
                            DuplicateEmailError,
                            get_auth_rate_limiter,
                            is_valid_email,
                            register_account,
                        )

                        reg_retry = get_auth_rate_limiter().check_and_record_registration(
                            source_id=_get_auth_source_id()
                        )
                        if reg_retry > 0:
                            st.error(f"Too many registration attempts. Wait {reg_retry} seconds and try again.")
                        elif not name_clean:
                            st.error("Please enter your full name.")
                        elif not email_clean:
                            st.error("Please enter your email address.")
                        elif not is_valid_email(email_clean):
                            st.error("Please enter a valid email address.")
                        elif len(password) < 12 or len(password) > 256:
                            st.error("Password must be between 12 and 256 characters.")
                        elif password != confirm_password:
                            st.error("Passwords do not match.")
                        else:
                            try:
                                with st.spinner("Creating your account…"):
                                    register_account(cached_database_engine(), name_clean, email_clean, password)
                            except DuplicateEmailError:
                                st.error("Could not create account with these details. Verify your inputs or sign in if you already have an account.")
                            except ValueError as val_exc:
                                st.error(str(val_exc))
                            except Exception as exc:
                                LOGGER.error("account_registration_failed error_type=%s", type(exc).__name__)
                                st.error("Account registration is temporarily unavailable. Please try again.")
                            else:
                                st.session_state.pop("auth_register_name_value", None)
                                st.session_state["auth_signin_email_value"] = email_clean
                                st.session_state["auth_notice"] = "Account created successfully! Please sign in."
                                st.session_state["auth_entry_mode"] = "signin"
                                st.rerun()

                    if st.button("Already have an account? Sign In", type="tertiary", width="stretch", key="auth_register_to_signin",
                                 on_click=_auth_switch_to_signin):
                        pass  # on_click handles the state; rerun happens automatically

    with st.container(key="auth-gate-root"):
        previous_mode = st.session_state.get("_rendered_auth_mode")
        st.html(f'<span data-auth-target="{mode}" hidden></span>')
        # Each route owns its delta path. Keep the outgoing blocks until the
        # destination has emitted both panels and the final navigation control.
        for route in ("signin", "register"):
            if route == mode:
                auth_view = st.container(key=f"auth-view-{route}")
            elif route == previous_mode:
                st.container(key=f"auth-view-{route}")
            else:
                st.empty()

        with auth_view:
            left, right = st.columns(2, gap=None)
            if mode == "signin":
                _render_auth_brand_col(left)
                _render_auth_form_col(right)
            else:
                _render_auth_form_col(left)
                _render_auth_brand_col(right)
            st.html(f'<span data-auth-ready="{mode}" hidden></span>')
        st.session_state["_rendered_auth_mode"] = mode

    st.stop()


CONSENT_VERSION = "2026-10-31-v1"


def _load_dashboard_dependencies():
    """Import analysis and UI libraries only after a user enters the dashboard."""
    global cv2, np
    global Image, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError
    global EMOTION_TTA5, EMOTION_STANDARD
    global decode_image, ImageValidationError, image_quality, face_quality, prediction_uncertain
    global TemporalFaceTracker, run_image_analysis, configure_tf_threads, get_cpu_thread_budget, get_inference_semaphore, inference_slot, result_rows, csv_bytes, json_bytes, pdf_report
    global predict_batch_emotions, run_group_analysis_job, start_background_warmup
    global get_live_timing_tracker, render_live_timing_debug_html
    global LIVE_MAX_SEND_SIDE, LIVE_JPEG_QUALITY, LIVE_REQUEST_TIMEOUT_MS, LIVE_BOX_HIDE_STALE_MS, LIVE_TRACK_TTL_S, LIVE_ATTR_INTERVAL_S, LIVE_EMOTION_INTERVAL_S, mount_live_routes_on_streamlit, warmup_live_models, predict_live_gra_net_faces, predict_live_emotions

    try:
        import cv2
        import numpy as np
        from PIL import Image, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError
        from emotion.tta import STANDARD as EMOTION_STANDARD, TTA5 as EMOTION_TTA5
        from services.uploads import decode_image, ImageValidationError
        from services.quality import image_quality, face_quality, prediction_uncertain
        from services.tracking import TemporalFaceTracker
        from services.analysis import (
            analyze_image_bytes as run_image_analysis,
            configure_tf_threads,
            get_cpu_thread_budget,
            get_inference_semaphore,
            inference_slot,
        )
        from services.exports import result_rows, csv_bytes, json_bytes, pdf_report
        from services.batch_emotions import predict_batch_emotions
        from services.face_pipeline import run_group_analysis_job, start_background_warmup
        from services.live_timing import get_live_timing_tracker, render_live_timing_debug_html
        from services.live_pipeline import (
            LIVE_MAX_SEND_SIDE,
            LIVE_JPEG_QUALITY,
            LIVE_REQUEST_TIMEOUT_MS,
            LIVE_BOX_HIDE_STALE_MS,
            LIVE_TRACK_TTL_S,
            LIVE_ATTR_INTERVAL_S,
            LIVE_EMOTION_INTERVAL_S,
            mount_live_routes_on_streamlit,
            warmup_live_models,
            predict_live_gra_net_faces,
            predict_live_emotions,
        )
    except Exception as exc:
        if dashboard_loading_slot is not None:
            dashboard_loading_slot.empty()
        LOGGER.error("dashboard_dependency_import_failed error_type=%s", type(exc).__name__, exc_info=True)
        st.error(
            "A required runtime dependency failed to initialize. Verify installation and launch the application with its configured Python 3.11 virtual environment."
        )
        st.stop()

    mount_live_routes_on_streamlit()


def _start_deferred_model_warmup() -> None:
    """Defer heavy detector/TF/ONNX warmup until after initial dashboard frame is flushed."""
    if st.session_state.get("_deferred_warmup_scheduled"):
        return
    st.session_state["_deferred_warmup_scheduled"] = True

    def _run_warmup() -> None:
        try:
            start_background_warmup(BASE_DIR, MODEL_REGISTRY)
            if not os.getenv("PYTEST_CURRENT_TEST"):
                warmup_live_models(
                    backend="clientscan",
                    include_emotion=True,
                    root=BASE_DIR,
                    registry=MODEL_REGISTRY,
                )
        except Exception:
            pass

    if not os.getenv("PYTEST_CURRENT_TEST"):
        timer = threading.Timer(0.15, _run_warmup)
        timer.daemon = True
        timer.name = "AgeVisionLiveDashWarmup"
        timer.start()

def consent_is_recorded():
    if IS_GUEST:
        return bool(st.session_state.get("guest_consent_accepted"))
    if not CURRENT_USER_ID:
        return False
    consent_cache_key = (CURRENT_USER_ID, CONSENT_VERSION)
    if st.session_state.get("_consent_cache_key") == consent_cache_key:
        return True
    _ensure_sqlalchemy()
    try:
        with cached_database_engine().connect() as connection:
            row = connection.execute(text("SELECT consent_version FROM user_consent WHERE user_id=:user_id"), {"user_id": CURRENT_USER_ID}).first()
        accepted = bool(row and row[0] == CONSENT_VERSION)
        if accepted:
            st.session_state["_consent_cache_key"] = consent_cache_key
        return accepted
    except Exception:
        return False

def record_consent():
    accepted_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    if IS_GUEST:
        st.session_state["guest_consent_accepted"] = True
    elif CURRENT_USER_ID:
        _ensure_sqlalchemy()
        with cached_database_engine().begin() as connection:
            connection.execute(text("INSERT INTO user_consent(user_id, consent_version, accepted_at) VALUES(:user_id,:version,:accepted) ON CONFLICT(user_id) DO UPDATE SET consent_version=:version, accepted_at=:accepted"), {"user_id": CURRENT_USER_ID, "version": CONSENT_VERSION, "accepted": accepted_at})
        st.session_state["_consent_cache_key"] = (CURRENT_USER_ID, CONSENT_VERSION)

def enforce_consent_gate():
    if consent_is_recorded():
        return
    if dashboard_loading_slot is not None and not st.session_state.get("_dashboard_rendered"):
        dashboard_loading_slot.empty()
    # Keep a compact inline fallback for an existing session whose consent
    # could not be recorded; never route users to a standalone consent page.
    history_notice = "Guest history stays only in this session." if IS_GUEST else "Prediction metadata is saved only to your registered account."
    st.info(f"Age, gender, and expression results are estimates. Only use images you have permission to analyze. {history_notice} Uploaded images and camera frames are not stored.")
    accepted = st.checkbox("I understand", key="consent_check")
    if st.button("Continue", type="primary", disabled=not accepted, key="consent_continue"):
        try:
            record_consent()
            st.rerun()
        except Exception:
            st.error("Your confirmation could not be saved. Please try again.")
    st.stop()

def get_retention_days():
    if not CURRENT_USER_ID:
        return APP_CONFIG.retention_days
    retention_cache = st.session_state.get("_retention_days_cache")
    if retention_cache and retention_cache[0] == CURRENT_USER_ID:
        return int(retention_cache[1])
    _ensure_sqlalchemy()
    try:
        with cached_database_engine().connect() as connection:
            row = connection.execute(text("SELECT retention_days FROM user_preferences WHERE user_id=:user_id"), {"user_id": CURRENT_USER_ID}).first()
        days = int(row[0]) if row else APP_CONFIG.retention_days
        st.session_state["_retention_days_cache"] = (CURRENT_USER_ID, days)
        return days
    except Exception:
        return APP_CONFIG.retention_days

def set_retention_days(days):
    days = int(days)
    if days not in (0, 30, 90) or not CURRENT_USER_ID:
        return
    _ensure_sqlalchemy()
    with cached_database_engine().begin() as connection:
        connection.execute(text("INSERT INTO user_preferences(user_id,retention_days) VALUES(:user_id,:days) ON CONFLICT(user_id) DO UPDATE SET retention_days=:days"), {"user_id": CURRENT_USER_ID, "days": days})
    st.session_state["_retention_days_cache"] = (CURRENT_USER_ID, days)
    apply_retention_cleanup(force=True)

def apply_retention_cleanup(force=False):
    days = get_retention_days()
    if days <= 0 or not CURRENT_USER_ID:
        return
    cleanup_day = datetime.now(timezone.utc).date().isoformat()
    cleanup_marker = (CURRENT_USER_ID, days, cleanup_day)
    if not force and st.session_state.get("_retention_cleanup_marker") == cleanup_marker:
        return
    _ensure_pandas()
    _ensure_sqlalchemy()
    cutoff = (datetime.now(timezone.utc) - pd.Timedelta(days=days)).isoformat(timespec="seconds")
    with cached_database_engine().begin() as connection:
        connection.execute(text("DELETE FROM prediction_history WHERE user_id=:user_id AND created_at < :cutoff"), {"user_id": CURRENT_USER_ID, "cutoff": cutoff})
        connection.execute(text("DELETE FROM emotion_prediction_history WHERE user_id=:user_id AND created_at < :cutoff"), {"user_id": CURRENT_USER_ID, "cutoff": cutoff})
    st.session_state["_retention_cleanup_marker"] = cleanup_marker

def delete_user_account_data():
    if not CURRENT_USER_ID:
        return
    _ensure_sqlalchemy()
    with cached_database_engine().begin() as connection:
        connection.execute(text("DELETE FROM prediction_history WHERE user_id=:user_id"), {"user_id": CURRENT_USER_ID})
        connection.execute(text("DELETE FROM emotion_prediction_history WHERE user_id=:user_id"), {"user_id": CURRENT_USER_ID})
        connection.execute(text("DELETE FROM user_consent WHERE user_id=:user_id"), {"user_id": CURRENT_USER_ID})
        connection.execute(text("DELETE FROM user_preferences WHERE user_id=:user_id"), {"user_id": CURRENT_USER_ID})
        connection.execute(text("DELETE FROM legacy_account_claims WHERE claimed_by_user_id=:user_id"), {"user_id": CURRENT_USER_ID})

def delete_history_row(analysis_id, face_index):
    if IS_GUEST:
        st.session_state["guest_prediction_history"] = [
            row for row in st.session_state.get("guest_prediction_history", [])
            if not (row.get("Analysis ID") == analysis_id and int(row.get("Face", 0)) == int(face_index))
        ]
        return
    if not CURRENT_USER_ID:
        return
    _ensure_sqlalchemy()
    with cached_database_engine().begin() as connection:
        connection.execute(text("DELETE FROM prediction_history WHERE user_id=:user_id AND analysis_id=:analysis_id AND face_index=:face_index"), {"user_id": CURRENT_USER_ID, "analysis_id": analysis_id, "face_index": int(face_index)})


def get_analysis_id(mode, image_data):
    """Return a per-session random ID; only the random ID is persisted, never the image digest."""
    idempotency_key = hashlib.sha256(mode.encode("utf-8") + b":" + image_data).hexdigest()
    analysis_ids = st.session_state.setdefault("_analysis_ids", {})
    analysis_id = analysis_ids.setdefault(idempotency_key, uuid.uuid4().hex)
    if len(analysis_ids) > 64:
        for old_key in list(analysis_ids)[:-32]:
            analysis_ids.pop(old_key, None)
    return analysis_id


def save_history(filename, mode, predictions, image_data=None):
    """Persist for registered users and keep guest history in session state only."""
    if not predictions or not st.session_state.get("keep_history", True):
        return None

    seed = image_data or f"{mode}:{filename}:{datetime.now(timezone.utc).isoformat()}".encode("utf-8")
    analysis_id = get_analysis_id(mode, seed)
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows = [
        {
            "user_id": CURRENT_USER_ID,
            "analysis_id": analysis_id,
            "created_at": timestamp,
            "mode": mode,
            "face_index": index,
            "gender": prediction["gender"],
            "gender_confidence": round(float(prediction["gender_confidence"]), 2),
            "estimated_age": int(prediction["age"]),
            "age_group": prediction["age_group"],
            "age_confidence": (
                -1.0 if prediction.get("age_confidence") is None
                else round(float(prediction["age_confidence"]), 2)
            ),
            "model_id": age_gender_model_id(selected_backend),
            "model_version": MODEL_REGISTRY["models"][age_gender_model_id(selected_backend)]["version"],
            "source_type": str(mode),
            "uncertain": int(bool(prediction.get("uncertain", False))),
            "quality_score": float(prediction.get("quality_score", 100.0)),
            "quality_flags": json.dumps(list(prediction.get("quality_flags", ())), ensure_ascii=False),
        }
        for index, prediction in enumerate(predictions, start=1)
    ]

    if IS_GUEST:
        session_rows = [
            {
                "Analysis ID": row["analysis_id"],
                "Timestamp": row["created_at"],
                "Mode": row["mode"],
                "Face": row["face_index"],
                "Gender": row["gender"],
                "Gender Confidence": row["gender_confidence"],
                "Estimated Age": row["estimated_age"],
                "Age Group": row["age_group"],
                "Age Confidence": "N/A" if row["age_confidence"] < 0 else row["age_confidence"],
                "Model": row["model_id"],
                "Model Version": row["model_version"],
                "Uncertain": row["uncertain"],
            }
            for row in rows
        ]
        session_history = st.session_state.setdefault("guest_prediction_history", [])
        if st.session_state.get("keep_history", True):
            existing_pairs = {
                (r.get("Analysis ID"), int(r.get("Face", 0)))
                for r in session_history
            }
            new_rows = [
                r for r in session_rows
                if (r.get("Analysis ID"), int(r.get("Face", 0))) not in existing_pairs
            ]
            if new_rows:
                session_history.extend(new_rows)
                del session_history[:-1000]
        return analysis_id
    if not CURRENT_USER_ID:
        return None

    _ensure_sqlalchemy()
    try:
        with cached_database_engine().begin() as connection:
            connection.execute(text("""
                INSERT INTO prediction_history (
                    user_id, analysis_id, created_at, mode, face_index, gender,
                    gender_confidence, estimated_age, age_group, age_confidence,
                    model_id, model_version, source_type, uncertain, quality_score, quality_flags
                ) VALUES (
                    :user_id, :analysis_id, :created_at, :mode, :face_index, :gender,
                    :gender_confidence, :estimated_age, :age_group, :age_confidence,
                    :model_id, :model_version, :source_type, :uncertain, :quality_score, :quality_flags
                ) ON CONFLICT (user_id, analysis_id, face_index) DO NOTHING
            """), rows)
        if not IS_GUEST:
            apply_retention_cleanup()
        return analysis_id
    except Exception:
        LOGGER.warning("prediction_history_save_failed")
        st.warning("Your prediction is ready, but it could not be added to history. Please try again later.")
        return analysis_id


def load_user_history():
    _ensure_pandas()
    if IS_GUEST:
        history = pd.DataFrame(
            st.session_state.get("guest_prediction_history", []),
            columns=[
                "Analysis ID", "Timestamp", "Mode", "Face", "Gender", "Gender Confidence",
                "Estimated Age", "Age Group", "Age Confidence", "Model", "Model Version", "Uncertain",
            ],
        )
        return history
    if not CURRENT_USER_ID:
        return pd.DataFrame()
    _ensure_sqlalchemy()
    query = text("""
        SELECT
            analysis_id AS "Analysis ID",
            created_at AS "Timestamp",
            mode AS "Mode",
            face_index AS "Face",
            gender AS "Gender",
            gender_confidence AS "Gender Confidence",
            estimated_age AS "Estimated Age",
            age_group AS "Age Group",
            age_confidence AS "Age Confidence",
            model_id AS "Model",
            model_version AS "Model Version",
            uncertain AS "Uncertain"
        FROM prediction_history
        WHERE user_id = :user_id
           OR user_id IN (
               SELECT legacy_user_id
               FROM legacy_account_claims
               WHERE claimed_by_user_id = :user_id
                 AND status = 'verified'
           )
        ORDER BY created_at DESC, analysis_id DESC, face_index ASC
    """)
    with cached_database_engine().connect() as connection:
        history = pd.read_sql_query(query, connection, params={"user_id": CURRENT_USER_ID})
    if not history.empty:
        history.loc[history["Age Confidence"] < 0, "Age Confidence"] = "N/A"
    return history


def delete_user_history():
    if IS_GUEST:
        st.session_state["guest_prediction_history"] = []
        st.session_state["guest_emotion_history"] = []
        return
    if not CURRENT_USER_ID:
        return
    _ensure_sqlalchemy()
    with cached_database_engine().begin() as connection:
        connection.execute(
            text("DELETE FROM prediction_history WHERE user_id = :user_id"),
            {"user_id": CURRENT_USER_ID}
        )
        connection.execute(
            text("DELETE FROM emotion_prediction_history WHERE user_id = :user_id"),
            {"user_id": CURRENT_USER_ID}
        )


@st.cache_resource(show_spinner=False)
def _cached_emotion_predictor_inner():
    from services.face_pipeline import get_cached_emotion_predictor

    return get_cached_emotion_predictor(face_detector=detect_group_faces)


def cached_emotion_predictor():
    try:
        pair = _cached_emotion_predictor_inner()
        _clear_runtime_model_error("expression_v1")
        return pair
    except Exception as exc:
        LOGGER.error("expression_model_load_failed error_type=%s", type(exc).__name__, exc_info=True)
        _record_runtime_model_error("expression_v1", exc, expected_file=resolve_model_path(BASE_DIR, MODEL_REGISTRY["models"]["expression_v1"]))
        raise


cached_emotion_predictor.clear = _cached_emotion_predictor_inner.clear


def predict_emotions_from_bytes(image_bytes, mode, boxes=None):
    image = decode_image(image_bytes, max_bytes=MAX_UPLOAD_BYTES, max_pixels=MAX_IMAGE_PIXELS)
    predictor, digest = cached_emotion_predictor()
    normalized_boxes = None if boxes is None else tuple(tuple(int(value) for value in box) for box in boxes)
    return predictor.predict(image, mode=mode, boxes=normalized_boxes), digest


def save_emotion_history(image_bytes, results, mode, analysis_id=None):
    """Persist for registered users and keep guest expression history in-session."""
    if not results or not st.session_state.get("keep_history", True):
        return
    # A random per-session ID can join expression labels to the same age analysis.
    analysis_id = analysis_id or get_analysis_id(f"expression:{mode}", image_bytes)
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows = [
        {
            "user_id": CURRENT_USER_ID,
            "analysis_id": analysis_id,
            "created_at": created_at,
            "face_index": int(result["face_id"]),
            "emotion": result["emotion"],
            "confidence": round(float(result["confidence"]), 3),
            "inference_mode": mode,
            "model_id": "expression_v1",
        }
        for result in results
    ]
    if IS_GUEST:
        guest_rows = [
            {
                "Analysis ID": row["analysis_id"],
                "Timestamp": row["created_at"],
                "Face": row["face_index"],
                "Emotion": row["emotion"],
                "Confidence (%)": row["confidence"],
                "Inference": row["inference_mode"],
                "Model": row["model_id"],
            }
            for row in rows
        ]
        session_history = st.session_state.setdefault("guest_emotion_history", [])
        if st.session_state.get("keep_history", True):
            existing_pairs = {
                (r.get("Analysis ID"), int(r.get("Face", 0)))
                for r in session_history
            }
            new_rows = [
                r for r in guest_rows
                if (r.get("Analysis ID"), int(r.get("Face", 0))) not in existing_pairs
            ]
            if new_rows:
                session_history.extend(new_rows)
                del session_history[:-1000]
        return
    if not CURRENT_USER_ID:
        return
    _ensure_sqlalchemy()
    with cached_database_engine().begin() as connection:
        connection.execute(text("""
            INSERT INTO emotion_prediction_history (
                user_id, analysis_id, created_at, face_index, emotion,
                confidence, inference_mode, model_id
            ) VALUES (
                :user_id, :analysis_id, :created_at, :face_index, :emotion,
                :confidence, :inference_mode, :model_id
            ) ON CONFLICT (user_id, analysis_id, face_index) DO NOTHING
        """), rows)
    apply_retention_cleanup()


def load_emotion_history():
    _ensure_pandas()
    if IS_GUEST:
        return pd.DataFrame(
            st.session_state.get("guest_emotion_history", []),
            columns=["Analysis ID", "Timestamp", "Face", "Emotion", "Confidence (%)", "Inference", "Model"],
        )
    if not CURRENT_USER_ID:
        return pd.DataFrame()
    _ensure_sqlalchemy()
    query = text("""
        SELECT analysis_id AS "Analysis ID", created_at AS "Timestamp", face_index AS "Face",
               emotion AS "Emotion", confidence AS "Confidence (%)",
               inference_mode AS "Inference", model_id AS "Model"
        FROM emotion_prediction_history
        WHERE user_id = :user_id
           OR user_id IN (
               SELECT legacy_user_id
               FROM legacy_account_claims
               WHERE claimed_by_user_id = :user_id
                 AND status = 'verified'
           )
        ORDER BY created_at DESC, analysis_id DESC, face_index ASC
    """)
    with cached_database_engine().connect() as connection:
        return pd.read_sql_query(query, connection, params={"user_id": CURRENT_USER_ID})
if not (st.session_state.get("authenticated_user_id") or st.session_state.get("guest_mode")):
    with auth_entry_surface:
        _render_auth_entry()
if IS_LOGGED_IN:
    _ensure_sqlalchemy()
enforce_consent_gate()
_load_dashboard_dependencies()
if IS_LOGGED_IN:
    try:
        apply_retention_cleanup()
    except Exception:
        LOGGER.warning("retention_cleanup_failed")

def render_page_header(breadcrumb_text: str, sep: str = "/"):
    """Render top navigation bar with clean breadcrumb."""
    safe_sep = _html.escape(str(sep), quote=True)
    parts = [p.strip() for p in breadcrumb_text.split("/") if p.strip()]
    if len(parts) >= 2:
        crumbs_html = (
            f'<span class="breadcrumb-app">AgeVision AI</span> '
            f'<span class="breadcrumb-sep">{safe_sep}</span> '
            f'<span class="breadcrumb-parent">{_html.escape(parts[0], quote=True)}</span> '
            f'<span class="breadcrumb-sep">{safe_sep}</span> '
            f'<span class="breadcrumb-current">{_html.escape(parts[1], quote=True)}</span>'
        )
    else:
        crumbs_html = (
            f'<span class="breadcrumb-app">AgeVision AI</span> '
            f'<span class="breadcrumb-sep">{safe_sep}</span> '
            f'<span class="breadcrumb-current">{_html.escape(str(breadcrumb_text), quote=True)}</span>'
        )
    st.markdown(
        f'''<div class="header-breadcrumb">{crumbs_html}</div>''',
        unsafe_allow_html=True,
    )

# ============================================================
# SIDEBAR
# ============================================================

def request_navigation(
    page_name: str,
    analysis_mode: str | None = None,
    history_view: str | None = None,
    settings_section: str | None = None,
    about_section: str | None = None,
) -> None:
    """Safely register a pending navigation request for subsequent render runs."""
    st.session_state["navigation_page"] = page_name
    if "_pending_nav_page" in st.session_state:
        del st.session_state["_pending_nav_page"]
    if analysis_mode is not None:
        st.session_state["analysis_mode"] = analysis_mode
        if analysis_mode == "Single Person":
            st.session_state["analyze_subpage"] = "single"
        elif analysis_mode == "Group Analysis":
            st.session_state["analyze_subpage"] = "group"
    elif page_name == "🔍 Analyze":
        st.session_state["analyze_subpage"] = "hub"
    if history_view is not None:
        st.session_state["history_section"] = history_view
    if settings_section is not None:
        st.session_state["anonymous_settings_section"] = settings_section
    if about_section is not None:
        st.session_state["about_section"] = about_section


def navigate_to(
    page_name: str,
    analysis_mode: str | None = None,
    history_view: str | None = None,
    settings_section: str | None = None,
    about_section: str | None = None,
    rerun: bool = True,
) -> None:
    """Programmatically navigate to another page with an immediate rerun."""
    request_navigation(page_name, analysis_mode, history_view, settings_section, about_section)
    if rerun:
        st.rerun()


pages = [
    "🏠 Home",
    "🔍 Analyze",
    "🎭 Facial Emotion Detection",
    "📷 Live Camera",
    "🕘 History",
    "⚙️ Settings",
    "ℹ️ About AI",
]

# Apply any pending navigation state before instantiating the navigation widgets
if "_pending_nav_page" in st.session_state:
    target_page = st.session_state.pop("_pending_nav_page")
    if target_page in pages:
        st.session_state["navigation_page"] = target_page

if "_pending_analysis_mode" in st.session_state:
    target_mode = st.session_state.pop("_pending_analysis_mode")
    if target_mode in ["Single Person", "Group Analysis"]:
        st.session_state["analysis_mode"] = target_mode
        if target_mode == "Single Person":
            st.session_state["analyze_subpage"] = "single"
        elif target_mode == "Group Analysis":
            st.session_state["analyze_subpage"] = "group"

if "_pending_history_view" in st.session_state:
    target_hist = st.session_state.pop("_pending_history_view")
    if target_hist in ["History", "Analytics / Statistics", "Emotion History"]:
        st.session_state["history_section"] = target_hist

if "_pending_settings_section" in st.session_state:
    target_settings = st.session_state.pop("_pending_settings_section")
    if target_settings in ["Appearance", "Privacy", "Model"]:
        st.session_state["anonymous_settings_section"] = target_settings

if "_pending_about_section" in st.session_state:
    target_about = st.session_state.pop("_pending_about_section")
    if target_about in ["How It Works", "Model", "Expression Model", "Dataset & Training", "Evaluation", "Responsible AI"]:
        st.session_state["about_section"] = target_about

if "navigation_page" not in st.session_state or st.session_state["navigation_page"] not in pages:
    st.session_state["navigation_page"] = pages[0]

# --- Hidden compatibility container for AppTest & state bindings ---
with st.sidebar.container(key="sb_compat"):
    page = st.radio(
        "Navigation",
        pages,
        key="navigation_page",
        label_visibility="collapsed",
    )
    analysis_mode = "Single Person"
    if page == "🔍 Analyze":
        if "analysis_mode" not in st.session_state or st.session_state["analysis_mode"] not in ["Single Person", "Group Analysis"]:
            st.session_state["analysis_mode"] = "Single Person"
        prev_analysis_mode = st.session_state.get("_prev_sb_compat_mode", st.session_state["analysis_mode"])
        analysis_mode = st.radio(
            "Analyze",
            ["Single Person", "Group Analysis"],
            key="analysis_mode",
            label_visibility="collapsed",
        )
        if analysis_mode != prev_analysis_mode:
            st.session_state["_prev_sb_compat_mode"] = analysis_mode
            if analysis_mode == "Single Person":
                st.session_state["analyze_subpage"] = "single"
            elif analysis_mode == "Group Analysis":
                st.session_state["analyze_subpage"] = "group"
    elif "analysis_mode" in st.session_state:
        analysis_mode = st.session_state["analysis_mode"]

    history_view = "History"
    if page == "🕘 History":
        if "history_section" not in st.session_state or st.session_state["history_section"] not in ["History", "Analytics / Statistics", "Emotion History"]:
            st.session_state["history_section"] = "History"
        history_view = st.radio(
            "History",
            ["History", "Analytics / Statistics", "Emotion History"],
            key="history_section",
            label_visibility="collapsed",
        )
    elif "history_section" in st.session_state:
        history_view = st.session_state["history_section"]

    settings_section = "Appearance"
    if page == "⚙️ Settings":
        if "anonymous_settings_section" not in st.session_state or st.session_state["anonymous_settings_section"] not in ["Appearance", "Privacy", "Model"]:
            st.session_state["anonymous_settings_section"] = "Appearance"
        settings_section = st.radio(
            "Settings",
            ["Appearance", "Privacy", "Model"],
            key="anonymous_settings_section",
            label_visibility="collapsed",
        )
    elif "anonymous_settings_section" in st.session_state:
        settings_section = st.session_state["anonymous_settings_section"]

    about_section = "How It Works"
    if page == "ℹ️ About AI":
        if "about_section" not in st.session_state or st.session_state["about_section"] not in ["How It Works", "Model", "Expression Model", "Dataset & Training", "Evaluation", "Improvements", "Responsible AI"]:
            st.session_state["about_section"] = "How It Works"
        about_section = st.radio(
            "About AI",
            ["How It Works", "Model", "Expression Model", "Dataset & Training", "Evaluation", "Improvements", "Responsible AI"],
            key="about_section",
            label_visibility="collapsed",
        )
    elif "about_section" in st.session_state:
        about_section = st.session_state["about_section"]

def _stop_live_webrtc_worker(key: str = "age_gender_live_stream") -> None:
    """Stop only this session's WebRTC worker when leaving Live Stream."""
    session_proc = st.session_state.pop(f"_{key}_session_processor", None)
    if session_proc is not None and hasattr(session_proc, "close"):
        try:
            session_proc.close()
        except Exception:
            pass
    ctx = st.session_state.get(key)
    if ctx is not None and hasattr(ctx, "_get_worker"):
        try:
            worker = ctx._get_worker()
            if worker is not None:
                vp = getattr(worker, "video_processor", None)
                if vp is not None and hasattr(vp, "close"):
                    vp.close()
                worker.stop()
                ctx._set_worker(None)
        except Exception:
            pass


if page != "📷 Live Camera":
    _stop_live_webrtc_worker()
    st.session_state.pop("webrtc_desired_state", None)
    st.session_state["webrtc_stopped"] = False
    st.session_state["show_device_picker"] = False

# --- 1. Sidebar Header (Branding) ---
def _format_sidebar_version_html(version_branding: str) -> str:
    """Keep the parenthetical team badge unsplit when the subtitle wraps across lines."""
    escaped = _html.escape(version_branding)
    suffix = " (N²S²)"
    if escaped.endswith(suffix):
        prefix = escaped[: -len(suffix)]
        return f'{prefix} <span style="white-space:nowrap;">(N²S²)</span>'
    return escaped


with st.sidebar.container(key="sb_brand"):
    st.markdown(
        f"""
        <div class="sidebar-brand-container">
            <div class="sidebar-brand-icon">
                <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                    <path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"></path>
                    <circle cx="12" cy="7" r="4"></circle>
                </svg>
            </div>
            <div class="sidebar-brand-details">
                <div class="sidebar-brand-title">{_html.escape(APP_BRAND_NAME)}</div>
                <div class="sidebar-brand-subtitle">{_format_sidebar_version_html(APP_CONFIG.version_branding)}</div>
                <div class="sidebar-brand-tagline">{_html.escape(APP_CONFIG.tagline)}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# --- 2. Navigation Callbacks & Structure ---
def _on_nav_parent_click(target_page, page_id):
    st.session_state["navigation_page"] = target_page
    if "_pending_nav_page" in st.session_state:
        del st.session_state["_pending_nav_page"]
    if page_id == "analyze":
        st.session_state["analyze_subpage"] = "hub"

def _on_analyze_sub_click(mode):
    st.session_state["navigation_page"] = "🔍 Analyze"
    st.session_state["analysis_mode"] = mode
    if mode == "Single Person":
        st.session_state["analyze_subpage"] = "single"
    elif mode == "Group Analysis":
        st.session_state["analyze_subpage"] = "group"
    if "_pending_nav_page" in st.session_state:
        del st.session_state["_pending_nav_page"]
    if "_pending_analysis_mode" in st.session_state:
        del st.session_state["_pending_analysis_mode"]

def _on_settings_sub_click(sec):
    st.session_state["navigation_page"] = "⚙️ Settings"
    st.session_state["anonymous_settings_section"] = sec
    st.session_state["_scroll_to_settings_section"] = sec
    if "_pending_nav_page" in st.session_state:
        del st.session_state["_pending_nav_page"]
    if "_pending_settings_section" in st.session_state:
        del st.session_state["_pending_settings_section"]


def _on_select_theme(target_theme: str) -> None:
    if target_theme in ("Light", "Dark"):
        st.session_state["theme_preference"] = target_theme

NAV_ITEMS = [
    {"id": "home", "label": "Home", "target": "🏠 Home"},
    {
        "id": "analyze",
        "label": "Analyze",
        "target": "🔍 Analyze",
        "subs": [
            {"id": "single", "label": "Single Person", "mode": "Single Person"},
            {"id": "group", "label": "Group Analysis", "mode": "Group Analysis"},
        ],
    },
    {"id": "emotion", "label": "Facial Emotion Detection", "target": "🎭 Facial Emotion Detection"},
    {"id": "camera", "label": "Live Camera", "target": "📷 Live Camera"},
    {"id": "history", "label": "History", "target": "🕘 History"},
    {
        "id": "settings",
        "label": "Settings",
        "target": "⚙️ Settings",
        "subs": [
            {"id": "appearance", "label": "Appearance", "section": "Appearance"},
            {"id": "privacy", "label": "Privacy", "section": "Privacy"},
            {"id": "model", "label": "Model", "section": "Model"},
        ],
    },
    {
        "id": "about",
        "label": "About AI",
        "target": "ℹ️ About AI",
        "subs": [
            {"id": "about-how-it-works", "label": "How It Works"},
            {"id": "about-model", "label": "Model"},
            {"id": "about-expression-model", "label": "Expression Model"},
            {"id": "about-dataset-training", "label": "Dataset & Training"},
            {"id": "about-evaluation", "label": "Evaluation"},
            {"id": "about-improvements", "label": "Improvements"},
            {"id": "about-responsible-ai", "label": "Responsible AI"},
        ],
    },
]

# --- 3. Scrollable Middle Navigation Area ---
# Determine active nav IDs for dynamic CSS styling with stable React container keys
_active_nav_id = next((item["id"] for item in NAV_ITEMS if page == item["target"]), "home")
_curr_subpage = st.session_state.get("analyze_subpage", "hub")
_curr_analyze_sub = _curr_subpage if _curr_subpage in ("single", "group") else "none"
_curr_settings_sub = st.session_state.get("anonymous_settings_section", "Appearance").lower()


def _compute_route_dom_key() -> str:
    if page == "🔍 Analyze":
        return f"analyze_{st.session_state.get('analyze_subpage', 'hub')}"
    if page == "🎭 Facial Emotion Detection":
        return "emotion"
    if page == "📷 Live Camera":
        return "live_camera"
    if page == "🕘 History":
        return {
            "Emotion History": "history_emotion",
            "Analytics / Statistics": "history_analytics",
        }.get(history_view, "history_prediction_records")
    if page == "⚙️ Settings":
        return "settings"
    if page == "ℹ️ About AI":
        return "about"
    return "home"


_early_route_dom_key = _compute_route_dom_key()
_committed_settings_sub = str(st.session_state.get("_committed_settings_sub", _curr_settings_sub)).lower()
_active_nav_guard = f':has(.st-key-page_root_{_early_route_dom_key} .av-page-ready[data-route="{_early_route_dom_key}"])'
_fallback_nav_pairs = [
    ("home", ".st-key-page_root_home"),
    ("analyze", '[class*="st-key-page_root_analyze"]'),
    ("emotion", ".st-key-page_root_emotion"),
    ("camera", ".st-key-page_root_live_camera"),
    ("history", '[class*="st-key-page_root_history"]'),
    ("settings", ".st-key-page_root_settings"),
    ("about", ".st-key-page_root_about"),
]
_fallback_nav_pairs = [
    (nav_id, f'{root_sel} .av-page-ready[data-nav="{nav_id}"]')
    for nav_id, root_sel in _fallback_nav_pairs
]
_fallback_btn_selectors = ",\n    ".join(
    f".stApp:not({_active_nav_guard}):has({root_sel}) section[data-testid=\"stSidebar\"] div.st-key-sb_nav .st-key-nav_item_{nav_id} div[data-testid=\"stButton\"] > button,\n    .stApp:not({_active_nav_guard}):has({root_sel}) section[data-testid=\"stSidebar\"] div.st-key-sb_nav .st-key-nav_item_{nav_id} div[data-testid=\"stButton\"] > button:hover"
    for nav_id, root_sel in _fallback_nav_pairs
)
_fallback_before_selectors = ",\n    ".join(
    f".stApp:not({_active_nav_guard}):has({root_sel}) section[data-testid=\"stSidebar\"] div.st-key-sb_nav .st-key-nav_item_{nav_id} div[data-testid=\"stButton\"] > button::before,\n    .stApp:not({_active_nav_guard}):has({root_sel}) section[data-testid=\"stSidebar\"] div.st-key-sb_nav .st-key-nav_item_{nav_id} div[data-testid=\"stButton\"] > button:hover::before"
    for nav_id, root_sel in _fallback_nav_pairs
)
_fallback_light_text_selectors = ",\n    ".join(
    f".stApp[data-theme=\"light\"]:not({_active_nav_guard}):has({root_sel}) section[data-testid=\"stSidebar\"] div.st-key-sb_nav .st-key-nav_item_{nav_id} div[data-testid=\"stButton\"] > button [data-testid=\"stMarkdownContainer\"] p,\n    .stApp[data-theme=\"light\"]:not({_active_nav_guard}):has({root_sel}) section[data-testid=\"stSidebar\"] div.st-key-sb_nav .st-key-nav_item_{nav_id} div[data-testid=\"stButton\"] > button:hover [data-testid=\"stMarkdownContainer\"] p"
    for nav_id, root_sel in _fallback_nav_pairs
)

_cleanup_css_blocks = []
if _early_route_dom_key != "analyze_hub":
    _cleanup_css_blocks.append(
        f""".stApp{_active_nav_guard} [data-testid="stMain"]::before,
    .stApp{_active_nav_guard} [data-testid="stMain"]::after {{
        content: none !important;
        display: none !important;
    }}"""
    )
if _early_route_dom_key != "settings":
    _cleanup_css_blocks.append(
        f""".stApp{_active_nav_guard} [data-testid="stMainBlockContainer"]::before {{
        content: none !important;
        display: none !important;
    }}"""
    )
for _sub_nav_id in ("analyze", "settings", "about"):
    if _active_nav_id != _sub_nav_id:
        _cleanup_css_blocks.append(
            f""".stApp{_active_nav_guard} section[data-testid="stSidebar"] .st-key-sb_nav [data-testid="stLayoutWrapper"]:has(> .st-key-subnav_{_sub_nav_id}) {{
        grid-template-rows: 0fr !important;
        opacity: 0 !important;
        pointer-events: none !important;
        visibility: hidden !important;
    }}
    .stApp{_active_nav_guard} section[data-testid="stSidebar"] .st-key-sb_nav .st-key-subnav_{_sub_nav_id} {{
        margin-top: 0 !important;
    }}"""
        )
if _active_nav_id != "about":
    _cleanup_css_blocks.append(
        f""".stApp{_active_nav_guard} section[data-testid="stSidebar"] .st-key-sb_footer div.st-key-sidebar_about_back_home_btn {{
        height: 0 !important;
        max-height: 0 !important;
        min-height: 0 !important;
        margin-top: -16px !important;
        margin-bottom: 0 !important;
        padding: 0 !important;
        border: 0 !important;
        opacity: 0 !important;
        pointer-events: none !important;
        visibility: hidden !important;
        overflow: hidden !important;
    }}"""
    )
_cleanup_css = "\n    ".join(_cleanup_css_blocks)

_subnav_btn_list = [
    f'.stApp{_active_nav_guard} section[data-testid="stSidebar"] div.st-key-sb_nav div[class*="st-key-sub_item_"].st-key-sub_item_{_curr_analyze_sub} div[data-testid="stButton"] > button',
    f'.stApp{_active_nav_guard} section[data-testid="stSidebar"] div.st-key-sb_nav div[class*="st-key-sub_item_"].st-key-sub_item_{_curr_analyze_sub} div[data-testid="stButton"] > button:hover',
    f'.stApp:not({_active_nav_guard}):has(.st-key-page_root_analyze_single .av-page-ready[data-route="analyze_single"]) section[data-testid="stSidebar"] div.st-key-sb_nav div[class*="st-key-sub_item_"].st-key-sub_item_single div[data-testid="stButton"] > button',
    f'.stApp:not({_active_nav_guard}):has(.st-key-page_root_analyze_single .av-page-ready[data-route="analyze_single"]) section[data-testid="stSidebar"] div.st-key-sb_nav div[class*="st-key-sub_item_"].st-key-sub_item_single div[data-testid="stButton"] > button:hover',
    f'.stApp:not({_active_nav_guard}):has(.st-key-page_root_analyze_group .av-page-ready[data-route="analyze_group"]) section[data-testid="stSidebar"] div.st-key-sb_nav div[class*="st-key-sub_item_"].st-key-sub_item_group div[data-testid="stButton"] > button',
    f'.stApp:not({_active_nav_guard}):has(.st-key-page_root_analyze_group .av-page-ready[data-route="analyze_group"]) section[data-testid="stSidebar"] div.st-key-sb_nav div[class*="st-key-sub_item_"].st-key-sub_item_group div[data-testid="stButton"] > button:hover',
    f'.stApp:not({_active_nav_guard}):has(.st-key-page_root_settings .av-page-ready[data-route="settings"]) section[data-testid="stSidebar"] div.st-key-sb_nav:not(:has(.st-key-sub_item_appearance button.scrollspy-active, .st-key-sub_item_privacy button.scrollspy-active, .st-key-sub_item_model button.scrollspy-active)) div[class*="st-key-sub_item_"].st-key-sub_item_{_committed_settings_sub} div[data-testid="stButton"] > button',
    f'.stApp:not({_active_nav_guard}):has(.st-key-page_root_settings .av-page-ready[data-route="settings"]) section[data-testid="stSidebar"] div.st-key-sb_nav:not(:has(.st-key-sub_item_appearance button.scrollspy-active, .st-key-sub_item_privacy button.scrollspy-active, .st-key-sub_item_model button.scrollspy-active)) div[class*="st-key-sub_item_"].st-key-sub_item_{_committed_settings_sub} div[data-testid="stButton"] > button:hover',
]
_subnav_light_list = [
    f'.stApp[data-theme="light"]{_active_nav_guard} section[data-testid="stSidebar"] div.st-key-sb_nav div[class*="st-key-sub_item_"].st-key-sub_item_{_curr_analyze_sub} div[data-testid="stButton"] > button [data-testid="stMarkdownContainer"] p',
    f'.stApp[data-theme="light"]{_active_nav_guard} section[data-testid="stSidebar"] div.st-key-sb_nav div[class*="st-key-sub_item_"].st-key-sub_item_{_curr_analyze_sub} div[data-testid="stButton"] > button:hover [data-testid="stMarkdownContainer"] p',
    f'.stApp[data-theme="light"]:not({_active_nav_guard}):has(.st-key-page_root_analyze_single .av-page-ready[data-route="analyze_single"]) section[data-testid="stSidebar"] div.st-key-sb_nav div[class*="st-key-sub_item_"].st-key-sub_item_single div[data-testid="stButton"] > button [data-testid="stMarkdownContainer"] p',
    f'.stApp[data-theme="light"]:not({_active_nav_guard}):has(.st-key-page_root_analyze_single .av-page-ready[data-route="analyze_single"]) section[data-testid="stSidebar"] div.st-key-sb_nav div[class*="st-key-sub_item_"].st-key-sub_item_single div[data-testid="stButton"] > button:hover [data-testid="stMarkdownContainer"] p',
    f'.stApp[data-theme="light"]:not({_active_nav_guard}):has(.st-key-page_root_analyze_group .av-page-ready[data-route="analyze_group"]) section[data-testid="stSidebar"] div.st-key-sb_nav div[class*="st-key-sub_item_"].st-key-sub_item_group div[data-testid="stButton"] > button [data-testid="stMarkdownContainer"] p',
    f'.stApp[data-theme="light"]:not({_active_nav_guard}):has(.st-key-page_root_analyze_group .av-page-ready[data-route="analyze_group"]) section[data-testid="stSidebar"] div.st-key-sb_nav div[class*="st-key-sub_item_"].st-key-sub_item_group div[data-testid="stButton"] > button:hover [data-testid="stMarkdownContainer"] p',
    f'.stApp[data-theme="light"]:not({_active_nav_guard}):has(.st-key-page_root_settings .av-page-ready[data-route="settings"]) section[data-testid="stSidebar"] div.st-key-sb_nav:not(:has(.st-key-sub_item_appearance button.scrollspy-active, .st-key-sub_item_privacy button.scrollspy-active, .st-key-sub_item_model button.scrollspy-active)) div[class*="st-key-sub_item_"].st-key-sub_item_{_committed_settings_sub} div[data-testid="stButton"] > button [data-testid="stMarkdownContainer"] p',
    f'.stApp[data-theme="light"]:not({_active_nav_guard}):has(.st-key-page_root_settings .av-page-ready[data-route="settings"]) section[data-testid="stSidebar"] div.st-key-sb_nav:not(:has(.st-key-sub_item_appearance button.scrollspy-active, .st-key-sub_item_privacy button.scrollspy-active, .st-key-sub_item_model button.scrollspy-active)) div[class*="st-key-sub_item_"].st-key-sub_item_{_committed_settings_sub} div[data-testid="stButton"] > button:hover [data-testid="stMarkdownContainer"] p',
]
if _active_nav_id == "settings":
    _subnav_btn_list.extend([
        f'.stApp{_active_nav_guard} section[data-testid="stSidebar"] div.st-key-sb_nav:not(:has(.st-key-sub_item_appearance button.scrollspy-active, .st-key-sub_item_privacy button.scrollspy-active, .st-key-sub_item_model button.scrollspy-active)) div[class*="st-key-sub_item_"].st-key-sub_item_{_curr_settings_sub} div[data-testid="stButton"] > button',
        f'.stApp{_active_nav_guard} section[data-testid="stSidebar"] div.st-key-sb_nav:not(:has(.st-key-sub_item_appearance button.scrollspy-active, .st-key-sub_item_privacy button.scrollspy-active, .st-key-sub_item_model button.scrollspy-active)) div[class*="st-key-sub_item_"].st-key-sub_item_{_curr_settings_sub} div[data-testid="stButton"] > button:hover',
    ])
    _subnav_light_list.extend([
        f'.stApp[data-theme="light"]{_active_nav_guard} section[data-testid="stSidebar"] div.st-key-sb_nav:not(:has(.st-key-sub_item_appearance button.scrollspy-active, .st-key-sub_item_privacy button.scrollspy-active, .st-key-sub_item_model button.scrollspy-active)) div[class*="st-key-sub_item_"].st-key-sub_item_{_curr_settings_sub} div[data-testid="stButton"] > button [data-testid="stMarkdownContainer"] p',
        f'.stApp[data-theme="light"]{_active_nav_guard} section[data-testid="stSidebar"] div.st-key-sb_nav:not(:has(.st-key-sub_item_appearance button.scrollspy-active, .st-key-sub_item_privacy button.scrollspy-active, .st-key-sub_item_model button.scrollspy-active)) div[class*="st-key-sub_item_"].st-key-sub_item_{_curr_settings_sub} div[data-testid="stButton"] > button:hover [data-testid="stMarkdownContainer"] p',
    ])
_subnav_btn_selectors = ",\n    ".join(_subnav_btn_list)
_subnav_light_selectors = ",\n    ".join(_subnav_light_list)

st.sidebar.markdown(
    f"""
    <span class="av-route-intent" data-target-route="{_early_route_dom_key}" data-target-nav="{_active_nav_id}" hidden></span>
    <style>
    /* Keep the outgoing page visible until the incoming page has emitted its content. */
    [data-testid="stMain"]{_active_nav_guard} [class*="st-key-page_root_"]:not(.st-key-page_root_{_early_route_dom_key}),
    [data-testid="stMain"]{_active_nav_guard} [data-testid="stLayoutWrapper"]:has(> [class*="st-key-page_root_"]:not(.st-key-page_root_{_early_route_dom_key})) {{
        display: none !important;
    }}
    {_cleanup_css}
    /* Dynamic Active Navigation Styling synced atomically with mounted page root */
    .stApp{_active_nav_guard} section[data-testid="stSidebar"] div.st-key-sb_nav div[class*="st-key-nav_item_"].st-key-nav_item_{_active_nav_id} div[data-testid="stButton"] > button,
    .stApp{_active_nav_guard} section[data-testid="stSidebar"] div.st-key-sb_nav div[class*="st-key-nav_item_"].st-key-nav_item_{_active_nav_id} div[data-testid="stButton"] > button:hover,
    {_fallback_btn_selectors} {{
        background: var(--nav-active-bg, rgba(109, 63, 234, 0.16)) !important;
        background-color: var(--nav-active-bg, rgba(109, 63, 234, 0.16)) !important;
        color: var(--nav-active-text, #F5F2FA) !important;
        border: 1px solid var(--nav-active-border, rgba(168, 121, 245, 0.72)) !important;
        box-shadow: var(--nav-active-shadow, none) !important;
        border-radius: 12px !important;
        font-weight: var(--fw-nav-active) !important;
        padding: 0 12px !important;
    }}
    .stApp{_active_nav_guard} section[data-testid="stSidebar"] div.st-key-sb_nav div[class*="st-key-nav_item_"].st-key-nav_item_{_active_nav_id} div[data-testid="stButton"] > button::before,
    .stApp{_active_nav_guard} section[data-testid="stSidebar"] div.st-key-sb_nav div[class*="st-key-nav_item_"].st-key-nav_item_{_active_nav_id} div[data-testid="stButton"] > button:hover::before,
    {_fallback_before_selectors} {{
        background-color: var(--nav-active-text, #ECECF6) !important;
    }}
    .stApp[data-theme="light"]{_active_nav_guard} section[data-testid="stSidebar"] div.st-key-sb_nav div[class*="st-key-nav_item_"].st-key-nav_item_{_active_nav_id} div[data-testid="stButton"] > button [data-testid="stMarkdownContainer"] p,
    .stApp[data-theme="light"]{_active_nav_guard} section[data-testid="stSidebar"] div.st-key-sb_nav div[class*="st-key-nav_item_"].st-key-nav_item_{_active_nav_id} div[data-testid="stButton"] > button:hover [data-testid="stMarkdownContainer"] p,
    {_fallback_light_text_selectors} {{
        color: var(--nav-active-text, #6D28D9) !important;
    }}
    /* Active Submenu Items (suppress static settings sub highlight once scrollspy-active manages it) */
    {_subnav_btn_selectors} {{
        background: var(--subnav-active-bg, #1A2029) !important;
        background-color: var(--subnav-active-bg, #1A2029) !important;
        color: var(--subnav-active-text, #A78BFA) !important;
        font-weight: var(--fw-subnav-active) !important;
    }}
    {_subnav_light_selectors} {{
        color: var(--subnav-active-text, #6D28D9) !important;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar.container(key="sb_nav"):
    for item in NAV_ITEMS:
        with st.container(key=f"nav_group_{item['id']}"):
            # Main Nav Row Button (Fixed group index prevents submenu DOM slot bleeding across routes)
            with st.container(key=f"nav_item_{item['id']}"):
                st.button(
                    item["label"],
                    key=f"nav_btn_{item['id']}",
                    width="stretch",
                    on_click=_on_nav_parent_click,
                    args=(item["target"], item["id"]),
                )

            if "subs" in item:
                # Keep each submenu mounted. Visibility follows the displayed route.
                with st.container(key=f"subnav_{item['id']}"):
                    if item["id"] == "analyze":
                        for sub in item["subs"]:
                            with st.container(key=f"sub_item_{sub['id']}"):
                                st.button(
                                    sub["label"],
                                    key=f"btn_sub_analyze_{sub['id']}",
                                    width="stretch",
                                    on_click=_on_analyze_sub_click,
                                    args=(sub["mode"],),
                                )
                    elif item["id"] == "settings":
                        for sub in item["subs"]:
                            with st.container(key=f"sub_item_{sub['id']}"):
                                st.button(
                                    sub["label"],
                                    key=f"btn_sub_settings_{sub['id']}",
                                    width="stretch",
                                    on_click=_on_settings_sub_click,
                                    args=(sub["section"],),
                                )
                    elif item["id"] == "about":
                        st.markdown(
                            """<div class="sidebar-subnav-links">
<a href="#about-how-it-works" data-anchor="about-how-it-works" class="sidebar-subnav-link active">How It Works</a>
<a href="#about-model" data-anchor="about-model" class="sidebar-subnav-link">Model</a>
<a href="#about-expression-model" data-anchor="about-expression-model" class="sidebar-subnav-link">Expression Model</a>
<a href="#about-dataset-training" data-anchor="about-dataset-training" class="sidebar-subnav-link">Dataset & Training</a>
<a href="#about-evaluation" data-anchor="about-evaluation" class="sidebar-subnav-link">Evaluation</a>
<a href="#about-improvements" data-anchor="about-improvements" class="sidebar-subnav-link">Improvements</a>
<a href="#about-responsible-ai" data-anchor="about-responsible-ai" class="sidebar-subnav-link">Responsible AI</a>
</div>""",
                            unsafe_allow_html=True,
                        )

# --- 4. Sidebar Script for About AI Anchor Handling & URL Hash Cleanup ---
if page == "ℹ️ About AI":
    _sidebar_scroll_js = """
<script>
(function() {
    try {
        const pWin = window.parent || window;
        const pDoc = pWin.document;
        if (!pDoc) return;

        function getScrollContainer() {
            return pDoc.querySelector('[data-testid="stMain"]') || pDoc.querySelector('.main') || null;
        }

        function smoothAdjustScroll(el, delta) {
            if (!el || !delta) return;
            const reduced = pWin.matchMedia && pWin.matchMedia('(prefers-reduced-motion: reduce)').matches;
            const nextTop = Math.max(0, el.scrollTop + delta);
            if (!reduced && typeof el.scrollTo === 'function') {
                el.scrollTo({ top: nextTop, behavior: 'smooth' });
            } else {
                el.scrollTop = nextTop;
            }
        }

        function scrollSubnavIntoView(linkEl) {
            if (!linkEl) return;
            const subnavBox = pDoc.querySelector('.st-key-subnav_about');
            if (subnavBox && subnavBox.getBoundingClientRect().height >= 80 && subnavBox.scrollHeight > subnavBox.clientHeight + 2) {
                const sRect = subnavBox.getBoundingClientRect();
                const lRect = linkEl.getBoundingClientRect();
                if (lRect.bottom > sRect.bottom - 6) {
                    smoothAdjustScroll(subnavBox, lRect.bottom - sRect.bottom + 10);
                } else if (lRect.top < sRect.top + 6) {
                    smoothAdjustScroll(subnavBox, -(sRect.top - lRect.top + 10));
                }
            }
            const navContainer = pDoc.querySelector('.st-key-sb_nav');
            const aboutGroup = pDoc.querySelector('.st-key-nav_group_about');
            if (navContainer && aboutGroup && (!subnavBox || subnavBox.getBoundingClientRect().height >= 80) && navContainer.scrollHeight > navContainer.clientHeight + 2) {
                const navRect = navContainer.getBoundingClientRect();
                const grpRect = aboutGroup.getBoundingClientRect();
                if (grpRect.bottom > navRect.bottom - 6) {
                    smoothAdjustScroll(navContainer, grpRect.bottom - navRect.bottom + 10);
                } else if (grpRect.top < navRect.top + 6) {
                    smoothAdjustScroll(navContainer, -(navRect.top - grpRect.top + 8));
                }
            }
        }

        // Initial sidebar active highlight sync for About AI subnav on hydration (click handling lives in __sidebarSubnavDelegatedHandler)
        const currentHash = (pWin.location.hash || '').replace('#', '');
        if (currentHash) {
            const activeLink = pDoc.querySelector('.sidebar-subnav-link[data-anchor="' + currentHash + '"]');
            if (activeLink) {
                const container = activeLink.closest('.sidebar-subnav-links');
                if (container) {
                    container.querySelectorAll('.sidebar-subnav-link').forEach(l => l.classList.remove('active'));
                    activeLink.classList.add('active');
                }
                setTimeout(() => scrollSubnavIntoView(activeLink), 260);
            }
        }
    } catch (err) {}
})();
</script>
"""
else:
    _sidebar_scroll_js = ""
# Keep the same main-page slot across routes. Adding or removing a bridge
# ahead of the page container can briefly unmount the outgoing page.
_safe_html_bridge(_sidebar_scroll_js, height=0)

_ABOUT_HASH_SLUGS = {
    "How It Works": "about-how-it-works",
    "Model": "about-model",
    "Expression Model": "about-expression-model",
    "Dataset & Training": "about-dataset-training",
    "Evaluation": "about-evaluation",
    "Improvements": "about-improvements",
    "Responsible AI": "about-responsible-ai",
}

def _compute_current_url_hash() -> tuple[str, str, bool]:
    if page == "🏠 Home":
        return "home", "home", False
    if page == "🔍 Analyze":
        sub = st.session_state.get("analyze_subpage", "hub")
        slug = "analyze-single" if sub == "single" else ("analyze-group" if sub == "group" else "analyze")
        return slug, slug, False
    if page == "🎭 Facial Emotion Detection":
        return "facial-emotion-detection", "facial-emotion-detection", False
    if page == "📷 Live Camera":
        return "live-camera", "live-camera", False
    if page == "🕘 History":
        if history_view == "Analytics / Statistics":
            return "history-analytics", "history-analytics", False
        if history_view == "Emotion History":
            return "history-emotion", "history-emotion", False
        return "history", "history", False
    if page == "⚙️ Settings":
        sec_slug = f"settings-{settings_section.lower()}"
        return sec_slug, sec_slug, False
    if page == "ℹ️ About AI":
        ab_slug = _ABOUT_HASH_SLUGS.get(about_section, "about-how-it-works")
        return ab_slug, ab_slug, True
    return "home", "home", False

_url_hash, _url_slug, _is_about = _compute_current_url_hash()
_url_route_key = _early_route_dom_key
_prev_url_route_key = st.session_state.get("_prev_url_route_key")
_should_scroll_top = (_prev_url_route_key != _url_route_key) or bool(st.session_state.pop("_scroll_main_to_top", False))
st.session_state["_prev_url_route_key"] = _url_route_key
if _should_scroll_top or "_route_hash_nonce" not in st.session_state:
    import time as _rt_time
    st.session_state["_route_hash_nonce"] = _rt_time.monotonic_ns()
_safe_html_bridge(
    render_url_hash_sync_js(
        _url_hash,
        _active_nav_id,
        full_slug=_url_slug,
        is_about_page=_is_about,
        scroll_top=_should_scroll_top,
        theme_mode=theme_preference,
        route_nonce=st.session_state["_route_hash_nonce"],
    ),
    height=0,
)
_safe_html_bridge(
    render_camera_cleanup_js() if page not in ("📷 Live Camera", "🎭 Facial Emotion Detection") else "",
    height=0,
)

if st.session_state.get("prediction_backend") == "FaceAge ClientScan":
    st.session_state["prediction_backend"] = "AgeVision AI"
if "prediction_backend" not in st.session_state:
    configured_id = APP_CONFIG.default_age_gender_model or ACTIVE_REGISTRY_ID
    configured_model = MODEL_REGISTRY["models"].get(configured_id, {})
    configured_path = resolve_model_path(BASE_DIR, configured_model) if configured_model else Path()
    if configured_id == "agevision_onnx" and not configured_path.is_file():
        configured_id = "gra_net_compact"
    st.session_state["prediction_backend"] = MODEL_REGISTRY["models"][configured_id]["display_name"]
selected_backend = "clientscan" if st.session_state.get("prediction_backend") == MODEL_REGISTRY["models"]["agevision_onnx"]["display_name"] else "gra_net"
active_model = MODEL_REGISTRY["models"][age_gender_model_id(selected_backend)]

# --- 5. Sidebar Fixed Footer ---
if IS_GUEST:
    with st.sidebar.container(key="sb_footer"):
        st.markdown(
            """
            <div class="sidebar-bottom-section">
                <div class="sidebar-guest-row">
                    <svg class="sidebar-guest-user-icon" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#94A3B8" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                        <path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"></path>
                        <circle cx="12" cy="7" r="4"></circle>
                    </svg>
                    <div class="sidebar-guest-text">Guest mode · history lasts for this session</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.button(
            "← Back to Home",
            width="stretch",
            key="sidebar_about_back_home_btn",
            on_click=request_navigation,
            args=("🏠 Home",),
        )
        if st.button("Exit Guest Mode", width="stretch", key="sidebar_exit_guest_btn",
                             on_click=_return_to_auth_entry):
            pass
elif IS_LOGGED_IN:
    raw_user_name = st.session_state.get('authenticated_user_name') or st.session_state.get('authenticated_user_email') or 'Registered user'
    safe_user_name = _html.escape(str(raw_user_name), quote=True)
    with st.sidebar.container(key="sb_footer"):
        st.markdown(
            f"""
            <div class="sidebar-bottom-section">
                <div class="sidebar-guest-row">
                    <svg class="sidebar-guest-user-icon" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#94A3B8" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                        <path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"></path>
                        <circle cx="12" cy="7" r="4"></circle>
                    </svg>
                    <div class="sidebar-guest-text">{safe_user_name}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.button(
            "← Back to Home",
            width="stretch",
            key="sidebar_about_back_home_btn",
            on_click=request_navigation,
            args=("🏠 Home",),
        )
        if st.button("Log Out", width="stretch", key="sidebar_logout_btn",
                             on_click=_return_to_auth_entry):
            pass

def render_analysis_loading_html(current_stage_idx: int, stages: list) -> str:
    """Renders the professional loading card with real-time processing stages."""
    items_html = []
    for idx, (icon, label) in enumerate(stages):
        if idx < current_stage_idx:
            status_html = '<span class="saas-stage-status-icon">✓</span>'
            cls = "stage-completed"
        elif idx == current_stage_idx:
            status_html = '<span class="saas-stage-spinner"></span>'
            cls = "stage-active"
        else:
            status_html = '<span class="saas-stage-dot"></span>'
            cls = "stage-pending"
        items_html.append(
            f'<div class="saas-stage-item {cls}">'
            f'{status_html}'
            f'<span class="saas-stage-label">{icon} {label}</span>'
            f'</div>'
        )
    stages_content = "".join(items_html)
    return (
        '<div class="saas-loading-card">'
        '<div class="saas-loading-glow"></div>'
        '<div class="saas-loading-spinner-wrap">'
        '<div class="saas-loading-spinner"></div>'
        '</div>'
        '<h2 class="saas-loading-title">Analyzing Image...</h2>'
        '<p class="saas-loading-subtitle">Please wait while AgeVision AI processes your image and detects faces.</p>'
        f'<div class="saas-loading-stages">{stages_content}</div>'
        '</div>'
    )


def _render_state_strip_html(
    status_label: str,
    detail_text: str,
    tone: str = "waiting",
    snap_sync: bool = False,
    py_status: str = "",
) -> str:
    """Render compact synchronized state indicator shared across input & result panels."""
    safe_label = _html.escape(str(status_label), quote=True)
    safe_detail = _html.escape(str(detail_text), quote=True)
    safe_tone = _html.escape(str(tone), quote=True)
    extra_attrs = ""
    if snap_sync:
        safe_status = _html.escape(str(py_status), quote=True)
        extra_attrs = f' data-testid="av-snap-cam-state" data-av-py-status="{safe_status}"'
    return (
        f'<div class="av-state-strip" role="status" aria-live="polite"{extra_attrs}>'
        f'<span class="av-state-strip-label">{safe_detail}</span>'
        f'<span class="av-state-pill tone-{safe_tone}">{safe_label}</span>'
        f'</div>'
    )


def _select_emotion_face(face_idx_key: str, face_index: int) -> None:
    st.session_state[face_idx_key] = face_index
    st.session_state["emotion_face_idx"] = face_index


def _run_with_timeout(fn, timeout_s: float = 60.0):
    """Run an inference callable on a daemon thread with a hard wall-clock timeout."""
    done = threading.Event()
    holder = {}

    def _runner():
        try:
            holder["result"] = fn()
        except BaseException as exc:
            holder["error"] = exc
        finally:
            done.set()

    worker = threading.Thread(target=_runner, name="AgeVisionStageWorker", daemon=True)
    try:
        from streamlit.runtime.scriptrunner import add_script_run_ctx, get_script_run_ctx

        ctx = get_script_run_ctx()
        if ctx is not None:
            add_script_run_ctx(worker, ctx)
    except Exception:
        pass
    worker.start()
    if not done.wait(timeout=max(0.05, float(timeout_s))):
        raise TimeoutError(
            f"Processing timed out after {int(round(timeout_s))} seconds. Try a smaller image and click Retry."
        )
    if "error" in holder:
        raise holder["error"]
    return holder.get("result")


def analyze_uploaded_image_staged(image_bytes, backend, on_stage_change=None):
    """Run in-memory analysis reporting real processing stages."""
    try:
        decode_started = time.perf_counter()
        image = decode_image(image_bytes, max_bytes=MAX_UPLOAD_BYTES, max_pixels=MAX_IMAGE_PIXELS)
        decode_ms = (time.perf_counter() - decode_started) * 1000.0

        if on_stage_change:
            on_stage_change(1)  # Stage 2: Detecting faces...

        detection_started = time.perf_counter()
        boxes = list(detect_group_faces(image))
        detection_ms = (time.perf_counter() - detection_started) * 1000.0
        truncated = len(boxes) > MAX_FACES
        boxes = boxes[:MAX_FACES]

        if on_stage_change:
            on_stage_change(2)  # Stage 3: Estimating age and gender...

        results = []
        for box in boxes:
            face_started = time.perf_counter()
            face_crop = crop_with_padding(image, box, padding=0.20)
            prediction = predict_face(face_crop, show_errors=False, backend=backend, source_image=image, bbox=box)
            face_ms = (time.perf_counter() - face_started) * 1000.0
            if prediction is not None:
                prediction = dict(prediction)
                prediction["timing_ms"] = {
                    "decode": round(decode_ms, 2),
                    "detection": round(detection_ms, 2),
                    "face_crop_and_prediction": round(face_ms, 2),
                }
                results.append((tuple(box), prediction))

        return image, tuple(results), None, truncated
    except ImageValidationError as exc:
        return None, tuple(), str(exc), False
    except Exception as exc:
        LOGGER.error("image_inference_failed error_type=%s", type(exc).__name__)
        return None, tuple(), "The selected local model could not produce a result. Check its status in Settings.", False


def analyze_uploaded_image(image_bytes, backend):
    """Run the shared in-memory analysis orchestration with the existing model callbacks."""
    try:
        def _checked_predict(crop, backend, source_image, bbox):
            pred = predict_face(crop, show_errors=False, backend=backend, source_image=source_image, bbox=bbox)
            if pred is None:
                raise RuntimeError("The selected local model returned an empty prediction.")
            return pred

        with inference_slot(timeout_s=60.0):
            _, results, truncated = run_image_analysis(
                image_bytes, backend, decode=lambda data: decode_image(data, max_bytes=MAX_UPLOAD_BYTES, max_pixels=MAX_IMAGE_PIXELS),
                detect=detect_group_faces, crop=crop_with_padding,
                predict=_checked_predict,
                max_faces=MAX_FACES,
            )
        return results, None, truncated
    except ImageValidationError as exc:
        LOGGER.warning("image_validation_failed error=%s", str(exc))
        return tuple(), str(exc), False
    except Exception as exc:
        LOGGER.error("image_inference_failed error_type=%s", type(exc).__name__)
        return tuple(), "The selected local model could not produce a result. Check its status in Settings.", False


def analyze_decoded_image(image, backend):
    """Run in-memory detection and face prediction on an already-decoded PIL Image."""
    try:
        with inference_slot(timeout_s=60.0):
            detection_started = time.perf_counter()
            boxes = list(detect_group_faces(image))
            detection_ms = (time.perf_counter() - detection_started) * 1000.0
            truncated = len(boxes) > MAX_FACES
            boxes = boxes[:MAX_FACES]
            results = []
            for box in boxes:
                face_started = time.perf_counter()
                face_crop = crop_with_padding(image, box, padding=0.20)
                pred = predict_face(face_crop, show_errors=False, backend=backend, source_image=image, bbox=box)
                if pred is None:
                    raise RuntimeError("The selected local model returned an empty prediction.")
                face_ms = (time.perf_counter() - face_started) * 1000.0
                pred = dict(pred)
                pred["timing_ms"] = {
                    "decode": 0.0,
                    "detection": round(detection_ms, 2),
                    "face_crop_and_prediction": round(face_ms, 2),
                }
                results.append((tuple(box), pred))
            return tuple(results), None, truncated
    except Exception as exc:
        LOGGER.error("image_inference_failed error_type=%s", type(exc).__name__)
        return tuple(), "The selected local model could not produce a result. Check its status in Settings.", False

# Real-time processor keeps frames only in memory and predicts every configured Nth frame.
try:
    from streamlit_webrtc import VideoProcessorBase, webrtc_streamer
    import av
    WEBRTC_AVAILABLE = True
except ImportError:
    VideoProcessorBase = object
    webrtc_streamer = None
    av = None
    WEBRTC_AVAILABLE = False


class LiveInferenceProcessor(VideoProcessorBase):
    """Non-blocking live processor: recv() never waits on AI; detect & attr run async."""

    backend = "gra_net"
    include_expression = False

    def __init__(self):
        self.frame_number = 0
        self.last_rgb = None
        self.last_boxes = []
        self.last_predictions = []
        self.tracker = TemporalFaceTracker(threshold=0.25, window=5, age_alpha=0.35, max_missing=3, max_stale_s=LIVE_TRACK_TTL_S)
        self.last_latency_ms = 0.0
        self._last_detect_ms = 0.0
        self._last_attr_ms = 0.0
        self.last_fps = 0.0
        self.camera_fps = 0.0
        self._cam_ticks = deque(maxlen=24)
        self._proc_ticks = deque(maxlen=24)
        self._display_ticks = deque(maxlen=40)
        self._last_recv_ts = 0.0
        self.has_valid_frame = False
        self.last_status = "Waiting for frames…"
        self._init_error_logged = False
        self._model_init_error = None

        self._stop_event = threading.Event()
        self._detect_event = threading.Event()
        self._attr_event = threading.Event()
        self._slot_lock = threading.Lock()
        self._tracker_lock = threading.Lock()
        self._state_lock = threading.Lock()

        self._pending_detect = None
        self._latest_attr_frame = None
        self._snapshot_items = []
        self._snapshot_frame_size = (0, 0)
        self._attr_busy = False
        self._timing_tracker = get_live_timing_tracker()
        self._client_id = f"webrtc:{secrets.token_hex(8)}"
        self._timing_seq = 0
        self._latest_detect_cap_ts = 0.0
        self._latest_attr_cap_ts = 0.0
        self._latest_result_cap_ts = 0.0
        self._stage_ms = {
            "capture_encode_ms": 0.0,
            "network_ms": 0.0,
            "decode_ms": 0.0,
            "resize_ms": 0.0,
            "detect_ms": 0.0,
            "age_gender_ms": 0.0,
            "emotion_ms": 0.0,
            "serialize_ms": 0.0,
        }

        self._detect_thread = threading.Thread(
            target=self._detect_loop,
            name="AgeVisionLiveDetect",
            daemon=True,
        )
        self._attr_thread = threading.Thread(
            target=self._attr_loop,
            name="AgeVisionLiveAttr",
            daemon=True,
        )
        self._detect_thread.start()
        self._attr_thread.start()

    def close(self) -> None:
        self._stop_event.set()
        self._detect_event.set()
        self._attr_event.set()
        with self._slot_lock:
            self._pending_detect = None
            self._latest_attr_frame = None
            self.last_rgb = None
        with self._tracker_lock:
            self.tracker.reset()
        with self._state_lock:
            self._snapshot_items = []
            self.last_boxes = []
            self.last_predictions = []
        cur = threading.current_thread()
        for worker in (getattr(self, "_detect_thread", None), getattr(self, "_attr_thread", None)):
            if worker is not None and worker is not cur and worker.is_alive():
                worker.join(timeout=0.35)
        try:
            self._timing_tracker.flush()
            self._timing_tracker.clear_prefix(getattr(self, "_client_id", ""))
        except Exception:
            pass

    def on_ended(self) -> None:
        self.close()

    def is_stream_active(self) -> bool:
        return (not self._stop_event.is_set()) and (time.perf_counter() - self._last_recv_ts) < 3.0

    def get_metrics_snapshot(self) -> dict:
        with self._state_lock:
            return {
                "camera_fps": float(self.camera_fps),
                "processed_fps": float(self.last_fps),
                "latency_ms": float(self.last_latency_ms),
                "faces_count": len(self._snapshot_items),
                "status": self.last_status,
            }

    def get_ui_snapshot(self) -> list[dict]:
        with self._state_lock:
            out = []
            for item in self._snapshot_items:
                pred = item.get("prediction")
                out.append({
                    "track_id": item.get("track_id"),
                    "prediction": dict(pred) if pred else None,
                    "crop_uri": item.get("crop_uri"),
                })
            return out

    @staticmethod
    def _denorm_box(norm_box, width: int, height: int) -> tuple[int, int, int, int]:
        nx, ny, nw, nh = norm_box
        x = max(0, min(int(round(nx * width)), max(0, width - 2)))
        y = max(0, min(int(round(ny * height)), max(0, height - 2)))
        bw = max(2, min(int(round(nw * width)), max(2, width - x)))
        bh = max(2, min(int(round(nh * height)), max(2, height - y)))
        return (x, y, bw, bh)

    def _sync_published_state(self, snapshot_items: list[dict], width: int, height: int, status: str) -> None:
        px_boxes = [self._denorm_box(it["box"], width, height) for it in snapshot_items]
        preds = [it.get("prediction") for it in snapshot_items]
        with self._state_lock:
            self._snapshot_items = snapshot_items
            self._snapshot_frame_size = (width, height)
            self.last_boxes = px_boxes
            self.last_predictions = [p for p in preds if p is not None]
            self.last_status = status

    def _detect_loop(self) -> None:
        try:
            load_group_face_detector()
        except Exception as exc:
            LOGGER.warning("camera_detector_init_failed error_type=%s", type(exc).__name__)
        last_run = 0.0
        while not self._stop_event.is_set():
            triggered = self._detect_event.wait(timeout=0.15)
            if self._stop_event.is_set():
                break
            if not triggered:
                continue
            self._detect_event.clear()

            # Light pace cap (~25 Hz max) prevents busy spinning when hardware camera spikes
            since_last = time.perf_counter() - last_run
            if since_last < 0.038:
                time.sleep(0.038 - since_last)

            with self._slot_lock:
                payload = self._pending_detect
                self._pending_detect = None
            if payload is None:
                continue

            rgb, width, height, cap_ts = payload
            t0 = time.perf_counter()
            last_run = t0
            try:
                t_res = time.perf_counter()
                scale = min(1.0, 480.0 / max(width, 1), 360.0 / max(height, 1))
                if scale < 1.0:
                    det_w = max(2, int(round(width * scale)))
                    det_h = max(2, int(round(height * scale)))
                    small = cv2.resize(rgb, (det_w, det_h), interpolation=cv2.INTER_AREA)
                else:
                    det_w, det_h = width, height
                    small = rgb
                resize_ms = (time.perf_counter() - t_res) * 1000.0

                t_det = time.perf_counter()
                luminance = float(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).mean())
                if luminance < APP_CONFIG.dark_luminance_threshold:
                    with self._tracker_lock:
                        self.tracker.reset()
                    self._sync_published_state([], width, height, "Too dark: face a light source")
                else:
                    small_image = Image.fromarray(small, mode="RGB")
                    small_boxes = detect_group_faces(small_image)[:MAX_FACES]
                    norm_boxes = [
                        (x / float(det_w), y / float(det_h), bw / float(det_w), bh / float(det_h))
                        for x, y, bw, bh in small_boxes
                    ]
                    now_mono = time.monotonic()
                    with self._tracker_lock:
                        snapshot = self.tracker.update_boxes(norm_boxes, now=now_mono)
                        needs_attr = bool(self.tracker.pending_attr_targets(now=now_mono, interval_s=LIVE_ATTR_INTERVAL_S))
                        needs_expr = bool(self.include_expression and self.tracker.pending_emotion_targets(now=now_mono, interval_s=LIVE_EMOTION_INTERVAL_S))
                    status = f"{len(snapshot)} face" if len(snapshot) == 1 else (f"{len(snapshot)} faces" if snapshot else "No face detected")
                    self._sync_published_state(snapshot, width, height, status)
                    if needs_attr or needs_expr:
                        self._attr_event.set()
                detect_ms = (time.perf_counter() - t_det) * 1000.0

                done = time.perf_counter()
                det_ms = (done - t0) * 1000.0
                self._proc_ticks.append(done)
                with self._state_lock:
                    self._last_detect_ms = det_ms
                    self._stage_ms["resize_ms"] = resize_ms
                    self._stage_ms["detect_ms"] = detect_ms
                    self._latest_detect_cap_ts = float(cap_ts)
                    if self._latest_attr_cap_ts <= 0.0:
                        self._latest_result_cap_ts = float(cap_ts)
            except Exception as exc:
                LOGGER.warning("camera_detect_worker_error error_type=%s", type(exc).__name__)

    def _attr_loop(self) -> None:
        try:
            if self.backend == "clientscan":
                load_clientscan_model()
            else:
                if load_model() is None:
                    raise RuntimeError("The local GRA_Net model is unavailable.")
        except Exception as exc:
            self._model_init_error = f"Model unavailable ({type(exc).__name__})"
            LOGGER.error("camera_model_init_failed error_type=%s", type(exc).__name__)
            with self._state_lock:
                self.last_status = self._model_init_error

        while not self._stop_event.is_set():
            self._attr_event.wait(timeout=0.25)
            if self._stop_event.is_set():
                break
            self._attr_event.clear()

            if self._model_init_error is not None:
                with self._state_lock:
                    self.last_status = self._model_init_error
                continue

            with self._slot_lock:
                frame_data = self._latest_attr_frame
            if frame_data is None:
                continue
            rgb, width, height, attr_cap_ts = frame_data
            now_mono = time.monotonic()
            include_expr = bool(self.include_expression)

            with self._tracker_lock:
                if not include_expr:
                    self.tracker.clear_emotions()
                attr_targets = self.tracker.pending_attr_targets(now=now_mono, interval_s=LIVE_ATTR_INTERVAL_S)[:MAX_FACES]
                expr_targets = self.tracker.pending_emotion_targets(now=now_mono, interval_s=LIVE_EMOTION_INTERVAL_S)[:MAX_FACES] if include_expr else []

            if not attr_targets and not expr_targets:
                continue

            sem = get_inference_semaphore()
            if not sem.acquire(blocking=False):
                continue
            try:
                t0 = time.perf_counter()
                full_image = Image.fromarray(rgb, mode="RGB")
                age_gender_ms = 0.0
                emotion_ms = 0.0
                serialize_ms = 0.0

                if self.backend == "gra_net" and attr_targets:
                    t_ag_batch = time.perf_counter()
                    batch_px = [self._denorm_box(nb, width, height) for _, nb in attr_targets]
                    try:
                        batch_preds = predict_live_gra_net_faces(full_image, batch_px, root=BASE_DIR, registry=MODEL_REGISTRY)
                    except Exception as exc:
                        if not self._init_error_logged:
                            self._init_error_logged = True
                            LOGGER.error("camera_inference_failed error_type=%s", type(exc).__name__)
                        batch_preds = [None] * len(attr_targets)
                    age_gender_ms += (time.perf_counter() - t_ag_batch) * 1000.0
                    for (track_id, _), px_box, prediction in zip(attr_targets, batch_px, batch_preds):
                        if self._stop_event.is_set() or prediction is None:
                            continue
                        t_ser = time.perf_counter()
                        crop_uri = None
                        try:
                            thumb = crop_with_padding(full_image, px_box, padding=0.20).resize((64, 64), Image.Resampling.BILINEAR)
                            crop_uri = live_cam_image_to_data_uri(thumb, format="JPEG")
                        except Exception:
                            crop_uri = None
                        serialize_ms += (time.perf_counter() - t_ser) * 1000.0
                        with self._tracker_lock:
                            self.tracker.record_prediction(track_id, prediction, now=time.monotonic(), crop_uri=crop_uri)
                else:
                    for track_id, norm_box in attr_targets:
                        if self._stop_event.is_set():
                            break
                        px_box = self._denorm_box(norm_box, width, height)
                        t_ag = time.perf_counter()
                        crop = crop_with_padding(full_image, px_box, padding=0.20)
                        try:
                            prediction = predict_face(
                                crop,
                                show_errors=False,
                                backend=self.backend,
                                source_image=full_image,
                                bbox=px_box,
                            )
                        except Exception as exc:
                            if not self._init_error_logged:
                                self._init_error_logged = True
                                LOGGER.error("camera_inference_failed error_type=%s", type(exc).__name__)
                            continue
                        age_gender_ms += (time.perf_counter() - t_ag) * 1000.0
                        if prediction is not None:
                            t_ser = time.perf_counter()
                            crop_uri = None
                            try:
                                thumb = crop.resize((64, 64), Image.Resampling.BILINEAR)
                                crop_uri = live_cam_image_to_data_uri(thumb, format="JPEG")
                            except Exception:
                                crop_uri = None
                            serialize_ms += (time.perf_counter() - t_ser) * 1000.0
                            with self._tracker_lock:
                                self.tracker.record_prediction(track_id, prediction, now=time.monotonic(), crop_uri=crop_uri)

                if include_expr and expr_targets and not self._stop_event.is_set():
                    px_expr_boxes = [self._denorm_box(nb, width, height) for _, nb in expr_targets]
                    try:
                        t_em = time.perf_counter()
                        emotions = predict_live_emotions(full_image, px_expr_boxes, root=BASE_DIR, registry=MODEL_REGISTRY)
                        emotion_ms += (time.perf_counter() - t_em) * 1000.0
                        expr_now = time.monotonic()
                        with self._tracker_lock:
                            for (track_id, _), emotion in zip(expr_targets, emotions):
                                self.tracker.record_emotion(track_id, emotion, now=expr_now)
                    except Exception as exc:
                        LOGGER.info("camera_expression_skipped error_type=%s", type(exc).__name__)

                attr_ms = (time.perf_counter() - t0) * 1000.0
                with self._tracker_lock:
                    snapshot = self.tracker.snapshot_state(now=time.monotonic())
                with self._state_lock:
                    self._snapshot_items = snapshot
                    self.last_boxes = [self._denorm_box(it["box"], width, height) for it in snapshot]
                    self.last_predictions = [it["prediction"] for it in snapshot if it.get("prediction")]
                    if attr_targets:
                        self._last_attr_ms = attr_ms
                        self._stage_ms["age_gender_ms"] = age_gender_ms
                        self._stage_ms["serialize_ms"] = serialize_ms
                        self._latest_attr_cap_ts = float(attr_cap_ts)
                        self._latest_result_cap_ts = float(attr_cap_ts)
                    if emotion_ms > 0.0:
                        self._stage_ms["emotion_ms"] = emotion_ms
            finally:
                sem.release()

    def recv(self, frame):
        started = time.perf_counter()
        try:
            self.frame_number += 1
            self._last_recv_ts = started
            capture_ts = float(getattr(frame, "_capture_ts", started))
            net_cap_ms = max(0.0, (started - capture_ts) * 1000.0)
            self._cam_ticks.append(started)
            if len(self._cam_ticks) >= 2:
                span = max(self._cam_ticks[-1] - self._cam_ticks[0], 1e-6)
                self.camera_fps = (len(self._cam_ticks) - 1) / span

            t_dec = time.perf_counter()
            rgb = frame.to_ndarray(format="rgb24")
            src_img = Image.fromarray(rgb, mode="RGB")
            decode_ms = (time.perf_counter() - t_dec) * 1000.0
            height, width = rgb.shape[:2]
            if height > 0 and width > 0:
                self.has_valid_frame = True

            # Latest-frame-only slot (maxsize=1 drop-old): frame.to_ndarray already allocates a fresh buffer
            with self._slot_lock:
                self._pending_detect = (rgb, width, height, capture_ts)
                self._latest_attr_frame = (rgb, width, height, capture_ts)
            self._detect_event.set()

            with self._state_lock:
                items = list(self._snapshot_items)
                cam_fps = float(self.camera_fps)
                proc_fps = float(self.last_fps)
                lat_ms = float(self.last_latency_ms)
                status = self.last_status
                stages = dict(self._stage_ms)
                ref_cap_ts = self._latest_result_cap_ts or self._latest_detect_cap_ts or capture_ts
                self._timing_seq += 1
                seq_num = self._timing_seq

            px_boxes = [self._denorm_box(it["box"], width, height) for it in items]
            preds = [it.get("prediction") for it in items]

            if status.startswith("Too dark"):
                hud_text = status
            elif proc_fps > 0 and lat_ms > 0:
                face_lbl = "1 face" if len(px_boxes) == 1 else f"{len(px_boxes)} faces"
                cam_part = f"Cam {cam_fps:.1f} FPS · " if cam_fps > 0 else ""
                hud_text = f"Live · {cam_part}Disp {proc_fps:.1f} FPS · Lat {lat_ms:.0f} ms · {face_lbl}"
            elif proc_fps > 0:
                face_lbl = "1 face" if len(px_boxes) == 1 else f"{len(px_boxes)} faces"
                cam_part = f"Cam {cam_fps:.1f} FPS · " if cam_fps > 0 else ""
                hud_text = f"Live · {cam_part}Disp {proc_fps:.1f} FPS · {face_lbl}"
            elif status == "Waiting for frames…" and self.has_valid_frame:
                hud_text = "Live · Starting detection"
            else:
                hud_text = status

            t_rnd = time.perf_counter()
            annotated = draw_live_camera_detections(
                src_img,
                px_boxes,
                preds,
                hud_text=hud_text,
            )
            render_ms = (time.perf_counter() - t_rnd) * 1000.0

            t_rsp = time.perf_counter()
            out_frame = av.VideoFrame.from_ndarray(np.asarray(annotated, dtype=np.uint8), format="rgb24")
            response_ms = (time.perf_counter() - t_rsp) * 1000.0

            done_ts = time.perf_counter()
            e2e_ms = max(0.0, (done_ts - ref_cap_ts) * 1000.0)
            self._display_ticks.append(done_ts)
            if len(self._display_ticks) >= 2:
                d_span = max(self._display_ticks[-1] - self._display_ticks[0], 1e-6)
                disp_fps = (len(self._display_ticks) - 1) / d_span
            else:
                disp_fps = 1000.0 / max(e2e_ms, 1.0)
            with self._state_lock:
                self.last_fps = disp_fps
                self.last_latency_ms = e2e_ms

            self._timing_tracker.record_sample(
                mode="baseline_webrtc",
                client_id=getattr(self, "_client_id", "webrtc"),
                seq=seq_num,
                faces_count=len(px_boxes),
                queue_depth=int(getattr(frame, "_queue_depth", 0)),
                cache_hit=bool(px_boxes and self._latest_attr_cap_ts > 0 and self._latest_detect_cap_ts > self._latest_attr_cap_ts),
                capture_encode_ms=net_cap_ms * 0.5,
                network_ms=net_cap_ms * 0.5,
                decode_ms=decode_ms,
                resize_ms=stages.get("resize_ms", 0.0),
                detect_ms=stages.get("detect_ms", 0.0),
                age_gender_ms=stages.get("age_gender_ms", 0.0),
                emotion_ms=stages.get("emotion_ms", 0.0),
                serialize_ms=stages.get("serialize_ms", 0.0),
                response_ms=response_ms,
                render_ms=render_ms,
                end_to_end_ms=e2e_ms,
                display_fps=disp_fps,
            )
            return out_frame
        except Exception as exc:
            LOGGER.error("camera_recv_error: %s", exc)
            return frame


def _live_processor_factory(backend: str, include_expression: bool):
    class ConfiguredLiveProcessor(LiveInferenceProcessor):
        pass
    ConfiguredLiveProcessor.backend = backend
    ConfiguredLiveProcessor.include_expression = include_expression
    return ConfiguredLiveProcessor


# ============================================================
# IMAGE ANALYSIS (SEPARATED HUB, SINGLE PERSON & GROUP ANALYSIS)
# ============================================================

def _on_hub_open_single():
    st.session_state["analyze_subpage"] = "single"
    st.session_state["analysis_mode"] = "Single Person"

def _on_hub_open_group():
    st.session_state["analyze_subpage"] = "group"
    st.session_state["analysis_mode"] = "Group Analysis"

def _on_back_to_hub():
    st.session_state["analyze_subpage"] = "hub"


def render_analyze_hub():
    single_description = "Analyze one face and get age and gender predictions."
    if theme_preference == "Light":
        single_description = "Analyze one face and get age and gender predictions with high precision."

    with st.container(key="analyze_landing_root"):
        st.markdown(
            """
            <section class="analyze-landing-header">
                <div class="analyze-landing-badge">ANALYZE</div>
                <h1><span class="analyze-heading-main">What would you like to </span><span class="analyze-heading-highlight">analyze</span><span class="analyze-heading-main">?</span></h1>
                <p>Pick Single Person for a portrait photo, or Group Analysis for a photo with several people.</p>
            </section>
            """,
            unsafe_allow_html=True,
        )

        single_col, group_col = st.columns(2, gap="medium")
        with single_col:
            with st.container(key="analyze_card_single", border=True):
                st.markdown(
                    f"""
                    <div class="analysis-option-card-content">
                        <div class="analysis-illustration-panel">
                            <div class="face-detection-frame single-face-frame">
                                <span class="face-count-pill">1 face</span>
                                <svg viewBox="0 0 32 32" aria-hidden="true">
                                    <circle cx="16" cy="10" r="5"></circle>
                                    <path d="M6 27v-2.5a7.5 7.5 0 0 1 7.5-7.5h5a7.5 7.5 0 0 1 7.5 7.5V27"></path>
                                </svg>
                            </div>
                        </div>
                        <div class="analysis-option-copy">
                            <h2>Single Person Analysis</h2>
                            <p>{single_description}</p>
                            <div class="analysis-feature-tags">
                                <span>Age</span><span>Gender</span><span>Confidence score</span>
                            </div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.button(
                    "Open Single Analysis →",
                    key="btn_hub_open_single",
                    type="primary",
                    width="stretch",
                    on_click=_on_hub_open_single,
                )

        with group_col:
            with st.container(key="analyze_card_group", border=True):
                st.markdown(
                    """
                    <div class="analysis-option-card-content">
                        <div class="analysis-illustration-panel">
                            <div class="group-face-frames">
                                <span class="face-count-pill">Many faces</span>
                                <div class="face-detection-frame">
                                    <svg viewBox="0 0 32 32" aria-hidden="true"><circle cx="16" cy="10" r="5"></circle><path d="M6 27v-2.5a7.5 7.5 0 0 1 7.5-7.5h5a7.5 7.5 0 0 1 7.5 7.5V27"></path></svg>
                                </div>
                                <div class="face-detection-frame">
                                    <svg viewBox="0 0 32 32" aria-hidden="true"><circle cx="16" cy="10" r="5"></circle><path d="M6 27v-2.5a7.5 7.5 0 0 1 7.5-7.5h5a7.5 7.5 0 0 1 7.5 7.5V27"></path></svg>
                                </div>
                                <div class="face-detection-frame">
                                    <svg viewBox="0 0 32 32" aria-hidden="true"><circle cx="16" cy="10" r="5"></circle><path d="M6 27v-2.5a7.5 7.5 0 0 1 7.5-7.5h5a7.5 7.5 0 0 1 7.5 7.5V27"></path></svg>
                                </div>
                            </div>
                        </div>
                        <div class="analysis-option-copy">
                            <h2>Group Analysis</h2>
                            <p>Detect multiple faces and analyze each one with demographic charts and face breakdowns.</p>
                            <div class="analysis-feature-tags">
                                <span>Every face</span><span>Demographic charts</span><span>Per-face breakdown</span>
                            </div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.button(
                    "Open Group Analysis →",
                    key="btn_hub_open_group",
                    type="primary",
                    width="stretch",
                    on_click=_on_hub_open_group,
                )

        st.markdown('<div class="analyze-other-tools-heading">OTHER TOOLS</div>', unsafe_allow_html=True)
        tool_col1, tool_col2 = st.columns(2, gap="medium")
        with tool_col1:
            st.button(
                "**Facial Emotion Detection**  \nRead expressions from a photo",
                key="btn_analyze_tool_emotion",
                icon=":material/mood:",
                width="stretch",
                on_click=_on_nav_parent_click,
                args=("🎭 Facial Emotion Detection", "emotion"),
            )
        with tool_col2:
            st.button(
                "**Live Camera**  \nAnalyze faces in real time",
                key="btn_analyze_tool_camera",
                icon=":material/videocam:",
                width="stretch",
                on_click=_on_nav_parent_click,
                args=("📷 Live Camera", "camera"),
            )


def _run_staged_analysis_pipeline(
    image_bytes: bytes,
    selected_backend: str,
    include_emotion: bool,
    emotion_mode: str,
    loading_placeholder,
    results_placeholder,
    skeleton_kind: str,
    stages: list[tuple[str, str]],
    state_strip_slot=None,
    single_face_only: bool = False,
    timeout_s: float = 60.0,
):
    """Run staged decode -> detect -> age/gender -> expression with 60s timeout & skeleton cards."""
    deadline = time.monotonic() + float(timeout_s)

    def _remaining() -> float:
        rem = deadline - time.monotonic()
        if rem <= 0.0:
            raise TimeoutError(
                f"Analysis timed out after {int(round(timeout_s))} seconds. Try a smaller image and click Retry."
            )
        return rem

    def _show_progress(stage_idx: int, pill: str, detail: str, skel_label: str) -> None:
        if loading_placeholder is not None:
            loading_placeholder.markdown(
                render_analysis_loading_html(stage_idx, stages),
                unsafe_allow_html=True,
            )
            results_placeholder.markdown(
                render_result_skeleton_html(skeleton_kind, skel_label),
                unsafe_allow_html=True,
            )
        else:
            results_placeholder.markdown(
                '<div class="av-processing-lock" aria-busy="true">'
                + render_analysis_loading_html(stage_idx, stages)
                + "</div>",
                unsafe_allow_html=True,
            )
        if state_strip_slot is not None:
            state_strip_slot.markdown(
                _render_state_strip_html(pill, detail, "working"),
                unsafe_allow_html=True,
            )

    _show_progress(1, "Detecting faces", "Decoding image and detecting faces…", "Detecting faces…")

    # Pre-resolve lightweight YuNet detector on Streamlit script thread before Stage 1
    try:
        load_group_face_detector()
    except Exception as exc:
        LOGGER.warning("stage_detector_preload_failed error_type=%s", type(exc).__name__)

    def _stage_decode_and_detect():
        t_dec = time.perf_counter()
        img = decode_image(image_bytes, max_bytes=MAX_UPLOAD_BYTES, max_pixels=MAX_IMAGE_PIXELS)
        dec_ms = (time.perf_counter() - t_dec) * 1000.0
        t_det = time.perf_counter()
        raw_boxes = list(detect_group_faces(img))
        det_ms = (time.perf_counter() - t_det) * 1000.0
        return img, raw_boxes, dec_ms, det_ms

    try:
        image, raw_boxes, decode_ms, detection_ms = _run_with_timeout(
            _stage_decode_and_detect, timeout_s=_remaining()
        )
    except ImageValidationError as exc:
        return None, "error", str(exc)
    except TimeoutError as exc:
        return None, "error", str(exc)
    except Exception as exc:
        LOGGER.error("image_detection_failed error_type=%s", type(exc).__name__)
        return None, "error", f"Could not inspect uploaded image ({type(exc).__name__})."

    truncated = len(raw_boxes) > MAX_FACES
    faces = raw_boxes[:MAX_FACES]
    if len(faces) == 0:
        no_face_msg = (
            "No face detected. Try a clearer, front-facing image."
            if single_face_only
            else "No face detected. Try a clearer image with visible faces."
        )
        return None, "no_face", no_face_msg
    if single_face_only and len(faces) > 1:
        return (
            None,
            "error",
            "This image contains multiple faces. Single Person Analysis is designed for single-face portraits. Please upload a single-person photo or use Group Analysis.",
        )

    _show_progress(2, "Analyzing age & gender", "Loading model and estimating age and gender…", "Estimating age and gender…")

    # Initialize the heavy age/gender model ONLY after confirming valid detected face(s)
    model_ready = False
    model_init_detail = None
    try:
        if selected_backend == "clientscan":
            model_ready = load_clientscan_model() is not None
        else:
            model_ready = load_model() is not None
    except Exception as exc:
        LOGGER.error("stage_model_preload_failed error_type=%s", type(exc).__name__)
        from services.model_diagnostics import classify_exception

        _mid = age_gender_model_id(selected_backend)
        _, model_init_detail = classify_exception(
            exc,
            expected_file=resolve_model_path(BASE_DIR, MODEL_REGISTRY["models"][_mid]),
        )
        model_ready = False

    if not model_ready:
        hint = model_init_detail or (
            "Check Settings → Model for the expected local ONNX path. This app does not use an HF token or download the gated model."
            if selected_backend == "clientscan"
            else "Check the Model section in Settings."
        )
        return None, "error", f"The selected model could not be loaded. {hint}"

    def _stage_predict_age_gender():
        out = []
        for box in faces:
            f_start = time.perf_counter()
            face_crop = crop_with_padding(image, box, padding=0.20)
            pred = predict_face(
                face_crop,
                show_errors=False,
                backend=selected_backend,
                source_image=image,
                bbox=box,
            )
            f_ms = (time.perf_counter() - f_start) * 1000.0
            if pred is not None:
                pred = dict(pred)
                pred["timing_ms"] = {
                    "decode": round(decode_ms, 2),
                    "detection": round(detection_ms, 2),
                    "face_crop_and_prediction": round(f_ms, 2),
                }
                out.append((tuple(box), pred))
        return out

    def _guarded_predict_age_gender():
        with inference_slot(timeout_s=_remaining()):
            return _stage_predict_age_gender()

    try:
        analysis_results = _run_with_timeout(_guarded_predict_age_gender, timeout_s=_remaining())
    except TimeoutError as exc:
        return None, "error", str(exc)
    except Exception as exc:
        LOGGER.error("image_inference_failed error_type=%s", type(exc).__name__, exc_info=True)
        mid = age_gender_model_id(selected_backend)
        _status, _detail = _record_runtime_model_error(
            mid,
            exc,
            expected_file=resolve_model_path(BASE_DIR, MODEL_REGISTRY["models"][mid]),
        )
        return None, "error", f"Model inference failed ({_status}: {_detail})."

    predicted_boxes = [box for box, _ in analysis_results]
    predictions = [pred for _, pred in analysis_results]

    emotion_results = []
    emotion_hash = None
    emotion_error = None
    if include_emotion and predicted_boxes:
        _show_progress(3, "Analyzing expressions", "Classifying visible facial expressions…", "Analyzing expressions…")
        try:
            emotion_predictor, emotion_hash = cached_emotion_predictor()
            norm_boxes = tuple(tuple(int(v) for v in b) for b in predicted_boxes)
            def _guarded_emotion():
                with inference_slot(timeout_s=_remaining()):
                    return emotion_predictor.predict(image, mode=emotion_mode, boxes=norm_boxes)
            emotion_results = _run_with_timeout(
                _guarded_emotion,
                timeout_s=_remaining(),
            )
            if len(emotion_results) != len(predicted_boxes):
                emotion_error = "Emotion results did not match the detected face boxes."
        except TimeoutError:
            LOGGER.warning("single_expression_timed_out", exc_info=True)
            emotion_error = "Facial expression estimation timed out. Please try again."
        except Exception as exc:
            LOGGER.error("expression_inference_failed error_type=%s", type(exc).__name__, exc_info=True)
            _record_runtime_model_error(
                "expression_v1",
                exc,
                expected_file=resolve_model_path(BASE_DIR, MODEL_REGISTRY["models"]["expression_v1"]),
            )
            emotion_error = "Facial expression estimation is temporarily unavailable. Please try again."

    prep_stage_idx = 4 if include_emotion else 3
    _show_progress(prep_stage_idx, "Preparing results", "Assembling crops, charts, and exports…", "Preparing prediction results…")

    _, image_flags, _ = image_quality(
        image,
        dark_threshold=APP_CONFIG.dark_luminance_threshold,
        bright_threshold=APP_CONFIG.bright_luminance_threshold,
    )
    face_quality_results = [
        face_quality(image, box, min_blur_variance=APP_CONFIG.blur_variance_threshold)
        for box in predicted_boxes
    ]
    for prediction, quality in zip(predictions, face_quality_results):
        prediction["quality_score"] = quality.score
        prediction["quality_flags"] = quality.flags
        prediction["uncertain"] = prediction_uncertain(
            prediction,
            quality,
            gender_threshold=APP_CONFIG.gender_uncertain_below,
            age_threshold=APP_CONFIG.age_confidence_uncertain_below,
        )

    annotated = draw_detections(image, predicted_boxes, predictions)
    max_w, max_h = (340, 230) if single_face_only else (850, 600)
    preview_scale = min(1.0, max_w / float(max(1, annotated.width)), max_h / float(max(1, annotated.height)))
    if preview_scale < 1.0:
        preview_image = annotated.resize(
            (max(1, int(round(annotated.width * preview_scale))), max(1, int(round(annotated.height * preview_scale)))),
            Image.Resampling.LANCZOS,
        )
    else:
        preview_image = annotated.copy()

    annotated_buffer = io.BytesIO()
    annotated.save(annotated_buffer, format="PNG", compress_level=3)
    annotated_png = annotated_buffer.getvalue()
    del annotated

    crop_previews = []
    crop_uris = []
    target_crop_dim = 124.0 if single_face_only else 224.0
    for face in predicted_boxes:
        face_crop = crop_with_padding(image, face, padding=0.20)
        c_scale = min(1.0, target_crop_dim / float(max(1, face_crop.width)), target_crop_dim / float(max(1, face_crop.height)))
        if c_scale < 1.0:
            face_crop = face_crop.resize(
                (max(1, int(round(face_crop.width * c_scale))), max(1, int(round(face_crop.height * c_scale)))),
                Image.Resampling.LANCZOS,
            )
        if single_face_only:
            crop_previews.append(face_crop)
        else:
            crop_uris.append(image_to_base64_data_uri(face_crop, "JPEG"))

    export_rows = result_rows(
        predicted_boxes,
        predictions,
        emotion_results if include_emotion and not emotion_error else None,
    )
    return {
        "preview_image": preview_image,
        "annotated_png": annotated_png,
        "predicted_boxes": predicted_boxes,
        "predictions": predictions,
        "crop_previews": crop_previews,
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
    }, "results", None


def render_single_person_analysis():
    render_page_header("Analyze / Single Person Analysis", sep="/")

    col_back, _ = st.columns([1, 5])
    with col_back:
        st.button("← Back to Analyze", key="single_back_btn", on_click=_on_back_to_hub)

    with st.container(key="single_hero"):
        st.markdown(
            """
            <div class="analyze-page-header">
                <div class="analyze-hero-wave"></div>
                <div class="analyze-title-row">
                    <div class="analyze-title-icon-badge">
                        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" class="analyze-search-svg">
                            <path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"></path>
                            <circle cx="12" cy="7" r="4"></circle>
                        </svg>
                    </div>
                    <h1 class="analyze-header-title">Single Person <span class="av-hero-accent">Analysis</span></h1>
                </div>
                <p class="analyze-header-desc">
                    Upload a portrait image containing one person. Our face detection system identifies the face and estimates age, gender, and expression.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with st.container(key="single_upload_card", border=True):
        st.markdown(
            """
            <div class="analyze-upload-card-header">
                <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class="analyze-card-svg">
                    <rect width="18" height="18" x="3" y="3" rx="2" ry="2"></rect>
                    <circle cx="8.5" cy="8.5" r="1.5"></circle>
                    <polyline points="21 15 16 10 5 21"></polyline>
                </svg>
                <span class="analyze-upload-card-title">Upload Image</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        _single_seq = st.session_state.get("single_uploader_seq", 0)
        uploaded_file = st.file_uploader(
            "Upload Image",
            type=["jpg", "jpeg", "png", "webp"],
            key=f"single_image_uploader_{_single_seq}",
            label_visibility="collapsed",
        )

        if not st.session_state.get("_user_touched_single_expr"):
            st.session_state["single_include_emotion"] = st.session_state.get("expr_default", False)
        include_emotion = st.checkbox(
            "Also estimate facial expression",
            key="single_include_emotion",
            on_change=lambda: st.session_state.update({"_user_touched_single_expr": True}),
        )
        emotion_mode = EMOTION_TTA5
        if include_emotion:
            st.caption("Expression estimates use High-accuracy mode.")

        single_is_running = bool(st.session_state.get("_single_running", False))
        analyze_clicked = st.button(
            "▶ Analyze",
            type="primary",
            disabled=(uploaded_file is None or single_is_running),
            width="stretch",
            key="btn_run_single_analysis",
        )

    file_key = (
        f"{getattr(uploaded_file, 'file_id', getattr(uploaded_file, 'name', ''))}:{getattr(uploaded_file, 'size', 0)}"
        if uploaded_file
        else None
    )
    if st.session_state.get("_single_last_file_key") != file_key:
        st.session_state["_single_last_file_key"] = file_key
        st.session_state.pop("single_analyzed_file_key", None)
        st.session_state.pop("_cached_single_bundle", None)
        st.session_state.pop("_single_last_error", None)
        st.session_state["_single_running"] = False

    if analyze_clicked and uploaded_file is not None and not single_is_running:
        st.session_state["single_analyzed_file_key"] = file_key
        st.session_state.pop("_single_last_error", None)
    elif uploaded_file is None:
        st.session_state.pop("single_analyzed_file_key", None)
        st.session_state.pop("_cached_single_bundle", None)
        st.session_state.pop("_single_last_error", None)
        st.session_state["_single_running"] = False

    with st.container(key="single_status_card", border=False):
        state_strip_slot = st.empty()
        results_placeholder = st.empty()

    should_run_analysis = uploaded_file is not None and (
        analyze_clicked or st.session_state.get("single_analyzed_file_key") == file_key
    )

    if uploaded_file is None:
        state_strip_slot.markdown(
            _render_state_strip_html("Waiting for input", "Upload a portrait image to begin Single Person Analysis.", "waiting"),
            unsafe_allow_html=True,
        )
        results_placeholder.markdown(
            render_empty_results_card_html(
                "Waiting for image input",
                "Upload a portrait image above and click ▶ Analyze to view age, gender, and expression results.",
            ),
            unsafe_allow_html=True,
        )
    elif not should_run_analysis:
        prev_err = st.session_state.get("_single_last_error")
        if prev_err:
            err_kind, err_msg = prev_err
            pill_lbl = "No face found" if err_kind == "no_face" else "Error"
            state_strip_slot.markdown(
                _render_state_strip_html(pill_lbl, err_msg, "error"),
                unsafe_allow_html=True,
            )
            with results_placeholder.container():
                render_html_block(
                    render_error_results_card_html(
                        "No face detected" if err_kind == "no_face" else "Analysis could not complete",
                        err_msg,
                    )
                )
                if st.button("Retry analysis", key="single_retry_btn", type="primary"):
                    _clear_all_streamlit_model_caches(only_if_errored=True)
                    st.session_state.pop("_single_last_error", None)
                    st.session_state["single_analyzed_file_key"] = file_key
                    st.rerun()
        else:
            fname = getattr(uploaded_file, "name", "image")
            state_strip_slot.markdown(
                _render_state_strip_html("Image uploaded", f"Ready to analyze {fname}. Click ▶ Analyze below.", "uploaded"),
                unsafe_allow_html=True,
            )
            results_placeholder.markdown(
                render_empty_results_card_html(
                    "Image uploaded — ready to analyze",
                    f"Loaded {fname}. Click ▶ Analyze above to detect the face and estimate age and gender.",
                ),
                unsafe_allow_html=True,
            )

    if should_run_analysis:
        stages = [
            ("📤", "Image uploaded successfully"),
            ("🔍", "Detecting faces..."),
            ("🧠", "Estimating age and gender..."),
        ]
        if include_emotion:
            stages.append(("🎭", "Estimating facial expression..."))
        stages.append(("📊", "Preparing prediction results..."))

        bundle = None
        bundle_key = f"{file_key}_{selected_backend}_{include_emotion}_single"
        cached_bundle = st.session_state.get("_cached_single_bundle")

        if not analyze_clicked and cached_bundle and cached_bundle.get("key") == bundle_key:
            bundle = cached_bundle
        elif not st.session_state.get("_single_running", False):
            st.session_state["_single_running"] = True
            try:
                result_bundle, status_kind, err_msg = _run_staged_analysis_pipeline(
                    image_bytes=uploaded_file.getvalue(),
                    selected_backend=selected_backend,
                    include_emotion=include_emotion,
                    emotion_mode=emotion_mode,
                    loading_placeholder=None,
                    results_placeholder=results_placeholder,
                    skeleton_kind="single",
                    stages=stages,
                    state_strip_slot=state_strip_slot,
                    single_face_only=True,
                    timeout_s=60.0,
                )
                if status_kind != "results" or result_bundle is None:
                    st.session_state.pop("single_analyzed_file_key", None)
                    st.session_state.pop("_cached_single_bundle", None)
                    st.session_state["_single_last_error"] = (status_kind, err_msg)
                    state_strip_slot.markdown(
                        _render_state_strip_html("No face found" if status_kind == "no_face" else "Error", err_msg or "Analysis failed.", "error"),
                        unsafe_allow_html=True,
                    )
                    with results_placeholder.container():
                        st.error(err_msg or "Analysis failed.")
                        if st.button("Retry analysis", key="single_retry_btn", type="primary"):
                            _clear_all_streamlit_model_caches(only_if_errored=True)
                            st.session_state.pop("_single_last_error", None)
                            st.session_state["single_analyzed_file_key"] = file_key
                            st.rerun()
                    return
                result_bundle["key"] = bundle_key
                bundle = result_bundle
                st.session_state["_cached_single_bundle"] = bundle
                st.session_state["_scroll_single_results"] = True
            finally:
                st.session_state["_single_running"] = False

        if bundle is None:
            return

        with results_placeholder.container():
            st.markdown('<div id="analysis-results-anchor"></div>', unsafe_allow_html=True)
            if st.session_state.pop("_scroll_single_results", False):
                _safe_html_bridge(
                    "<script>try{setTimeout(()=>{const a=window.parent.document.getElementById('analysis-results-anchor');if(a)a.scrollIntoView({behavior:'smooth',block:'start'});},80);}catch(e){}</script>",
                    height=0,
                )
            # Extract compact pre-rendered items from bundle
            predicted_boxes = bundle["predicted_boxes"]
            predictions = bundle["predictions"]
            crop_previews = bundle["crop_previews"]
            preview = bundle["preview_image"]
            image_flags = bundle["image_flags"]
            emotion_results = bundle["emotion_results"]
            emotion_hash = bundle["emotion_hash"]
            emotion_error = bundle["emotion_error"]

            for hint in image_flags:
                st.warning(hint)
            for idx, prediction in enumerate(predictions, start=1):
                if prediction.get("uncertain"):
                    st.warning(f"Face {idx}: estimate is uncertain. Review image quality and treat this result cautiously.")

            if not predictions:
                st.error("Face was detected, but the model could not produce predictions.")
            else:
                if not emotion_error:
                    st.success("✅ Face analyzed successfully.")
                if any(pred.get("age_confidence") is not None and float(pred["age_confidence"]) < 60.0 for pred in predictions):
                    st.warning(
                        "Age estimate has low confidence. Glasses, pose, lighting, and older faces can cause errors; treat this value as an estimate."
                    )

                if emotion_error:
                    st.warning(f"{emotion_error} Age and gender results are available.")

                with st.container(key="single-analysis-layout"):
                    st.markdown(
                        """
                        <style>
                        .st-key-single-analysis-layout [data-testid="stHorizontalBlock"]:has(.st-key-single-left-panel) {
                            align-items: stretch !important;
                        }
                        .st-key-single-analysis-layout [data-testid="stColumn"]:has(.st-key-single-left-panel),
                        .st-key-single-analysis-layout [data-testid="stColumn"]:has(.st-key-single-right-panel) {
                            display: flex !important;
                            flex-direction: column !important;
                            align-self: stretch !important;
                            height: auto !important;
                            min-height: 100% !important;
                        }
                        .st-key-single-analysis-layout [data-testid="stColumn"]:has(.st-key-single-left-panel) > [data-testid="stVerticalBlock"],
                        .st-key-single-analysis-layout [data-testid="stColumn"]:has(.st-key-single-right-panel) > [data-testid="stVerticalBlock"],
                        .st-key-single-analysis-layout [data-testid="stLayoutWrapper"]:has(> .st-key-single-left-panel),
                        .st-key-single-analysis-layout [data-testid="stLayoutWrapper"]:has(> .st-key-single-right-panel) {
                            display: flex !important;
                            flex-direction: column !important;
                            flex: 1 1 auto !important;
                            height: 100% !important;
                        }
                        .st-key-single-left-panel,
                        .st-key-single-right-panel {
                            box-sizing: border-box;
                            flex: 1 1 auto !important;
                            height: 100% !important;
                            min-height: 360px !important;
                            padding: 14px 16px !important;
                            border: 1px solid var(--border-color, rgba(148, 163, 184, 0.34));
                            border-radius: 16px;
                            background: var(--card-bg, #14141F);
                            display: flex !important;
                            flex-direction: column !important;
                            justify-content: flex-start !important;
                            gap: 10px !important;
                        }
                        .st-key-single-image-stage,
                        .st-key-single-crop-stage {
                            background: rgba(11, 13, 23, 0.42);
                            border: 1px solid var(--border-subtle, rgba(148, 163, 184, 0.22));
                            border-radius: 12px;
                            padding: 10px;
                            box-sizing: border-box;
                            display: flex !important;
                            flex-direction: column !important;
                            align-items: center !important;
                            justify-content: center !important;
                            gap: 0 !important;
                            width: 100% !important;
                            min-width: 0 !important;
                        }
                        .st-key-single-image-stage {
                            flex: 1 1 auto !important;
                            min-height: 220px;
                        }
                        .st-key-single-crop-stage {
                            min-height: 144px;
                            height: auto;
                            flex-shrink: 0;
                        }
                        .stApp[data-theme="light"] .st-key-single-image-stage,
                        .stApp[data-theme="light"] .st-key-single-crop-stage {
                            background: #F8FAFC;
                        }
                        .st-key-single-image-stage > [data-testid="stLayoutWrapper"],
                        .st-key-single-crop-stage > [data-testid="stLayoutWrapper"],
                        .st-key-single-image-stage [data-testid="stElementContainer"],
                        .st-key-single-crop-stage [data-testid="stElementContainer"],
                        .st-key-single-image-stage [data-testid="stFullScreenFrame"],
                        .st-key-single-crop-stage [data-testid="stFullScreenFrame"],
                        .st-key-single-image-stage [data-testid="stFullScreenFrame"] > div,
                        .st-key-single-crop-stage [data-testid="stFullScreenFrame"] > div,
                        .st-key-single-image-stage [data-testid="stImage"],
                        .st-key-single-crop-stage [data-testid="stImage"],
                        .st-key-single-image-stage [data-testid="stImageContainer"],
                        .st-key-single-crop-stage [data-testid="stImageContainer"] {
                            display: flex !important;
                            align-items: center !important;
                            justify-content: center !important;
                            max-width: 100% !important;
                            min-width: 0 !important;
                            margin: 0 auto !important;
                        }
                        .st-key-single-image-stage > [data-testid="stLayoutWrapper"],
                        .st-key-single-crop-stage > [data-testid="stLayoutWrapper"],
                        .st-key-single-image-stage [data-testid="stElementContainer"],
                        .st-key-single-crop-stage [data-testid="stElementContainer"],
                        .st-key-single-image-stage [data-testid="stFullScreenFrame"],
                        .st-key-single-crop-stage [data-testid="stFullScreenFrame"] {
                            width: 100% !important;
                        }
                        .st-key-single-image-stage [data-testid="stFullScreenFrame"] > div,
                        .st-key-single-crop-stage [data-testid="stFullScreenFrame"] > div {
                            width: auto !important;
                        }
                        .st-key-single-analysis-layout [data-testid="stImage"] img {
                            display: block;
                            object-fit: contain !important;
                            border-radius: 10px !important;
                            margin: 0 auto !important;
                        }
                        .st-key-single-image-stage [data-testid="stImage"] img {
                            max-width: min(100%, 340px) !important;
                            max-height: 230px !important;
                            width: auto !important;
                            height: auto !important;
                        }
                        .st-key-single-crop-stage [data-testid="stImage"] img {
                            max-width: min(100%, 124px) !important;
                            max-height: 124px !important;
                            width: auto !important;
                            height: auto !important;
                        }
                        .single-details-grid {
                            display: grid;
                            grid-template-columns: 1fr 1fr;
                            gap: 14px;
                            margin-top: 4px;
                            width: 100%;
                        }
                        .single-details-col {
                            min-width: 0;
                        }
                        .single-details-col.is-emo {
                            padding-left: 14px;
                            border-left: 1px solid var(--border-subtle, rgba(148, 163, 184, 0.28));
                        }
                        .single-sub-head {
                            font-size: 13.5px;
                            font-weight: 700;
                            color: #A78BFA;
                            margin: 0 0 6px 0;
                        }
                        .single-kv-row {
                            display: flex;
                            justify-content: space-between;
                            align-items: center;
                            gap: 8px;
                            padding: 4px 0;
                            font-size: 13px;
                            border-bottom: 1px solid var(--border-subtle, rgba(148, 163, 184, 0.16));
                        }
                        .single-kv-lbl { color: var(--muted-text, #A0A0C2); }
                        .single-kv-val { font-weight: 600; color: var(--primary-text, #ECECF6); text-align: right; overflow-wrap: anywhere; }
                        .single-kv-note { font-size: 11.5px; color: var(--muted-text, #A0A0C2); margin-top: 6px; line-height: 1.4; }
                        @media (max-width: 850px) {
                            .st-key-single-left-panel,
                            .st-key-single-right-panel {
                                min-height: 0 !important;
                            }
                            .single-details-grid {
                                grid-template-columns: 1fr;
                            }
                            .single-details-col.is-emo {
                                padding: 10px 0 0 0;
                                border-left: 0;
                                border-top: 1px solid var(--border-subtle, rgba(148, 163, 184, 0.28));
                            }
                        }
                        </style>
                        """,
                        unsafe_allow_html=True,
                    )
                    image_column, details_column = st.columns(
                        [1, 1], gap="medium", wrap=True
                    )

                    with image_column:
                        with st.container(border=True, key="single-left-panel"):
                            st.markdown("#### 📷 Given Image")
                            with st.container(key="single-image-stage"):
                                _single_preview_uri = _html.escape(
                                    live_cam_image_to_data_uri(preview, format="JPEG"),
                                    quote=True,
                                )
                                render_html_block(
                                    f'<div data-testid="stImage" style="display:flex;justify-content:center;align-items:center;width:100%;">'
                                    f'<img src="{_single_preview_uri}" alt="Uploaded portrait with detected face bounding box" />'
                                    f'</div>'
                                )
                            st.caption("Green box shows the face used for prediction.")

                    with details_column:
                        with st.container(border=True, key="single-right-panel"):
                            st.markdown("#### ✂️ Cropped Face and Prediction Details")
                            for i, (crop_preview, pred) in enumerate(zip(crop_previews, predictions)):
                                with st.container(key="single-crop-stage"):
                                    _single_crop_uri = _html.escape(
                                        live_cam_image_to_data_uri(crop_preview, format="JPEG"),
                                        quote=True,
                                    )
                                    render_html_block(
                                        f'<div data-testid="stImage" style="display:flex;justify-content:center;align-items:center;width:100%;">'
                                        f'<img src="{_single_crop_uri}" alt="Cropped detected face" />'
                                        f'</div>'
                                    )

                                safe_gender = _html.escape(str(pred["gender"]), quote=True)
                                safe_gconf = _html.escape(gender_confidence_text(pred), quote=True)
                                safe_age = _html.escape(format_age_range_display(pred["age"]), quote=True)
                                safe_agroup = _html.escape(str(pred["age_group"]), quote=True)
                                safe_aconf = _html.escape(age_confidence_text(pred), quote=True)
                                note_parts = ["Visual estimates (±3 yr MAE guide). Scores reflect model output, not independent accuracy calibration."]
                                if pred.get("uncertain"):
                                    note_parts.append("Uncertain estimate.")
                                if pred.get("quality_flags"):
                                    note_parts.append(" · ".join(str(f) for f in pred["quality_flags"]))

                                if not include_emotion:
                                    emo_inner = '<div class="single-kv-note">Facial emotion estimation is turned off.</div>'
                                elif emotion_error:
                                    emo_inner = '<div class="single-kv-note">A facial emotion estimate is unavailable for this image.</div>'
                                elif i < len(emotion_results):
                                    emotion_result = emotion_results[i]
                                    probs = emotion_result.get("probabilities") or {}
                                    top3 = sorted(probs.items(), key=lambda item: item[1], reverse=True)[:3]
                                    top_str = " · ".join(f"{name.title()} {value*100:.1f}%" for name, value in top3)
                                    emo_inner = (
                                        f'<div class="single-kv-row"><span class="single-kv-lbl">🎭 Emotion</span>'
                                        f'<span class="single-kv-val">{_html.escape(str(emotion_result["emotion"]), quote=True)}</span></div>'
                                        f'<div class="single-kv-row"><span class="single-kv-lbl">🎯 Confidence</span>'
                                        f'<span class="single-kv-val">{_html.escape(format_confidence_display(emotion_result["confidence"]), quote=True)}</span></div>'
                                        + (f'<div class="single-kv-note">Top expressions: {_html.escape(top_str, quote=True)}</div>' if top_str else "")
                                    )
                                else:
                                    emo_inner = '<div class="single-kv-note">No facial emotion result is available for this face.</div>'

                                render_html_block(
                                    f"""
                                    <div class="single-details-grid">
                                        <div class="single-details-col">
                                            <div class="single-sub-head">Age & Gender</div>
                                            <div class="single-kv-row"><span class="single-kv-lbl">⚥ Gender</span><span class="single-kv-val">{safe_gender}</span></div>
                                            <div class="single-kv-row"><span class="single-kv-lbl">🎯 Gender Confidence</span><span class="single-kv-val">{safe_gconf}</span></div>
                                            <div class="single-kv-row"><span class="single-kv-lbl">🎂 Estimated Age (±3 yr MAE)</span><span class="single-kv-val">{safe_age}</span></div>
                                            <div class="single-kv-row"><span class="single-kv-lbl">👥 Age Group</span><span class="single-kv-val">{safe_agroup}</span></div>
                                            <div class="single-kv-row"><span class="single-kv-lbl">📊 Age Confidence</span><span class="single-kv-val">{safe_aconf}</span></div>
                                            <div class="single-kv-note">{_html.escape(" ".join(note_parts), quote=True)}</div>
                                        </div>
                                        <div class="single-details-col is-emo">
                                            <div class="single-sub-head">Facial Emotion</div>
                                            {emo_inner}
                                        </div>
                                    </div>
                                    """
                                )

                tech_lines = []
                if include_emotion and not emotion_error and emotion_results:
                    tech_lines.append(
                        f"Expression Model v1 · High-accuracy mode · {emotion_hash[:12]} · "
                        f"{emotion_results[0]['total_latency_ms']:.0f} ms total"
                    )
                for tidx, pitem in enumerate(predictions, start=1):
                    t_ms = pitem.get("timing_ms") or {}
                    if t_ms:
                        tech_lines.append(
                            f"Face {tidx}: decode {t_ms.get('decode', 0):.0f} ms · "
                            f"detection {t_ms.get('detection', 0):.0f} ms · "
                            f"face inference {t_ms.get('face_crop_and_prediction', 0):.0f} ms"
                        )
                if tech_lines:
                    with st.expander("Technical details", expanded=False):
                        for line in tech_lines:
                            st.caption(line)

                with st.container(key="single_export_row"):
                    export_col1, export_col2, export_col3, export_col4 = st.columns(4, gap="small")
                    export_col1.download_button("Annotated PNG", bundle["annotated_png"], "single_analysis_annotated.png", "image/png", key="single_export_png", width="stretch")
                    export_col2.download_button("Results CSV", bundle["export_csv"], "single_analysis_results.csv", "text/csv", key="single_export_csv", width="stretch")
                    export_col3.download_button("Results JSON", bundle["export_json"], "single_analysis_results.json", "application/json", key="single_export_json", width="stretch")
                    export_col4.download_button("PDF report", bundle["export_pdf"], "single_analysis_report.pdf", "application/pdf", key="single_export_pdf", width="stretch")

                state_strip_slot.markdown(
                    _render_state_strip_html("Results ready", f"Analyzed {len(predictions)} face cleanly.", "ready"),
                    unsafe_allow_html=True,
                )

                if include_emotion and emotion_results and not emotion_error:
                    save_key = hashlib.sha256(
                        uploaded_file.getvalue() + emotion_mode.encode("utf-8") + b"single_analyze"
                    ).hexdigest()
                    if st.session_state.get("last_saved_emotion_key") != save_key:
                        try:
                            save_emotion_history(
                                uploaded_file.getvalue(), emotion_results, emotion_mode,
                                analysis_id=get_analysis_id("Single Person", uploaded_file.getvalue()),
                            )
                            st.session_state["last_saved_emotion_key"] = save_key
                        except Exception:
                            st.warning("Emotion results are ready, but private emotion history could not be saved.")

                hist_save_key = hashlib.sha256(
                    uploaded_file.getvalue() + b":single_hist:" + str(selected_backend).encode("utf-8")
                ).hexdigest()
                if st.session_state.get("last_saved_single_history_key") != hist_save_key:
                    saved_id = save_history(
                        uploaded_file.name,
                        "Single Person",
                        predictions,
                        image_data=uploaded_file.getvalue()
                    )
                    if saved_id is not None or not st.session_state.get("keep_history", True):
                        st.session_state["last_saved_single_history_key"] = hist_save_key


_GROUP_JOB_REGISTRY = {}
_GROUP_JOB_LOCK = threading.Lock()


def _cancel_group_job_by_id(job_id: str | None) -> None:
    if not job_id:
        return
    with _GROUP_JOB_LOCK:
        job = _GROUP_JOB_REGISTRY.get(job_id)
        if job is not None:
            job["cancel"].set()


def _on_cancel_group_analysis() -> None:
    job_id = st.session_state.pop("_group_active_job_id", None)
    _cancel_group_job_by_id(job_id)
    st.session_state.pop("_group_active_bundle_key", None)
    st.session_state["_group_running"] = False
    st.session_state.pop("group_analyzed_file_key", None)
    st.session_state.pop("_cached_group_bundle", None)
    st.session_state["_group_cancelled_notice"] = (
        "Group analysis cancelled. Your image is still loaded — click ▶ Analyze Group when ready."
    )


def _on_retry_group_analysis(file_key: str | None) -> None:
    _clear_all_streamlit_model_caches(only_if_errored=True)
    job_id = st.session_state.pop("_group_active_job_id", None)
    _cancel_group_job_by_id(job_id)
    st.session_state.pop("_group_active_bundle_key", None)
    st.session_state.pop("_group_last_error", None)
    st.session_state.pop("_group_cancelled_notice", None)
    st.session_state.pop("_cached_group_bundle", None)
    st.session_state["_group_running"] = False
    st.session_state["group_cards_page"] = 1
    if file_key:
        st.session_state["group_analyzed_file_key"] = file_key


def _step_group_cards_page(delta: int, total_pages: int) -> None:
    cur = int(st.session_state.get("group_cards_page", 1))
    st.session_state["group_cards_page"] = max(1, min(int(total_pages), cur + int(delta)))


def _render_group_progress_html(
    stage_key: str,
    done: int,
    total: int,
    message: str,
    elapsed_s: float = 0.0,
) -> str:
    """Render accessible native <progress> card with determinate & indeterminate states."""
    is_determinate = stage_key in ("analyzing", "emotion", "building") and total > 0
    if stage_key == "building":
        pct = 98
        progress_tag = '<progress id="group-analysis-progress" class="group-native-progress" value="98" max="100"></progress>'
        meta_txt = "Finalizing outputs…"
    elif is_determinate:
        safe_val = max(0, min(int(done), int(total)))
        pct = int(round((safe_val / float(max(1, total))) * 100.0))
        progress_tag = f'<progress id="group-analysis-progress" class="group-native-progress" value="{safe_val}" max="{int(total)}"></progress>'
        meta_txt = f"{safe_val} / {int(total)} faces ({pct}%)"
    else:
        progress_tag = '<progress id="group-analysis-progress" class="group-native-progress"></progress>'
        meta_txt = "Scanning image…"

    safe_msg = _html.escape(str(message or "Processing…"), quote=True)
    safe_meta = _html.escape(meta_txt, quote=True)
    elapsed_txt = f"{elapsed_s:.0f}s elapsed" if elapsed_s >= 1.0 else "Starting…"
    return clean_html_string(f"""
    <style>
    .group-progress-card {{
        background: var(--card-bg, #14141F);
        border: 1px solid var(--border-color, rgba(139, 92, 246, 0.36));
        border-radius: 16px;
        padding: 22px 24px;
        margin: 10px 0 14px 0;
        display: flex;
        flex-direction: column;
        gap: 12px;
        box-shadow: 0 6px 24px rgba(0, 0, 0, 0.18);
    }}
    .stApp[data-theme="light"] .group-progress-card {{
        background: #FFFFFF;
        border-color: #DDD6FE;
        box-shadow: 0 4px 18px rgba(109, 40, 217, 0.08);
    }}
    .group-progress-header {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 12px;
        flex-wrap: wrap;
    }}
    .group-progress-label {{
        font-size: 15px;
        font-weight: 700;
        color: var(--primary-text, #ECECF6);
        margin: 0;
    }}
    .stApp[data-theme="light"] .group-progress-label {{
        color: #1A1633;
    }}
    .group-progress-meta {{
        font-size: 13px;
        font-weight: 600;
        color: #C4B5FD;
    }}
    .stApp[data-theme="light"] .group-progress-meta {{
        color: #5B21B6;
    }}
    .group-native-progress {{
        appearance: none;
        border: 0 solid;
        overflow: clip;
        inline-size: 100%;
        block-size: 12px;
        --progress-bar-radius: 1e5px;
        --progress-bar-track: rgba(139, 92, 246, 0.18);
        --progress-bar-fill: linear-gradient(90deg, #7C3AED 0%, #A78BFA 100%);
        --progress-bar-indeterminate-size: 30%;
        --progress-bar-indeterminate-animation-duration: 1.5s;
        border-radius: var(--progress-bar-radius);
        background: var(--progress-bar-track);
        box-shadow: inset 0 1px 2px rgb(0 0 0 / 0.14);
        container-type: inline-size;
    }}
    .stApp[data-theme="light"] .group-native-progress {{
        --progress-bar-track: #E9E5FA;
        --progress-bar-fill: linear-gradient(90deg, #6D28D9 0%, #8B5CF6 100%);
        box-shadow: inset 0 1px 2px rgb(26 22 51 / 0.08);
    }}
    @media (prefers-reduced-motion: reduce) {{
        .group-native-progress {{
            --progress-bar-indeterminate-animation-duration: 10s;
        }}
    }}
    .group-native-progress:indeterminate {{
        --progress-bar-animation: group-progress-indeterminate var(--progress-bar-indeterminate-animation-duration) infinite linear;
    }}
    .group-native-progress:dir(rtl):indeterminate {{
        --progress-bar-animation: group-progress-indeterminate var(--progress-bar-indeterminate-animation-duration) infinite linear reverse;
    }}
    .group-native-progress::-webkit-progress-bar {{
        background: transparent;
    }}
    .group-native-progress::-webkit-progress-value {{
        background: var(--progress-bar-fill);
        border-radius: var(--progress-bar-radius);
        transition: inline-size 0.25s ease;
        animation: var(--progress-bar-animation, revert-rule);
    }}
    .group-native-progress::-moz-progress-bar {{
        background: var(--progress-bar-fill);
        border-radius: var(--progress-bar-radius);
        transition: inline-size 0.25s ease;
        animation: var(--progress-bar-animation, revert-rule);
    }}
    @keyframes group-progress-indeterminate {{
        from, to {{
            inline-size: var(--progress-bar-indeterminate-size);
            margin-right: auto;
        }}
        from {{ translate: -100%; }}
        to {{ translate: 100cqi; }}
    }}
    .group-progress-footer {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-size: 12.5px;
        color: var(--secondary-text, #A0A0C2);
    }}
    .stApp[data-theme="light"] .group-progress-footer {{
        color: #4B4A63;
    }}
    </style>
    <div class="group-progress-card">
        <div class="group-progress-header">
            <label for="group-analysis-progress" class="group-progress-label" role="status" aria-live="polite">{safe_msg}</label>
            <span class="group-progress-meta">{safe_meta}</span>
        </div>
        {progress_tag}
        <div class="group-progress-footer">
            <span>Runs locally on CPU with automatic timeout protection</span>
            <span>{elapsed_txt}</span>
        </div>
    </div>
    """)


def render_group_analysis():
    render_page_header("Analyze / Group Analysis", sep="/")

    col_back, _ = st.columns([1, 5])
    with col_back:
        st.button("← Back to Analyze", key="group_back_btn", on_click=_on_back_to_hub)

    with st.container(key="group_hero"):
        st.markdown(
            """
            <div class="analyze-page-header">
                <div class="analyze-hero-wave"></div>
                <div class="analyze-title-row">
                    <div class="analyze-title-icon-badge">
                        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" class="analyze-search-svg">
                            <path d="M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2"></path>
                            <circle cx="9" cy="7" r="4"></circle>
                            <path d="M23 21v-2a4 4 0 0 0-3-3.87"></path>
                            <path d="M16 3.13a4 4 0 0 1 0 7.75"></path>
                        </svg>
                    </div>
                    <h1 class="analyze-header-title">Group <span class="av-hero-accent">Analysis</span></h1>
                </div>
                <p class="analyze-header-desc">
                    Upload a group photo or crowd image. Our face detection system detects all faces, presents demographic distributions, and generates individual analysis cards.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with st.container(key="group_upload_card", border=True):
        st.markdown(
            """
            <div class="analyze-upload-card-header">
                <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class="analyze-card-svg">
                    <rect width="18" height="18" x="3" y="3" rx="2" ry="2"></rect>
                    <circle cx="8.5" cy="8.5" r="1.5"></circle>
                    <polyline points="21 15 16 10 5 21"></polyline>
                </svg>
                <span class="analyze-upload-card-title">Upload Group Image</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        _group_seq = st.session_state.get("group_uploader_seq", 0)
        uploaded_file = st.file_uploader(
            "Upload Group Image",
            type=["jpg", "jpeg", "png", "webp"],
            key=f"group_image_uploader_{_group_seq}",
            label_visibility="collapsed",
        )

        if not st.session_state.get("_user_touched_group_expr"):
            st.session_state["group_include_emotion"] = st.session_state.get("expr_default", False)
        include_emotion = st.checkbox(
            "Also estimate facial expression",
            key="group_include_emotion",
            on_change=lambda: st.session_state.update({"_user_touched_group_expr": True}),
        )
        emotion_mode = EMOTION_STANDARD
        if include_emotion:
            st.caption("Expression estimates use Fast group mode.")

        group_is_running = bool(st.session_state.get("_group_running", False))
        analyze_clicked = st.button(
            "▶ Analyze Group",
            type="primary",
            disabled=(uploaded_file is None or group_is_running),
            width="stretch",
            key="btn_run_group_analysis",
        )

    file_key = (
        f"{getattr(uploaded_file, 'file_id', getattr(uploaded_file, 'name', ''))}:{getattr(uploaded_file, 'size', 0)}"
        if uploaded_file
        else None
    )
    if st.session_state.get("_group_last_file_key") != file_key:
        _cancel_group_job_by_id(st.session_state.pop("_group_active_job_id", None))
        st.session_state.pop("_group_active_bundle_key", None)
        st.session_state["_group_last_file_key"] = file_key
        st.session_state.pop("group_analyzed_file_key", None)
        st.session_state.pop("_cached_group_bundle", None)
        st.session_state.pop("_group_last_error", None)
        st.session_state.pop("_group_cancelled_notice", None)
        st.session_state["group_cards_page"] = 1
        st.session_state["_group_running"] = False

    if analyze_clicked and uploaded_file is not None and not group_is_running:
        st.session_state["group_analyzed_file_key"] = file_key
        st.session_state.pop("_group_last_error", None)
        st.session_state.pop("_group_cancelled_notice", None)
        st.session_state["group_cards_page"] = 1
    elif uploaded_file is None:
        _cancel_group_job_by_id(st.session_state.pop("_group_active_job_id", None))
        st.session_state.pop("_group_active_bundle_key", None)
        st.session_state.pop("group_analyzed_file_key", None)
        st.session_state.pop("_cached_group_bundle", None)
        st.session_state.pop("_group_last_error", None)
        st.session_state.pop("_group_cancelled_notice", None)
        st.session_state["group_cards_page"] = 1
        st.session_state["_group_running"] = False

    with st.container(key="group_status_card", border=False):
        group_state_strip_slot = st.empty()
        cancel_placeholder = st.empty()
        results_placeholder = st.empty()

    should_run_analysis = uploaded_file is not None and (
        analyze_clicked or st.session_state.get("group_analyzed_file_key") == file_key
    )

    if uploaded_file is None:
        group_state_strip_slot.markdown(
            _render_state_strip_html("Waiting for input", "Upload a group image to begin Group Analysis.", "waiting"),
            unsafe_allow_html=True,
        )
        results_placeholder.markdown(
            render_empty_results_card_html(
                "Waiting for image input",
                "Upload a group photo above and click ▶ Analyze Group to detect faces and demographic distributions.",
            ),
            unsafe_allow_html=True,
        )
    elif not should_run_analysis:
        prev_err = st.session_state.get("_group_last_error")
        cancelled_msg = st.session_state.get("_group_cancelled_notice")
        if prev_err:
            err_kind, err_msg = prev_err
            pill_lbl = "No face found" if err_kind == "no_face" else "Error"
            group_state_strip_slot.markdown(
                _render_state_strip_html(pill_lbl, err_msg, "error"),
                unsafe_allow_html=True,
            )
            with results_placeholder.container():
                render_html_block(
                    render_error_results_card_html(
                        "No face detected" if err_kind == "no_face" else "Group analysis could not complete",
                        err_msg,
                    )
                )
                st.button(
                    "Retry analysis",
                    key="group_retry_btn",
                    type="primary",
                    on_click=_on_retry_group_analysis,
                    args=(file_key,),
                )
        elif cancelled_msg:
            group_state_strip_slot.markdown(
                _render_state_strip_html("Cancelled", cancelled_msg, "uploaded"),
                unsafe_allow_html=True,
            )
            results_placeholder.markdown(
                render_empty_results_card_html(
                    "Analysis cancelled",
                    cancelled_msg,
                ),
                unsafe_allow_html=True,
            )
        else:
            fname = getattr(uploaded_file, "name", "image")
            group_state_strip_slot.markdown(
                _render_state_strip_html("Image uploaded", f"Ready to analyze {fname}. Click ▶ Analyze Group below.", "uploaded"),
                unsafe_allow_html=True,
            )
            results_placeholder.markdown(
                render_empty_results_card_html(
                    "Image uploaded — ready to analyze",
                    f"Loaded {fname}. Click ▶ Analyze Group above to detect faces and estimate age and gender.",
                ),
                unsafe_allow_html=True,
            )

    if should_run_analysis:
        bundle = None
        bundle_key = f"{file_key}_{selected_backend}_{include_emotion}_{emotion_mode}_group"
        cached_bundle = st.session_state.get("_cached_group_bundle")

        if not analyze_clicked and cached_bundle and cached_bundle.get("key") == bundle_key:
            bundle = cached_bundle
        else:
            active_job_id = st.session_state.get("_group_active_job_id")
            active_bundle_key = st.session_state.get("_group_active_bundle_key")
            with _GROUP_JOB_LOCK:
                job = _GROUP_JOB_REGISTRY.get(active_job_id) if (active_job_id and active_bundle_key == bundle_key) else None

            if job is None:
                _cancel_group_job_by_id(active_job_id)
                job_id = str(uuid.uuid4())
                cancel_event = threading.Event()
                raw_image_bytes = uploaded_file.getvalue()
                job = {
                    "id": job_id,
                    "cancel": cancel_event,
                    "stage": "detecting",
                    "done": 0,
                    "total": 1,
                    "message": "Detecting faces…",
                    "finished": False,
                    "bundle": None,
                    "status_kind": None,
                    "err_msg": None,
                    "started_at": time.monotonic(),
                }
                with _GROUP_JOB_LOCK:
                    if len(_GROUP_JOB_REGISTRY) > 16:
                        stale_ids = [jid for jid, item in _GROUP_JOB_REGISTRY.items() if item.get("finished")]
                        for stale_id in stale_ids[:8]:
                            _GROUP_JOB_REGISTRY.pop(stale_id, None)
                    _GROUP_JOB_REGISTRY[job_id] = job
                st.session_state["_group_active_job_id"] = job_id
                st.session_state["_group_active_bundle_key"] = bundle_key

                def _worker():
                    try:
                        def _on_progress(stage_key, done_cnt, total_cnt, msg_text):
                            with _GROUP_JOB_LOCK:
                                job["stage"] = stage_key
                                job["done"] = int(done_cnt)
                                job["total"] = int(total_cnt)
                                job["message"] = str(msg_text)

                        res_bundle, res_status, res_err = run_group_analysis_job(
                            image_bytes=raw_image_bytes,
                            selected_backend=selected_backend,
                            include_emotion=include_emotion,
                            emotion_mode=emotion_mode,
                            time_budget_s=JOB_TIME_BUDGET_S,
                            max_faces=MAX_FACES,
                            batch_size=BATCH_SIZE,
                            max_detect_side=MAX_DETECT_SIDE,
                            thumb_size=THUMB_SIZE,
                            cancel_check=cancel_event.is_set,
                            progress_cb=_on_progress,
                            draw_fn=draw_detections,
                            root=BASE_DIR,
                            registry=MODEL_REGISTRY,
                        )
                        with _GROUP_JOB_LOCK:
                            job["bundle"] = res_bundle
                            job["status_kind"] = res_status
                            job["err_msg"] = res_err
                            job["finished"] = True
                    except Exception as exc:
                        LOGGER.error("group_worker_failed error_type=%s", type(exc).__name__, exc_info=True)
                        with _GROUP_JOB_LOCK:
                            job["bundle"] = None
                            job["status_kind"] = "error"
                            job["err_msg"] = "Group analysis encountered an unexpected processing error. Please try again."
                            job["finished"] = True

                threading.Thread(target=_worker, name=f"group-job-{job_id[:8]}", daemon=True).start()

            st.session_state["_group_running"] = True
            with cancel_placeholder.container():
                st.button(
                    "Cancel",
                    key="group_cancel_btn",
                    type="secondary",
                    on_click=_on_cancel_group_analysis,
                )

            try:
                while True:
                    with _GROUP_JOB_LOCK:
                        snapshot = dict(job)
                    if snapshot["cancel"].is_set() and not snapshot["finished"]:
                        snapshot["status_kind"] = "cancelled"
                        snapshot["finished"] = True
                        break
                    if snapshot["finished"]:
                        break
                    elapsed = max(0.0, time.monotonic() - float(snapshot["started_at"]))
                    results_placeholder.markdown(
                        '<div class="av-processing-lock" aria-busy="true">'
                        + _render_group_progress_html(
                            snapshot["stage"],
                            snapshot["done"],
                            snapshot["total"],
                            snapshot["message"],
                            elapsed_s=elapsed,
                        )
                        + "</div>",
                        unsafe_allow_html=True,
                    )
                    group_state_strip_slot.empty()
                    time.sleep(0.25)

                cancel_placeholder.empty()
                finished_job_id = st.session_state.pop("_group_active_job_id", None)
                st.session_state.pop("_group_active_bundle_key", None)
                if finished_job_id:
                    with _GROUP_JOB_LOCK:
                        _GROUP_JOB_REGISTRY.pop(finished_job_id, None)

                result_bundle = snapshot["bundle"]
                status_kind = snapshot["status_kind"]
                err_msg = snapshot["err_msg"]

                if status_kind == "cancelled":
                    st.session_state.pop("group_analyzed_file_key", None)
                    st.session_state.pop("_cached_group_bundle", None)
                    st.session_state["_group_cancelled_notice"] = err_msg or "Analysis cancelled."
                    group_state_strip_slot.markdown(
                        _render_state_strip_html("Cancelled", st.session_state["_group_cancelled_notice"], "uploaded"),
                        unsafe_allow_html=True,
                    )
                    results_placeholder.markdown(
                        render_empty_results_card_html(
                            "Analysis cancelled",
                            st.session_state["_group_cancelled_notice"],
                        ),
                        unsafe_allow_html=True,
                    )
                    return

                if status_kind != "results" or result_bundle is None:
                    st.session_state.pop("group_analyzed_file_key", None)
                    st.session_state.pop("_cached_group_bundle", None)
                    st.session_state["_group_last_error"] = (status_kind, err_msg)
                    group_state_strip_slot.markdown(
                        _render_state_strip_html("No face found" if status_kind == "no_face" else "Error", err_msg or "Analysis failed.", "error"),
                        unsafe_allow_html=True,
                    )
                    with results_placeholder.container():
                        render_html_block(
                            render_error_results_card_html(
                                "No face detected" if status_kind == "no_face" else "Group analysis could not complete",
                                err_msg or "Analysis failed.",
                            )
                        )
                        st.button(
                            "Retry analysis",
                            key="group_retry_btn",
                            type="primary",
                            on_click=_on_retry_group_analysis,
                            args=(file_key,),
                        )
                    return

                result_bundle["key"] = bundle_key
                bundle = result_bundle
                st.session_state["_cached_group_bundle"] = bundle
                st.session_state["_scroll_group_results"] = True
                st.session_state["group_cards_page"] = 1
            finally:
                st.session_state["_group_running"] = False

        if bundle is None:
            return

        group_state_strip_slot.empty()
        with results_placeholder.container():
            st.markdown(
                '<style>.st-key-group_completed_results:not(:has(.av-group-complete)) {visibility:hidden;}'
                '.st-key-group_completed_results:not(:has(.av-group-complete)) > div {max-height:0;overflow:hidden;}'
                '.st-key-page_root_analyze_group:has(.av-group-complete) [data-testid="stElementContainer"]:has(.av-group-preparing) {display:none;}</style>'
                '<div class="av-group-preparing">'
                + render_result_skeleton_html("group", "Preparing results…") + '</div>',
                unsafe_allow_html=True,
            )
            with st.container(key="group_completed_results"):
                st.markdown('<div id="analysis-results-anchor"></div>', unsafe_allow_html=True)
                if st.session_state.pop("_scroll_group_results", False):
                    _safe_html_bridge(
                        "<script>try{setTimeout(()=>{const a=window.parent.document.getElementById('analysis-results-anchor');if(a)a.scrollIntoView({behavior:'smooth',block:'start'});},80);}catch(e){}</script>",
                        height=0,
                    )
                # Extract compact pre-rendered items from bundle
                predicted_boxes = bundle["predicted_boxes"]
                predictions = bundle["predictions"]
                crop_uris = bundle["crop_uris"]
                preview = bundle["preview_image"]
                image_flags = bundle["image_flags"]
                emotion_results = bundle["emotion_results"]
                emotion_hash = bundle["emotion_hash"]
                emotion_error = bundle["emotion_error"]

                if bundle.get("truncated"):
                    total_det = bundle.get("total_detected")
                    cap_faces = bundle.get("max_faces", MAX_FACES)
                    if total_det:
                        st.warning(f"Detected {total_det} faces — analyzing the {cap_faces} largest faces.")
                    else:
                        st.warning(f"More than {cap_faces} faces were detected. Only the {cap_faces} largest faces will be analyzed.")
                for warn_msg in bundle.get("warnings", []):
                    st.warning(warn_msg)
                for hint in image_flags:
                    st.warning(hint)

                if not predictions:
                    st.error("Faces were detected, but the model could not produce predictions.")
                else:
                    _ensure_pandas()
                    count = len(predictions)
                    if not emotion_error:
                        st.success(f"✅ {count} face(s) analyzed successfully.")
                    summary_columns = st.columns(4)
                    summary_columns[0].metric("Faces", count)
                    summary_columns[1].metric("Mean estimated age", f"{np.mean([item['age'] for item in predictions]):.1f}")
                    summary_columns[2].metric("Male estimates", sum(item.get("gender") == "Male" for item in predictions))
                    summary_columns[3].metric("Uncertain", sum(bool(item.get("uncertain")) for item in predictions))
                    age_groups = pd.Series([item.get("age_group", "Unknown") for item in predictions]).value_counts().sort_index()
                    if any(pred.get("age_confidence") is not None and float(pred["age_confidence"]) < 60.0 for pred in predictions):
                        st.warning(
                            "Some age estimates have low confidence. Glasses, pose, lighting, and older faces can cause large errors; treat these values as estimates."
                        )

                    if emotion_error:
                        st.warning(f"{emotion_error} Age and gender results are available for analyzed faces.")

                    age_chart_column, expression_chart_column = st.columns(2, gap="medium", wrap=True)
                    with age_chart_column:
                        with st.container(border=True, height=460):
                            st.subheader("Age-group Distribution")
                            age_chart_groups = age_groups.rename(index=lambda category: str(category).replace("-", "–"))
                            ordered_bins = ["0–9", "10–19", "20–29", "30–39", "40–49", "50–59", "60–69", "70–79", "80–89", "90–99"]
                            render_distribution_chart(age_chart_groups, ordered_bins, show_empty_bins=True)
                    with expression_chart_column:
                        with st.container(border=True, height=460):
                            st.subheader("Expression Distribution")
                            if include_emotion and not emotion_error and emotion_results:
                                emotion_counts = pd.Series(
                                    [str(item.get("emotion", "Unknown")).title() for item in emotion_results]
                                ).value_counts()
                                render_distribution_chart(
                                    emotion_counts, ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]
                                )
                            elif not include_emotion:
                                render_html_block(
                                    render_empty_results_card_html(
                                        "Expression estimates off",
                                        "Enable \"Also estimate facial expression\" before running analysis to see expression counts.",
                                    )
                                )
                            elif emotion_error:
                                render_html_block(
                                    render_empty_results_card_html(
                                        "Expression estimates unavailable",
                                        "Expression counts are unavailable because expression analysis could not finish.",
                                    )
                                )
                            else:
                                render_html_block(
                                    render_empty_results_card_html(
                                        "No expression results",
                                        "No expression results are available for this image.",
                                    )
                                )

                    st.subheader("📷 Given Image")
                    _group_preview_uri = _html.escape(
                        live_cam_image_to_data_uri(preview, format="JPEG"),
                        quote=True,
                    )
                    with st.container(horizontal_alignment="center"):
                        render_html_block(
                            f'<div data-testid="stImage" style="display:flex;justify-content:center;align-items:center;width:100%;">'
                            f'<img src="{_group_preview_uri}" alt="Group photo with detected face bounding boxes" '
                            f'style="display:block;max-width:min(100%, {max(1, int(preview.width))}px);max-height:540px;width:auto;height:auto;object-fit:contain;border-radius:12px;margin:0 auto;" />'
                            f'</div>'
                        )
                    st.caption("Green boxes show the faces used for prediction.")

                    st.divider()
                    st.subheader("✂️ Face Analysis Results")
                    total_pages = max(1, (count + CARDS_PER_PAGE - 1) // CARDS_PER_PAGE)
                    current_page = max(1, min(total_pages, int(st.session_state.get("group_cards_page", 1))))
                    st.session_state["group_cards_page"] = current_page
                    start_idx = (current_page - 1) * CARDS_PER_PAGE
                    end_idx = min(count, start_idx + CARDS_PER_PAGE)
                    st.info(f"Total Faces: {count} · Showing faces {start_idx + 1}–{end_idx}")
                    card_background = "var(--card-bg, #FFFFFF)" if theme_preference == "Light" else "var(--card-bg, #14141F)"
                    card_text = "var(--primary-text, #192447)" if theme_preference == "Light" else "var(--primary-text, #ECECF6)"
                    badge_bg = "rgba(124, 58, 237, 0.12)" if theme_preference == "Light" else "rgba(139, 92, 246, 0.18)"
                    badge_fg = "#5B21B6" if theme_preference == "Light" else "#C4B5FD"
                    thumb_bg = "#F8FAFC" if theme_preference == "Light" else "#0B0D17"
                    grid_cls = "group-faces-grid is-single-face" if count == 1 else "group-faces-grid"
                    cards_html_parts = []
                    for i in range(start_idx, end_idx):
                        crop_uri = crop_uris[i]
                        pred = predictions[i]
                        safe_gender = _html.escape(str(pred["gender"]), quote=True)
                        safe_gconf = _html.escape(gender_confidence_text(pred), quote=True)
                        safe_age_range = _html.escape(format_age_range_display(pred['age']), quote=True)
                        safe_age_group = _html.escape(str(pred["age_group"]), quote=True)
                        safe_aconf = _html.escape(age_confidence_text(pred), quote=True)
                        note_bits = []
                        if pred.get("uncertain"):
                            note_bits.append("Uncertain estimate")
                        if pred.get("quality_flags"):
                            note_bits.extend(str(f) for f in pred["quality_flags"])
                        notes_html = (
                            f'<div class="group-card-notes">{_html.escape(" · ".join(note_bits), quote=True)}</div>'
                            if note_bits
                            else ""
                        )
                        if include_emotion and not emotion_error and i < len(emotion_results):
                            emotion_result = emotion_results[i]
                            top3 = sorted(
                                emotion_result.get("probabilities", {}).items(),
                                key=lambda item: item[1],
                                reverse=True,
                            )[:3]
                            top_expression_text = " · ".join(f"{name.title()} {value * 100:.1f}%" for name, value in top3) or "Unavailable"
                            emo_block = (
                                f'<div class="group-section-heading" style="margin-top:10px">Facial Emotion</div>'
                                f'<div class="group-detail-row"><span class="group-detail-label">Facial emotion</span>'
                                f'<span class="group-detail-value">{_html.escape(str(emotion_result["emotion"]), quote=True)}</span></div>'
                                f'<div class="group-detail-row"><span class="group-detail-label">Expression confidence</span>'
                                f'<span class="group-detail-value">{_html.escape(format_confidence_display(emotion_result["confidence"]), quote=True)}</span></div>'
                                f'<div class="group-emotion-list"><b>Top expressions:</b> {_html.escape(top_expression_text, quote=True)}</div>'
                            )
                        elif emotion_error:
                            emo_block = (
                                '<div class="group-section-heading" style="margin-top:10px">Facial Emotion</div>'
                                '<div class="group-card-notes">Expression estimate unavailable</div>'
                            )
                        else:
                            emo_block = (
                                '<div class="group-section-heading" style="margin-top:10px">Facial Emotion</div>'
                                '<div class="group-card-notes">Facial emotion estimation is turned off.</div>'
                            )

                        cards_html_parts.append(
                            f'<article class="group-face-grid-card" id="group-face-card-{i + 1}">'
                            f'<div class="group-card-inner">'
                            f'<div class="group-card-media">'
                            f'<div class="group-card-thumb-frame">'
                            f'<img src="{crop_uri}" alt="Face {i + 1}" />'
                            f'</div>'
                            f'<div class="group-face-label">Face {i + 1}</div>'
                            f'</div>'
                            f'<div class="group-card-details">'
                            f'<div class="group-section-heading">Personal Details</div>'
                            f'<div class="group-detail-row"><span class="group-detail-label">Gender</span><span class="group-gender-badge">{safe_gender}</span></div>'
                            f'<div class="group-detail-row"><span class="group-detail-label">Gender confidence</span><span class="group-detail-value">{safe_gconf}</span></div>'
                            f'<div class="group-detail-row"><span class="group-detail-label">Estimated age</span><span class="group-detail-value">{safe_age_range}</span></div>'
                            f'<div class="group-detail-row"><span class="group-detail-label">Age group</span><span class="group-detail-value">{safe_age_group}</span></div>'
                            f'<div class="group-detail-row"><span class="group-detail-label">Age confidence</span><span class="group-detail-value">{safe_aconf}</span></div>'
                            f'{notes_html}'
                            f'{emo_block}'
                            f'</div>'
                            f'</div>'
                            f'</article>'
                        )

                    grid_css = f"""
                    <style>
                    .group-faces-grid {{
                        display: grid;
                        grid-template-columns: repeat(2, minmax(0, 1fr));
                        gap: 16px;
                        align-items: stretch;
                        width: 100%;
                        margin: 8px 0 18px 0;
                        box-sizing: border-box;
                    }}
                    .group-faces-grid.is-single-face {{
                        grid-template-columns: minmax(min(100%, 340px), 640px);
                    }}
                    @media (max-width: 900px) {{
                        .group-faces-grid {{ grid-template-columns: minmax(0, 1fr); }}
                    }}
                    .group-face-grid-card {{
                        box-sizing: border-box;
                        height: 100%;
                        padding: 14px;
                        background: {card_background};
                        color: {card_text};
                        border: 1px solid var(--border-color, rgba(139, 92, 246, .36));
                        border-radius: 14px;
                        display: flex;
                        flex-direction: column;
                    }}
                    .group-card-inner {{
                        display: flex;
                        flex-direction: row;
                        gap: 14px;
                        align-items: stretch;
                        flex: 1 1 auto;
                        min-width: 0;
                    }}
                    .group-card-media {{
                        width: 112px;
                        flex-shrink: 0;
                        display: flex;
                        flex-direction: column;
                        align-items: center;
                    }}
                    .group-card-thumb-frame {{
                        width: 112px;
                        height: 112px;
                        border-radius: 10px;
                        background: {thumb_bg};
                        border: 1px solid var(--border-subtle, rgba(148, 163, 184, .22));
                        overflow: hidden;
                        display: flex;
                        align-items: center;
                        justify-content: center;
                    }}
                    .group-card-thumb-frame img {{
                        width: 100%;
                        height: 100%;
                        object-fit: cover;
                        display: block;
                    }}
                    .group-card-details {{
                        flex: 1 1 auto;
                        min-width: 0;
                        display: flex;
                        flex-direction: column;
                    }}
                    .group-face-label {{ margin-top: 8px; text-align: center; font-weight: 700; font-size: 13.5px; color: {card_text}; }}
                    .group-section-heading {{ margin: 0 0 6px 0; color: #8B5CF6; font-size: 13.5px; font-weight: 700; }}
                    .group-detail-row {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; padding: 4px 0; font-size: 13px; border-bottom: 1px solid var(--border-subtle, rgba(148, 163, 184, .18)); }}
                    .group-detail-label {{ color: var(--muted-text, #A0A0C2); }}
                    .group-detail-value {{ text-align: right; font-weight: 600; color: {card_text}; overflow-wrap: anywhere; }}
                    .group-gender-badge {{ display: inline-block; padding: 2px 10px; color: {badge_fg}; background: {badge_bg}; border: 1px solid rgba(139, 92, 246, 0.30); border-radius: 999px; font-weight: 700; font-size: 12.5px; }}
                    .group-emotion-list {{ font-size: 12.5px; line-height: 1.45; margin-top: 4px; overflow-wrap: anywhere; color: {card_text}; }}
                    .group-card-notes {{ font-size: 12px; color: var(--muted-text, #A0A0C2); margin-top: 4px; line-height: 1.4; }}
                    @media (max-width: 440px) {{
                        .group-card-inner {{ flex-direction: column; }}
                        .group-card-media {{ width: 100%; }}
                    }}
                    </style>
                    """
                    render_html_block(grid_css + f'<div class="{grid_cls}">' + "".join(cards_html_parts) + "</div>")

                    if total_pages > 1:
                        pag_c1, pag_c2, pag_c3 = st.columns([1, 2, 1], vertical_alignment="center")
                        with pag_c1:
                            st.button(
                                "← Previous",
                                key=f"group_page_prev_{bundle_key}",
                                disabled=(current_page <= 1),
                                on_click=_step_group_cards_page,
                                args=(-1, total_pages),
                                width="stretch",
                            )
                        with pag_c2:
                            st.markdown(
                                f'<div style="text-align:center;font-weight:600;font-size:13.5px;">Page {current_page} of {total_pages} ({count} faces)</div>',
                                unsafe_allow_html=True,
                            )
                        with pag_c3:
                            st.button(
                                "Next →",
                                key=f"group_page_next_{bundle_key}",
                                disabled=(current_page >= total_pages),
                                on_click=_step_group_cards_page,
                                args=(1, total_pages),
                                width="stretch",
                            )

                    group_tech_lines = []
                    if include_emotion and not emotion_error and emotion_results:
                        group_tech_lines.append(
                            f"Expression Model v1 · Fast group mode · {emotion_hash[:12]} · "
                            f"{emotion_results[0]['total_latency_ms']:.0f} ms total"
                        )
                    for gidx in range(start_idx, end_idx):
                        gtiming = predictions[gidx].get("timing_ms") or {}
                        if gtiming:
                            group_tech_lines.append(
                                f"Face {gidx + 1}: decode {gtiming.get('decode', 0):.0f} ms · "
                                f"detection {gtiming.get('detection', 0):.0f} ms · "
                                f"face inference {gtiming.get('face_crop_and_prediction', 0):.0f} ms"
                            )
                    if group_tech_lines:
                        with st.expander("Technical details", expanded=False):
                            for line in group_tech_lines:
                                st.caption(line)

                    with st.container(key="group_export_row"):
                        export_col1, export_col2, export_col3, export_col4 = st.columns(4, gap="small")
                        annotated_payload = bundle.get("annotated_jpeg") or bundle.get("annotated_png")
                        export_col1.download_button("Annotated JPEG", annotated_payload, "group_analysis_annotated.jpg", "image/jpeg", key="group_export_png", width="stretch")
                        export_col2.download_button("Results CSV", bundle["export_csv"], "group_analysis_results.csv", "text/csv", key="group_export_csv", width="stretch")
                        export_col3.download_button("Results JSON", bundle["export_json"], "group_analysis_results.json", "application/json", key="group_export_json", width="stretch")
                        export_col4.download_button("PDF report", bundle["export_pdf"], "group_analysis_report.pdf", "application/pdf", key="group_export_pdf", width="stretch")



                    if include_emotion and emotion_results and not emotion_error:
                        save_key = hashlib.sha256(
                            uploaded_file.getvalue() + emotion_mode.encode("utf-8") + b"group_analyze"
                        ).hexdigest()
                        if st.session_state.get("last_saved_emotion_key") != save_key:
                            try:
                                save_emotion_history(
                                    uploaded_file.getvalue(), emotion_results, emotion_mode,
                                    analysis_id=get_analysis_id("Group Analysis", uploaded_file.getvalue()),
                                )
                                st.session_state["last_saved_emotion_key"] = save_key
                            except Exception:
                                st.warning("Emotion results are ready, but private emotion history could not be saved.")

                    hist_save_key = hashlib.sha256(
                        uploaded_file.getvalue() + b":group_hist:" + str(selected_backend).encode("utf-8")
                    ).hexdigest()
                    if st.session_state.get("last_saved_group_history_key") != hist_save_key:
                        saved_id = save_history(
                            uploaded_file.name,
                            "Group Analysis",
                            predictions,
                            image_data=uploaded_file.getvalue()
                        )
                        if saved_id is not None or not st.session_state.get("keep_history", True):
                            st.session_state["last_saved_group_history_key"] = hist_save_key

                st.html('<span class="av-group-complete" hidden></span>')



# ============================================================
# DASHBOARD
# ============================================================


@st.cache_data(show_spinner=False)
def _load_home_hero_bytes() -> bytes:
    return (PROJECT_ROOT / "assets" / "agevision_hero_faces.png").read_bytes()


def _home_hero_image_src() -> str:
    # Keep the original PNG out of the Streamlit page delta so the hero can
    # paint independently of the image transfer and reuse the browser cache.
    image_bytes = _load_home_hero_bytes()
    if _st_runtime.exists():
        media_url = _st_runtime.get_instance().media_file_mgr.add(
            image_bytes, "image/png", "agevision-home-hero"
        )
        if isinstance(media_url, str):
            base_url_path = st.get_option("server.baseUrlPath").strip("/")
            if base_url_path:
                media_url = f"/{base_url_path}{media_url}"
            return _html.escape(media_url, quote=True)
    return "data:image/png;base64," + base64.b64encode(image_bytes).decode("ascii")


@st.cache_data(show_spinner=False, ttl=300)
def _build_cached_about_page_html(
    project_root_str: str,
    active_model_id: str,
    model_display_name: str,
    model_version: str,
    model_input_size: str,
    detector_name: str,
    expr_display_name: str,
    expr_version: str,
    expr_input_size: str,
) -> str:
    root_path = Path(project_root_str)
    active_model_info = MODEL_REGISTRY["models"].get(active_model_id, {})
    expression_model_info = MODEL_REGISTRY["models"].get("expression_v1", {})
    return build_about_page_html(
        project_root=root_path,
        active_model_id=active_model_id,
        active_model_info=active_model_info,
        expression_model_info=expression_model_info,
        model_display_name=model_display_name,
        model_version=model_version,
        model_input_size=model_input_size,
        detector_name=detector_name,
        expr_display_name=expr_display_name,
        expr_version=expr_version,
        expr_input_size=expr_input_size,
    )


def _clear_inactive_page_caches(prev_key: str | None, next_key: str) -> None:
    if prev_key is None or prev_key == next_key:
        return
    if prev_key == "live_camera":
        _stop_live_webrtc_worker()
        for k in (
            "live_snapshot_raw_bytes", "live_snapshot_img", "live_snapshot_results",
            "live_snapshot_annotated_img", "live_snapshot_annotated_uri",
            "live_snapshot_orig_uri", "live_snapshot_crop_uris",
            "live_snapshot_error", "live_snapshot_warning",
            "live_snapshot_failed_key", "_last_live_camera_mode", "webrtc_desired_state",
        ):
            st.session_state.pop(k, None)
        st.session_state["live_snapshot_seq"] = st.session_state.get("live_snapshot_seq", 0) + 1
    elif prev_key == "emotion":
        for k in ("emotion_upload_cache", "emotion_camera_cache", "emotion_cache", "_last_emotion_mode"):
            st.session_state.pop(k, None)
        st.session_state["emotion_upload_face_idx"] = 0
        st.session_state["emotion_camera_face_idx"] = 0
        st.session_state["emotion_face_idx"] = 0
        st.session_state["ag44b_upload_seq"] = st.session_state.get("ag44b_upload_seq", 0) + 1
        st.session_state["ag44b_camera_seq"] = st.session_state.get("ag44b_camera_seq", 0) + 1
    elif prev_key == "analyze_single":
        for k in ("_cached_single_bundle", "single_analyzed_file_key", "_single_last_file_key"):
            st.session_state.pop(k, None)
        st.session_state["single_uploader_seq"] = st.session_state.get("single_uploader_seq", 0) + 1
    elif prev_key == "analyze_group":
        for k in ("_cached_group_bundle", "group_analyzed_file_key", "_group_last_file_key"):
            st.session_state.pop(k, None)
        st.session_state["group_uploader_seq"] = st.session_state.get("group_uploader_seq", 0) + 1


_route_dom_key = _early_route_dom_key
_prev_route_dom_key = st.session_state.get("_last_route_dom_key")
_route_changed = _prev_route_dom_key != _route_dom_key
if _route_changed:
    _clear_inactive_page_caches(_prev_route_dom_key, _route_dom_key)
    if _route_dom_key == "live_camera":
        # Reset on entry, before the radio renders either camera mode.
        st.session_state["camera_mode_segmented"] = "Live Stream"
st.session_state["_last_route_dom_key"] = _route_dom_key

# Prepare artwork before the new route can replace the outgoing page.
if page == "🏠 Home":
    home_hero_image_src = _home_hero_image_src()
elif page == "ℹ️ About AI":
    active_model_id = age_gender_model_id(selected_backend)
    active_model_info = MODEL_REGISTRY["models"].get(active_model_id, {})
    model_display_name = active_model_info.get("display_name", "AgeVision AI")
    model_version = active_model_info.get("version", "v2.0")
    model_input_size = active_model_info.get("input_size", "224 × 224 RGB").replace("—", "×")
    detector_name = "YuNet + Haar"
    expression_model_info = MODEL_REGISTRY["models"].get("expression_v1", {})
    expr_display_name = expression_model_info.get("display_name", "Expression Model v1")
    expr_version = expression_model_info.get("version", "v1.0")
    expr_input_size = expression_model_info.get("input_size", "48 × 48 grayscale")

    about_html = _build_cached_about_page_html(
        str(BASE_DIR),
        active_model_id,
        model_display_name,
        model_version,
        model_input_size,
        detector_name,
        expr_display_name,
        expr_version,
        expr_input_size,
    )

# Keep route styles at a fixed path. The outgoing page can still be
# visible until the incoming route emits its readiness marker.
route_css = ""
if page == "🔍 Analyze" and st.session_state.get("analyze_subpage", "hub") == "hub" and theme_preference == "Light":
    route_css = _load_analyze_light_css(str(PROJECT_ROOT))
elif page == "🎭 Facial Emotion Detection":
    route_css = LIVE_CAMERA_CSS + FACIAL_EMOTION_PAGE_CSS
elif page == "📷 Live Camera":
    route_css = LIVE_CAMERA_CSS + LIVE_CAMERA_PAGE_CSS
elif page == "🕘 History" and history_view not in ("Emotion History", "Analytics / Statistics"):
    route_css = HISTORY_CSS
elif page == "⚙️ Settings":
    route_css = SETTINGS_PAGE_CSS
_committed_route_key = st.session_state.get("_committed_route_dom_key")
_committed_slot = int(st.session_state.get("_committed_page_slot", 0) or 0)
_has_outgoing_committed = bool(_committed_route_key and _committed_route_key != _route_dom_key)
outgoing_route_css = st.session_state.get("_committed_route_css", "") if _has_outgoing_committed else ""
preload = (
    f'<link rel="preload" as="image" href="{home_hero_image_src}" fetchpriority="high">'
    if page == "🏠 Home" else ""
)
st.markdown((outgoing_route_css if outgoing_route_css != route_css else "") + route_css + preload,
            unsafe_allow_html=True)

# New routes use a fresh delta path while retaining outgoing committed content
# until the new page mounts, clearing dirty incoming slots before reuse.
_slot_routes = st.session_state.setdefault("_slot_routes", {})
_slot_dirty = st.session_state.setdefault("_slot_dirty", {0: False, 1: False})
with st.container(key="page_content_slot"):
    route_slot_index = (1 - _committed_slot) if _has_outgoing_committed else _committed_slot
    for slot_index in range(2):
        with st.container(key=f"av_slot_{slot_index}"):
            if slot_index == route_slot_index:
                _need_slot_reset = _has_outgoing_committed and (
                    _slot_dirty.get(slot_index, False)
                    or (_slot_routes.get(slot_index) is not None and _slot_routes.get(slot_index) != _route_dom_key)
                )
                if _need_slot_reset:
                    _incoming_ph = st.empty()
                    _incoming_ph.empty()
                    page_root = _incoming_ph.container(key=f"page_root_{_route_dom_key}")
                else:
                    page_root = st.container(key=f"page_root_{_route_dom_key}")
                _slot_routes[slot_index] = _route_dom_key
                _slot_dirty[slot_index] = False
            elif _has_outgoing_committed:
                st.container(key=f"page_root_{_committed_route_key}")
            else:
                st.empty()
                _slot_routes.pop(slot_index, None)
                _slot_dirty[slot_index] = False

with page_root:
        if page == "🏠 Home":

            render_page_header("Dashboard")

            # --- HERO SECTION ---
            with st.container(key="saas-hero-card"):
                st.markdown(
                    f"""
                    <div class="saas-hero-glow"></div>
                    <div class="saas-hero-layout">
                        <div class="saas-hero-content">
                            <h1 class="saas-hero-title">Age & <span class="saas-gradient-text">Gender AI</span></h1>
                            <div class="saas-hero-subtitle">Classification of Age and Gender from Facial Images</div>
                            <p class="saas-hero-desc">Upload a photo, capture from camera, or analyze a group to estimate age and gender using deep learning.</p>
                        </div>
                        <div class="saas-hero-art"><img class="hero-people" src="{home_hero_image_src}" width="1235" height="728" style="max-width: min(100%, 235px); max-height: 220px; width: auto; height: auto; object-fit: contain;" alt="" aria-hidden="true" loading="eager" decoding="sync" fetchpriority="high" /></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            # --- 4 FEATURE CARDS ---
            fc1, fc2, fc3, fc4 = st.columns(4)
            with fc1:
                with st.container(key="saas-feature-card-1", border=True):
                    st.markdown(
                        """
                        <div class="feature-icon-badge">
                            <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class="badge-svg"><path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"></path><circle cx="12" cy="7" r="4"></circle></svg>
                        </div>
                        <div class="feature-card-title">Single Person Analysis</div>
                        <div class="feature-card-desc">Analyze one face and get age & gender.</div>
                        """,
                        unsafe_allow_html=True,
                    )
                    st.button(
                        "Analyze Single →",
                        key="btn_fc_single",
                        type="secondary",
                        width="stretch",
                        on_click=request_navigation,
                        args=("🔍 Analyze", "Single Person"),
                    )

            with fc2:
                with st.container(key="saas-feature-card-2", border=True):
                    st.markdown(
                        """
                        <div class="feature-icon-badge">
                            <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class="badge-svg"><path d="M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2"></path><circle cx="9" cy="7" r="4"></circle><path d="M23 21v-2a4 4 0 0 0-3-3.87"></path><path d="M16 3.13a4 4 0 0 1 0 7.75"></path></svg>
                        </div>
                        <div class="feature-card-title">Group Analysis</div>
                        <div class="feature-card-desc">Detect multiple faces and analyze each one.</div>
                        """,
                        unsafe_allow_html=True,
                    )
                    st.button(
                        "Analyze Group →",
                        key="btn_fc_group",
                        type="secondary",
                        width="stretch",
                        on_click=request_navigation,
                        args=("🔍 Analyze", "Group Analysis"),
                    )

            with fc3:
                with st.container(key="saas-feature-card-3", border=True):
                    st.markdown(
                        """
                        <div class="feature-icon-badge">
                            <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class="badge-svg"><circle cx="12" cy="12" r="10"></circle><path d="M8 14s1.5 2 4 2 4-2 4-2"></path><line x1="9" y1="9" x2="9.01" y2="9"></line><line x1="15" y1="9" x2="15.01" y2="9"></line></svg>
                        </div>
                        <div class="feature-card-title">Facial Emotion Detection</div>
                        <div class="feature-card-desc">Classify facial emotions (e.g., happy, sad, angry).</div>
                        """,
                        unsafe_allow_html=True,
                    )
                    st.button(
                        "Detect Emotions →",
                        key="btn_fc_emotion",
                        type="secondary",
                        width="stretch",
                        on_click=request_navigation,
                        args=("🎭 Facial Emotion Detection", None),
                    )

            with fc4:
                with st.container(key="saas-feature-card-4", border=True):
                    st.markdown(
                        """
                        <div class="feature-icon-badge">
                            <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class="badge-svg"><polygon points="23 7 16 12 23 17 23 7"></polygon><rect x="1" y="5" width="15" height="14" rx="2" ry="2"></rect></svg>
                        </div>
                        <div class="feature-card-title">Live Camera</div>
                        <div class="feature-card-desc">Real-time age & gender prediction using your camera.</div>
                        """,
                        unsafe_allow_html=True,
                    )
                    st.button(
                        "Open Camera →",
                        key="btn_fc_camera",
                        type="secondary",
                        width="stretch",
                        on_click=request_navigation,
                        args=("📷 Live Camera", None),
                    )

            # --- MODEL INFORMATION PANEL (3-COLUMN CSS GRID) ---
            active_meta = MODEL_REGISTRY["models"][age_gender_model_id(selected_backend)]
            model_name_disp = active_meta.get("display_name", "AgeVision AI")
            input_size_disp = active_meta.get("input_size", "224 × 224 RGB")
            detector_disp = "YuNet + Haar"

            st.markdown(
                f"""
                <div class="home-section home-spec-section">
                <div class="how-it-works-title-wrap">
                    <span class="purple-bar"></span>
                    <span class="how-it-works-heading">Model Specification</span>
                </div>
                <div class="model-info-panel">
                    <div class="model-info-section">
                        <div class="model-info-icon-badge">
                            <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#9B78FF" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class="model-info-svg">
                                <polygon points="12 2 2 7 12 12 22 7 12 2"></polygon>
                                <polyline points="2 17 12 22 22 17"></polyline>
                                <polyline points="2 12 12 17 22 12"></polyline>
                            </svg>
                        </div>
                        <div class="model-info-text">
                            <div class="model-info-label">Model</div>
                            <div class="model-info-value">{model_name_disp}</div>
                        </div>
                    </div>
                    <div class="model-info-sep"></div>
                    <div class="model-info-section">
                        <div class="model-info-icon-badge">
                            <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#9B78FF" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class="model-info-svg">
                                <rect x="3" y="3" width="18" height="18" rx="2" ry="2"></rect>
                                <circle cx="8.5" cy="8.5" r="1.5"></circle>
                                <polyline points="21 15 16 10 5 21"></polyline>
                            </svg>
                        </div>
                        <div class="model-info-text">
                            <div class="model-info-label">Input Size</div>
                            <div class="model-info-value">{input_size_disp}</div>
                        </div>
                    </div>
                    <div class="model-info-sep"></div>
                    <div class="model-info-section">
                        <div class="model-info-icon-badge">
                            <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#9B78FF" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class="model-info-svg">
                                <path d="M4 8V6a2 2 0 0 1 2-2h2"></path>
                                <path d="M4 16v2a2 2 0 0 0 2 2h2"></path>
                                <path d="M16 4h2a2 2 0 0 1 2 2v2"></path>
                                <path d="M16 20h2a2 2 0 0 0 2-2v-2"></path>
                                <circle cx="12" cy="11" r="3"></circle>
                                <path d="M8.5 17a5 5 0 0 1 7 0"></path>
                            </svg>
                        </div>
                        <div class="model-info-text">
                            <div class="model-info-label">Face Detector</div>
                            <div class="model-info-value">{detector_disp}</div>
                        </div>
                    </div>
                </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # --- HOW IT WORKS ---
            st.markdown(
                """
                <div class="home-section home-workflow-section">
                <div class="how-it-works-title-wrap">
                    <span class="purple-bar"></span>
                    <span class="how-it-works-heading">How it Works</span>
                </div>
                <div class="how-it-works-container">
                    <div class="step-card">
                        <div class="step-num-badge">1</div>
                        <div class="step-icon">
                            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class="step-svg"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path><polyline points="17 8 12 3 7 8"></polyline><line x1="12" y1="3" x2="12" y2="15"></line></svg>
                        </div>
                        <div class="step-text">Upload or capture a photo</div>
                    </div>
                    <div class="step-arrow"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><line x1="5" y1="12" x2="19" y2="12"></line><polyline points="12 5 19 12 12 19"></polyline></svg></div>
                    <div class="step-card">
                        <div class="step-num-badge">2</div>
                        <div class="step-icon">
                            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class="step-svg"><path d="M4 8V6a2 2 0 0 1 2-2h2"></path><path d="M4 16v2a2 2 0 0 0 2 2h2"></path><path d="M16 4h2a2 2 0 0 1 2 2v2"></path><path d="M16 20h2a2 2 0 0 0 2-2v-2"></path><circle cx="12" cy="12" r="3"></circle></svg>
                        </div>
                        <div class="step-text">Face(s) are detected and cropped</div>
                    </div>
                    <div class="step-arrow"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><line x1="5" y1="12" x2="19" y2="12"></line><polyline points="12 5 19 12 12 19"></polyline></svg></div>
                    <div class="step-card">
                        <div class="step-num-badge">3</div>
                        <div class="step-icon">
                            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class="step-svg"><path d="M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2"></path><circle cx="9" cy="7" r="4"></circle><circle cx="17" cy="8" r="3"></circle></svg>
                        </div>
                        <div class="step-text">Age & gender are predicted using AI</div>
                    </div>
                    <div class="step-arrow"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><line x1="5" y1="12" x2="19" y2="12"></line><polyline points="12 5 19 12 12 19"></polyline></svg></div>
                    <div class="step-card">
                        <div class="step-num-badge">4</div>
                        <div class="step-icon">
                            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class="step-svg"><line x1="18" y1="20" x2="18" y2="10"></line><line x1="12" y1="20" x2="12" y2="4"></line><line x1="6" y1="20" x2="6" y2="14"></line></svg>
                        </div>
                        <div class="step-text">View results instantly</div>
                    </div>
                </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


        # ============================================================
        # IMAGE ANALYSIS (SEPARATED HUB, SINGLE PERSON & GROUP ANALYSIS)
        # ============================================================

        elif page == "🔍 Analyze":
            subpage = st.session_state.get("analyze_subpage", "hub")
            if subpage == "single":
                render_single_person_analysis()
            elif subpage == "group":
                render_group_analysis()
            else:
                render_analyze_hub()


        # LIVE CAMERA
        # ============================================================

        elif page == "🎭 Facial Emotion Detection":
            # Header (route CSS already injected before page_content_slot)
            st.markdown(
                """
                <div class="live-camera-header-wrap">
                    <span class="av-emotion-page-anchor" hidden></span>
                    <div class="live-camera-top-row">
                        <div class="header-breadcrumb">
                            <span class="breadcrumb-app">AgeVision AI</span>
                            <span class="breadcrumb-sep">/</span>
                            <span class="breadcrumb-current">Facial Emotion Detection</span>
                        </div>
                    </div>
                    <div class="camera-title-row">
                        <div class="camera-title-icon-badge">
                            <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#A78BFA" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                                <circle cx="12" cy="12" r="10"></circle>
                                <path d="M8 14s1.5 2 4 2 4-2 4-2"></path>
                                <line x1="9" y1="9" x2="9.01" y2="9"></line>
                                <line x1="15" y1="9" x2="15.01" y2="9"></line>
                            </svg>
                        </div>
                        <h1 class="camera-header-title">Facial Emotion Detection</h1>
                    </div>
                    <p class="camera-header-desc">
                        Estimate seven visible facial expressions using the expression model.
                    </p>
                    <div class="camera-security-banner">
                        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#A78BFA" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class="banner-info-icon">
                            <circle cx="12" cy="12" r="10"></circle>
                            <line x1="12" y1="16" x2="12" y2="12"></line>
                            <line x1="12" y1="8" x2="12.01" y2="8"></line>
                        </svg>
                        <span class="banner-text">Frames stay in memory and are never saved. Camera access requires localhost or HTTPS. Emotion is a visual expression estimate, not a diagnosis.</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            @st.fragment
            def render_emotion_inputs_and_results():
                col_left, col_right = st.columns([1.1, 1.0], gap="large")
                emo_tab_tag_early = (
                    "upload"
                    if st.session_state.get("emotion_mode_segmented", "Upload image") == "Upload image"
                    else "camera"
                )
                with col_right:
                    st.markdown(
                        '<div class="av-emotion-mode-result" role="status">'
                        '<div class="results-panel-header"><h3 class="results-panel-title">Result</h3></div>'
                        + render_empty_results_card_html("Switching input…", "Preparing the selected image input.")
                        + "</div>",
                        unsafe_allow_html=True,
                    )
                    # Keep mode blocks on distinct delta paths so a newly
                    # mounted camera block cannot inherit the upload children.
                    emo_mode_panels = {
                        tag: st.container(key=f"emo_results_{tag}") for tag in ("upload", "camera")
                    }
                    with emo_mode_panels[emo_tab_tag_early]:
                        emo_header_slot = st.container(key="emo_result_header")
                        emo_chips_slot = st.container(key="emo_result_chips")
                        emo_results_slot = st.container(key="emo_result_body")
                        emo_progress_panel = st.container(key="emo_result_progress")

                emotion_upload = None
                emotion_camera = None
                emotion_mode = EMOTION_TTA5
                progress_message = None
                left_status_message = None

                def _set_emo_progress(pill_label: str, detail_msg: str, left_slot=None) -> None:
                    nonlocal progress_message, left_status_message
                    if left_slot is not None:
                        left_status_message = (left_status_message or left_slot).markdown(
                            _render_state_strip_html(pill_label, detail_msg, "working", snap_sync=True, py_status="working"),
                            unsafe_allow_html=True,
                        )
                    # A markdown delta can be updated in place. Only create a
                    # progress delta on unseen inputs, never on face selection.
                    progress_message = (progress_message or emo_progress_panel).markdown(
                        clean_html_string(f"""
                            <div class="av-processing-lock" aria-busy="true">
                            <div class="results-panel-header">
                                <h3 class="results-panel-title">Result</h3>
                                <span class="results-count-badge badge-analysing">{_html.escape(pill_label, quote=True)}</span>
                            </div>
                            {render_result_skeleton_html("emotion", detail_msg)}
                            </div>
                        """),
                        unsafe_allow_html=True,
                    )

                def _get_or_process_emotion(file_obj, mode, tab_tag: str, left_slot=None):
                    if file_obj is None:
                        return None
                    cache_state_key = f"emotion_{tab_tag}_cache"
                    face_idx_key = f"emotion_{tab_tag}_face_idx"
                    raw_b = file_obj.getvalue()
                    name = getattr(file_obj, "name", "camera")
                    upload_id = getattr(file_obj, "file_id", None)
                    cache_key = (tab_tag, upload_id, name, hashlib.sha256(raw_b).hexdigest(), mode)
                    cached = st.session_state.get(cache_state_key)
                    if cached is not None and cached.get("key") == cache_key:
                        return cached

                    _set_emo_progress("Image uploaded", f"Loaded {name}. Starting analysis…", left_slot=left_slot)

                    try:
                        deadline = time.monotonic() + 60.0
                        load_group_face_detector()

                        _set_emo_progress("Detecting faces", "Scanning image for visible faces…", left_slot=left_slot)

                        def _detect_stage():
                            img = decode_image(raw_b, max_bytes=MAX_UPLOAD_BYTES, max_pixels=MAX_IMAGE_PIXELS)
                            raw_boxes = list(detect_group_faces(img))
                            return img, raw_boxes[:MAX_FACES]

                        emotion_img, det_boxes = _run_with_timeout(
                            _detect_stage, timeout_s=max(5.0, deadline - time.monotonic())
                        )

                        emotion_hash = None
                        if det_boxes:
                            _set_emo_progress(
                                "Analyzing expressions",
                                f"Classifying visible facial expressions for {len(det_boxes)} detected face(s)…",
                                left_slot=left_slot,
                            )
                            predictor, emotion_hash = cached_emotion_predictor()
                            norm_boxes = tuple(tuple(int(v) for v in b) for b in det_boxes)
                            def _guarded_emo_predict():
                                with inference_slot(timeout_s=max(5.0, deadline - time.monotonic())):
                                    return predictor.predict(emotion_img, mode=mode, boxes=norm_boxes)
                            raw_results = _run_with_timeout(
                                _guarded_emo_predict,
                                timeout_s=max(5.0, deadline - time.monotonic()),
                            )
                        else:
                            raw_results = []

                        sorted_results = sort_faces_left_to_right(raw_results)
                        crops_map = {}
                        for r in sorted_results:
                            crop_img = generate_face_crop(emotion_img, r["bbox"], size=120, circular=True)
                            crops_map[r["face_id"]] = {
                                "uri": image_to_base64_data_uri(crop_img, "PNG"),
                                "img": crop_img,
                            }

                        preview_scale = min(1.0, 1200.0 / float(max(1, emotion_img.width, emotion_img.height)))
                        if preview_scale < 1.0:
                            pw = max(1, int(round(emotion_img.width * preview_scale)))
                            ph = max(1, int(round(emotion_img.height * preview_scale)))
                            preview_img = emotion_img.resize((pw, ph), Image.Resampling.BILINEAR)
                            preview_results = [
                                {
                                    **r,
                                    "bbox": (
                                        int(round(r["bbox"][0] * preview_scale)),
                                        int(round(r["bbox"][1] * preview_scale)),
                                        max(1, int(round(r["bbox"][2] * preview_scale))),
                                        max(1, int(round(r["bbox"][3] * preview_scale))),
                                    ),
                                }
                                for r in sorted_results
                            ]
                        else:
                            preview_img = emotion_img
                            preview_results = sorted_results

                        ann_premap = {}
                        if 1 <= len(sorted_results) <= 6:
                            for pre_idx in range(len(sorted_results)):
                                ann_pil_pre = annotate_faces_image(
                                    preview_img,
                                    preview_results,
                                    selected_idx=pre_idx,
                                )
                                ann_premap[pre_idx] = image_to_base64_data_uri(ann_pil_pre, "JPEG")

                        st.session_state[face_idx_key] = 0
                        st.session_state["emotion_face_idx"] = 0
                        cached = {
                            "key": cache_key,
                            "status": "results" if sorted_results else "no_face",
                            "results": sorted_results,
                            "preview_image": preview_img,
                            "preview_results": preview_results,
                            "crops_map": crops_map,
                            "annotated_map": ann_premap,
                            "raw_bytes": raw_b,
                            "hash": emotion_hash,
                            "error": None,
                        }
                    except ImageValidationError as exc:
                        cached = {"key": cache_key, "status": "error", "results": [], "error": str(exc), "raw_bytes": raw_b}
                    except Exception as exc:
                        LOGGER.error("expression_inference_failed error_type=%s", type(exc).__name__, exc_info=True)
                        cached = {
                            "key": cache_key,
                            "status": "error",
                            "results": [],
                            "error": "Facial expression estimation is temporarily unavailable. Upload the image again or retake the snapshot to retry.",
                            "raw_bytes": raw_b,
                        }

                    st.session_state[cache_state_key] = cached
                    st.session_state["emotion_cache"] = cached
                    return cached

                def _get_annotated_preview(cache_entry, sel_idx):
                    base_img = cache_entry.get("preview_image") if cache_entry else None
                    prev_res = cache_entry.get("preview_results") if cache_entry else None
                    if not cache_entry or not cache_entry.get("results") or base_img is None or not prev_res:
                        return None
                    ann_map = cache_entry.setdefault("annotated_map", {})
                    if sel_idx not in ann_map:
                        ann_pil = annotate_faces_image(
                            base_img,
                            prev_res,
                            selected_idx=sel_idx,
                        )
                        ann_map[sel_idx] = image_to_base64_data_uri(ann_pil, "JPEG")
                    return ann_map[sel_idx]

                emo_active_state = {"status": "waiting", "label": "Waiting for input", "detail": "Upload an image or take a camera snapshot.", "tone": "waiting"}

                with col_left:
                    selected_emotion_mode = st.radio(
                        "Mode",
                        ["Upload image", "Camera snapshot"],
                        horizontal=True,
                        key="emotion_mode_segmented",
                        label_visibility="collapsed",
                    )
                    with st.container(key="emo_mode_loading"):
                        st.markdown(
                            '<div class="av-state-strip" role="status">'
                            '<span class="av-state-strip-label">Switching input…</span></div>',
                            unsafe_allow_html=True,
                        )
                    prev_emo_mode = st.session_state.get("_last_emotion_mode")
                    if prev_emo_mode is not None and prev_emo_mode != selected_emotion_mode:
                        st.session_state.pop("emotion_upload_cache", None)
                        st.session_state.pop("emotion_camera_cache", None)
                        st.session_state.pop("emotion_cache", None)
                        st.session_state["emotion_upload_face_idx"] = 0
                        st.session_state["emotion_camera_face_idx"] = 0
                        st.session_state["emotion_face_idx"] = 0
                        st.session_state["ag44b_upload_seq"] = st.session_state.get("ag44b_upload_seq", 0) + 1
                        st.session_state["ag44b_camera_seq"] = st.session_state.get("ag44b_camera_seq", 0) + 1
                    st.session_state["_last_emotion_mode"] = selected_emotion_mode

                    emo_tab_tag = "upload" if selected_emotion_mode == "Upload image" else "camera"
                    face_idx_key = f"emotion_{emo_tab_tag}_face_idx"
                    emotion_status = st.container(key=f"emo_state_slot_{emo_tab_tag}")
                    emo_left_state_slot = emotion_status.container(key="emo_left_status")

                    if selected_emotion_mode == "Upload image":
                        _safe_html_bridge(render_camera_coordinator_js(page_mode="emotion", camera_mode="Upload"), height=0, target=emotion_status)
                        up_seq = st.session_state.get("ag44b_upload_seq", 0)
                        with st.container(key="emo_upload_display_card"):
                            emotion_upload = st.file_uploader(
                                "Choose an image",
                                type=["jpg", "jpeg", "png", "webp"],
                                key=f"ag44b_upload_{up_seq}",
                                label_visibility="collapsed",
                            )
                            emo_upload_preview_slot = st.container(key="emo_upload_preview")
                            if emotion_upload is not None:
                                raw_up_b = emotion_upload.getvalue()
                                up_file_sig = f"{getattr(emotion_upload, 'file_id', getattr(emotion_upload, 'name', ''))}:{len(raw_up_b)}"
                                if st.session_state.get("_emo_last_upload_sig") != up_file_sig:
                                    st.session_state["_emo_last_upload_sig"] = up_file_sig
                                    st.session_state[face_idx_key] = 0
                                    b64_up_str = base64.b64encode(raw_up_b).decode("ascii")
                                    _set_emo_progress("Image uploaded", "Starting expression analysis…", left_slot=emo_left_state_slot)
                                    emo_upload_preview_slot = emo_upload_preview_slot.markdown(
                                        f"""
                                        <div class="camera-preview-frame">
                                            <img src="data:image/jpeg;base64,{b64_up_str}" alt="Preview" />
                                        </div>
                                        """,
                                        unsafe_allow_html=True,
                                    )
                                up_cache = _get_or_process_emotion(emotion_upload, emotion_mode, "upload", left_slot=emo_left_state_slot)
                                if up_cache and up_cache.get("results"):
                                    s_idx = st.session_state.get(face_idx_key, 0)
                                    if s_idx >= len(up_cache["results"]):
                                        s_idx = 0
                                    preview_uri = _get_annotated_preview(up_cache, s_idx)
                                else:
                                    b64_up_str = base64.b64encode(raw_up_b).decode("ascii")
                                    preview_uri = f"data:image/jpeg;base64,{b64_up_str}"
                                emo_upload_preview_slot.markdown(
                                    f"""
                                    <div class="camera-preview-frame">
                                        <img src="{preview_uri}" alt="Preview" />
                                    </div>
                                    """,
                                    unsafe_allow_html=True,
                                )
                            else:
                                st.session_state.pop("_emo_last_upload_sig", None)
                    else:
                        cam_seq = st.session_state.get("ag44b_camera_seq", 0)
                        with st.container(key="emo_camera_display_card"):
                            emotion_camera = st.camera_input(
                                "Take a snapshot",
                                key=f"ag44b_camera_{cam_seq}",
                                label_visibility="collapsed",
                            )
                            render_html_block(render_camera_error_banner_html())
                            emo_cam_preview_slot = st.container(key="emo_camera_preview")
                            if emotion_camera is not None:
                                raw_cam_b = emotion_camera.getvalue()
                                cam_file_sig = f"{getattr(emotion_camera, 'file_id', getattr(emotion_camera, 'name', ''))}:{len(raw_cam_b)}"
                                if st.session_state.get("_emo_last_camera_sig") != cam_file_sig:
                                    st.session_state["_emo_last_camera_sig"] = cam_file_sig
                                    st.session_state[face_idx_key] = 0
                                    b64_cam_str = base64.b64encode(raw_cam_b).decode("ascii")
                                    _set_emo_progress("Image captured", "Starting expression analysis…", left_slot=emo_left_state_slot)
                                    emo_cam_preview_slot = emo_cam_preview_slot.markdown(
                                        f"""
                                        <div class="camera-preview-frame">
                                            <img src="data:image/jpeg;base64,{b64_cam_str}" alt="Preview" />
                                        </div>
                                        """,
                                        unsafe_allow_html=True,
                                    )
                                cam_cache = _get_or_process_emotion(emotion_camera, emotion_mode, "camera", left_slot=emo_left_state_slot)
                                if cam_cache and cam_cache.get("results"):
                                    s_idx = st.session_state.get(face_idx_key, 0)
                                    if s_idx >= len(cam_cache["results"]):
                                        s_idx = 0
                                    preview_uri = _get_annotated_preview(cam_cache, s_idx)
                                else:
                                    b64_cam_str = base64.b64encode(raw_cam_b).decode("ascii")
                                    preview_uri = f"data:image/jpeg;base64,{b64_cam_str}"
                                emo_cam_preview_slot.markdown(
                                    f"""
                                    <div class="camera-preview-frame">
                                        <img src="{preview_uri}" alt="Preview" />
                                    </div>
                                    """,
                                    unsafe_allow_html=True,
                                )
                            else:
                                st.session_state.pop("emotion_camera_cache", None)
                                st.session_state.pop("_emo_last_camera_sig", None)
                        _safe_html_bridge(render_camera_coordinator_js(page_mode="emotion", camera_mode="Snapshot"), height=0, target=emotion_status)

                active_file = emotion_upload if selected_emotion_mode == "Upload image" else emotion_camera
                active_cache = st.session_state.get(f"emotion_{emo_tab_tag}_cache") if active_file is not None else None

                if active_cache and active_cache.get("results"):
                    nf = len(active_cache["results"])
                    emo_active_state = {
                        "status": "results",
                        "label": f"{nf} face detected" if nf == 1 else f"{nf} faces detected",
                        "detail": "Expression estimates are ready in the Result panel.",
                        "tone": "ready",
                    }
                elif active_cache and active_cache.get("error"):
                    emo_active_state = {
                        "status": "error",
                        "label": "Error",
                        "detail": active_cache["error"],
                        "tone": "error",
                    }
                elif active_file is not None and active_cache and not active_cache.get("results"):
                    emo_active_state = {
                        "status": "no_face",
                        "label": "No face found",
                        "detail": "No visible face was detected in this image.",
                        "tone": "error",
                    }
                elif active_file is not None:
                    emo_active_state = {
                        "status": "uploaded",
                        "label": "Image uploaded",
                        "detail": "Preparing expression analysis…",
                        "tone": "uploaded",
                    }

                (left_status_message or emo_left_state_slot).markdown(
                    _render_state_strip_html(
                        emo_active_state["label"],
                        emo_active_state["detail"],
                        emo_active_state["tone"],
                        snap_sync=(selected_emotion_mode == "Camera snapshot"),
                        py_status=emo_active_state["status"],
                    ),
                    unsafe_allow_html=True,
                )

                if active_cache and active_cache.get("results"):
                    results = active_cache["results"]
                    num_faces = len(results)
                    badge_text = f"{num_faces} face detected" if num_faces == 1 else f"{num_faces} faces detected"
                    emo_header_slot.markdown(
                        f"""
                        <div class="results-panel-header">
                            <h3 class="results-panel-title">Result</h3>
                            <span class="results-count-badge">{badge_text}</span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    if num_faces > 1:
                        with emo_chips_slot:
                            with st.container(key="emo_face_chips_wrap"):
                                chip_cols = st.columns(min(num_faces, 6))
                                for c_i, r in enumerate(results):
                                    with chip_cols[c_i % len(chip_cols)]:
                                        btn_label = f"Face {r['face_id']}"
                                        st.button(
                                            btn_label,
                                            key=f"emo_chip_{emo_tab_tag}_{r['face_id']}",
                                            type="secondary",
                                            width="stretch",
                                            on_click=_select_emotion_face,
                                            args=(face_idx_key, c_i),
                                        )
                    sel_idx = st.session_state.get(face_idx_key, 0)
                    if sel_idx >= len(results):
                        sel_idx = 0
                    selected_pred = results[sel_idx]
                    result_html = render_emotion_result_card_html(sel_idx + 1, selected_pred, num_faces)
                    if num_faces > 1:
                        # Ship the selected chip's style with its prediction.
                        active_chip = (
                            f'.st-key-emo_results_{emo_tab_tag}:has(.emotion-result-card) '
                            f'.st-key-emo_chip_{emo_tab_tag}_{int(selected_pred["face_id"])} button[kind="secondary"]'
                        )
                        result_html += clean_html_string(f"""
                        <style>
                        .stApp:has(.av-emotion-page-anchor) {active_chip} {{
                            background: linear-gradient(135deg, #8754E5 0%, #7137C7 100%) !important;
                            border: 1px solid rgba(177, 138, 244, 0.44) !important;
                            color: #FFFFFF !important;
                        }}
                        .stApp:has(.av-emotion-page-anchor) {active_chip}:hover:not(:disabled) {{
                            background: linear-gradient(135deg, #9464EC 0%, #7D44D4 100%) !important;
                            border-color: #C4B5FD !important;
                        }}
                        </style>
                        """)
                    if num_faces == 1:
                        result_html += '<span data-emo-single-result hidden></span>'
                    emo_results_slot.markdown(result_html, unsafe_allow_html=True)

                    # Persist private history
                    if active_cache.get("raw_bytes"):
                        save_key = hashlib.sha256(
                            active_cache["raw_bytes"] + emotion_mode.encode("utf-8") + b"emotion-page"
                        ).hexdigest()
                        if st.session_state.get("last_saved_emotion_key") != save_key:
                            try:
                                save_emotion_history(
                                    active_cache["raw_bytes"],
                                    results,
                                    emotion_mode,
                                    analysis_id=get_analysis_id("emotion-page", active_cache["raw_bytes"]),
                                )
                                st.session_state["last_saved_emotion_key"] = save_key
                                active_cache.pop("raw_bytes", None)
                            except Exception as exc:
                                LOGGER.warning("emotion_history_save_failed error_type=%s", type(exc).__name__)
                elif active_cache and active_cache.get("error"):
                    emo_header_slot.markdown(
                        """
                        <div class="results-panel-header">
                            <h3 class="results-panel-title">Result</h3>
                            <span class="results-count-badge badge-error">Error</span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    with emo_results_slot:
                        render_html_block(render_empty_results_card_html("Error analyzing image", active_cache["error"]))
                        if st.button("Retry analysis", key=f"emo_retry_{emo_tab_tag}", type="primary"):
                            _clear_all_streamlit_model_caches(only_if_errored=True)
                            st.session_state.pop(f"emotion_{emo_tab_tag}_cache", None)
                            st.rerun()
                elif active_file is not None and active_cache and not active_cache.get("results"):
                    emo_header_slot.markdown(
                        """
                        <div class="results-panel-header">
                            <h3 class="results-panel-title">Result</h3>
                            <span class="results-count-badge">No face found</span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    emo_results_slot.markdown(
                        render_empty_results_card_html("No faces detected", "Ensure the face is clearly visible, well-lit, and facing the camera."),
                        unsafe_allow_html=True,
                    )
                elif active_file is not None:
                    emo_header_slot.markdown(
                        """
                        <div class="results-panel-header">
                            <h3 class="results-panel-title">Result</h3>
                            <span class="results-count-badge badge-analysing">Image uploaded</span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    emo_results_slot.markdown(
                        render_result_skeleton_html("emotion", "Image uploaded — preparing expression analysis…"),
                        unsafe_allow_html=True,
                    )
                else:
                    emo_header_slot.markdown(
                        """
                        <div class="results-panel-header">
                            <h3 class="results-panel-title">Result</h3>
                            <span class="results-count-badge badge-waiting">Waiting</span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    emo_results_slot.markdown(
                        render_empty_results_card_html("Waiting for image input", "Upload an image or take a camera snapshot to analyze facial expressions."),
                        unsafe_allow_html=True,
                    )

                if progress_message is not None:
                    progress_message.empty()

            render_emotion_inputs_and_results()

        elif page == "📷 Live Camera":
            # Route CSS already injected before page_content_slot.

            # Determine security & context
            try:
                request_headers = st.context.headers
                host = request_headers.get("Host", "").split(":", 1)[0].strip("[]").lower()
                origin = request_headers.get("Origin", "").lower()
                forwarded_proto = request_headers.get("X-Forwarded-Proto", "").lower()
            except Exception:
                host, origin, forwarded_proto = "", "", ""
            secure_camera_context = host in {"localhost", "127.0.0.1", "::1"} or origin.startswith("https://") or forwarded_proto == "https" or os.environ.get("AGE_GENDER_HTTPS") == "1"

            # Initial badge starts Idle (never false-positive Camera ready before real live track)
            camera_status = "Idle" if secure_camera_context else "Camera unavailable"

            # Render header (with hidden page anchor inside the same HTML block to avoid extra layout gaps)
            render_html_block('<span class="av-live-camera-page-anchor" hidden></span>' + render_live_camera_header_html(camera_status))

            def _render_snapshot_results_slot(
                slot,
                state: str,
                results=None,
                orig_image=None,
                error_msg: str | None = None,
                warning_msg: str | None = None,
                analysing_msg: str = "Detecting faces and estimating age and gender.",
            ) -> None:
                if state == "analysing":
                    badge_html = '<span class="results-count-badge badge-analysing">Analysing</span>'
                    body_html = (
                        '<div class="av-processing-lock" aria-busy="true">'
                        + render_result_skeleton_html("single", analysing_msg)
                        + "</div>"
                    )
                elif state == "error":
                    badge_html = '<span class="results-count-badge badge-error">Error</span>'
                    body_html = render_error_results_card_html(
                        "Error analysing snapshot",
                        error_msg or "Unable to process this snapshot. Click Clear photo and try again.",
                    )
                elif state == "no_face":
                    badge_html = '<span class="results-count-badge">0 faces detected</span>'
                    warn_html = render_snapshot_warning_banner_html(warning_msg) if warning_msg else ""
                    body_html = warn_html + render_empty_results_card_html(
                        title="No face detected",
                        message="Improve lighting, center your face in the frame, and move closer before retaking.",
                    )
                elif state == "results":
                    res_list = results or ()
                    num_faces = len(res_list)
                    badge_text = f"{num_faces} face detected" if num_faces == 1 else f"{num_faces} faces detected"
                    badge_html = f'<span class="results-count-badge">{badge_text}</span>'
                    warn_html = render_snapshot_warning_banner_html(warning_msg) if warning_msg else ""
                    cards_parts = [warn_html] if warn_html else []
                    crop_uris = st.session_state.get("live_snapshot_crop_uris")
                    if not isinstance(crop_uris, list) or len(crop_uris) != len(res_list):
                        crop_uris = []
                        for idx, (box, _) in enumerate(res_list, start=1):
                            crop_uri = None
                            if orig_image is not None:
                                try:
                                    face_crop = crop_with_padding(orig_image, box, padding=0.20)
                                    crop_uri = live_cam_image_to_data_uri(face_crop)
                                except Exception as crop_exc:
                                    LOGGER.warning("snapshot_face_crop_failed face=%d error_type=%s", idx, type(crop_exc).__name__)
                                    crop_uri = None
                            crop_uris.append(crop_uri)
                        st.session_state["live_snapshot_crop_uris"] = crop_uris
                    for idx, ((_, pred), crop_uri) in enumerate(zip(res_list, crop_uris), start=1):
                        cards_parts.append(render_face_result_card_html(idx, pred, crop_uri))
                    body_html = "".join(cards_parts)
                else:
                    badge_html = '<span class="results-count-badge badge-waiting">Waiting</span>'
                    body_html = render_empty_results_card_html(
                        title="Waiting for camera capture",
                        message="Take a snapshot or start live stream to detect age, gender, and expressions.",
                    )

                header_html = clean_html_string(
                    f"""
                    <div class="results-panel-header">
                        <h3 class="results-panel-title">Results</h3>
                        {badge_html}
                    </div>
                    """
                )
                slot.markdown(header_html + body_html, unsafe_allow_html=True)

            def _clear_live_snapshot_state(bump_seq: bool = True) -> None:
                st.session_state["live_snapshot_raw_bytes"] = None
                st.session_state["live_snapshot_img"] = None
                st.session_state["live_snapshot_results"] = None
                st.session_state["live_snapshot_annotated_img"] = None
                st.session_state["live_snapshot_annotated_uri"] = None
                st.session_state["live_snapshot_orig_uri"] = None
                st.session_state["live_snapshot_crop_uris"] = None
                st.session_state["live_snapshot_error"] = None
                st.session_state["live_snapshot_warning"] = None
                st.session_state["live_snapshot_failed_key"] = None
                if bump_seq:
                    st.session_state["live_snapshot_seq"] = st.session_state.get("live_snapshot_seq", 0) + 1

            # 2-column dashboard layout (col_cam ~66%, col_res ~33%)
            col_cam, col_res = st.columns([1.95, 1.0], gap="large")
            with col_res:
                with st.container(key="live_camera_res_wait"):
                    render_html_block(
                        '<div class="results-panel-header">'
                        '<h3 class="results-panel-title">Results</h3>'
                        '<span class="results-count-badge badge-analysing">Switching…</span>'
                        '</div>'
                        + render_empty_results_card_html(
                            title="Switching camera mode",
                            message="Updating camera preview and detection panel…",
                        )
                    )
                with st.container(key="live_cam_res_panel_snap"):
                    snapshot_results_slot = st.empty()

            with col_cam:
                # Camera Mode Segmented Control: Live Stream vs Snapshot
                selected_camera_mode = st.radio(
                    "Camera Mode",
                    ["Live Stream", "Snapshot"],
                    horizontal=True,
                    key="camera_mode_segmented",
                    label_visibility="collapsed"
                )
                with st.container(key="live_camera_mode_wait"):
                    render_html_block(
                        '<div class="av-live-mode-wait-card">'
                        '<div class="av-live-stage av-live-mode-placeholder" role="status">'
                        '<div class="av-live-stage-status">Switching camera mode…</div></div>'
                        '</div>'
                    )
                prev_cam_mode = st.session_state.get("_last_live_camera_mode")
                if prev_cam_mode is not None and prev_cam_mode != selected_camera_mode:
                    _clear_live_snapshot_state(bump_seq=True)
                    _stop_live_webrtc_worker()
                st.session_state["_last_live_camera_mode"] = selected_camera_mode

                if selected_camera_mode == "Snapshot":
                    _stop_live_webrtc_worker()
                    st.session_state.pop("webrtc_desired_state", None)
                    # Snapshot Mode Dashboard
                    has_snapshot = st.session_state.get("live_snapshot_raw_bytes") is not None
                    include_expr = st.session_state.get("live_expression", False)

                    if has_snapshot:
                        with st.container(key="live_camera_display_card"):
                            # View toggle: Original vs Annotated
                            c_space, c_toggle = st.columns([1.0, 1.4])
                            with c_toggle:
                                saved_view = st.session_state.get("live_camera_view_mode", "Annotated")
                                view_idx = 0 if saved_view == "Original" else 1
                                view_mode = st.radio(
                                    "View Mode",
                                    ["Original", "Annotated"],
                                    index=view_idx,
                                    horizontal=True,
                                    key="camera_view_toggle",
                                    label_visibility="collapsed"
                                )
                                st.session_state["live_camera_view_mode"] = view_mode

                            # Select image to show using cached data URI per view mode
                            is_annotated_view = view_mode == "Annotated" and st.session_state.get("live_snapshot_annotated_img") is not None
                            uri_key = "live_snapshot_annotated_uri" if is_annotated_view else "live_snapshot_orig_uri"
                            display_img = (
                                st.session_state["live_snapshot_annotated_img"]
                                if is_annotated_view
                                else st.session_state.get("live_snapshot_img")
                            )

                            if display_img is not None:
                                img_uri = st.session_state.get(uri_key)
                                if not img_uri:
                                    img_uri = live_cam_image_to_data_uri(display_img)
                                    st.session_state[uri_key] = img_uri
                                render_html_block(
                                    f"""
                                    <div class="camera-preview-frame">
                                        <img src="{img_uri}" alt="Captured Frame" />
                                        <div class="preview-badge-overlay">Captured frame</div>
                                    </div>
                                    """
                                )
                            else:
                                render_html_block(
                                    """
                                    <div class="camera-preview-frame">
                                        <div class="preview-badge-overlay">Sample frame (placeholder)</div>
                                    </div>
                                    """
                                )

                        # Action buttons below preview
                        col_b1, col_b2, _ = st.columns([1.8, 1.4, 1.3], gap="small")
                        with col_b1:
                            with st.container(key="btn_retake_snapshot"):
                                if st.button("Retake snapshot", icon=":material/photo_camera:", key="retake_snapshot_action", type="primary", width="stretch"):
                                    _clear_live_snapshot_state(bump_seq=True)
                                    st.rerun()
                        with col_b2:
                            with st.container(key="btn_clear_photo"):
                                if st.button("Clear photo", key="clear_photo_action", width="stretch"):
                                    _clear_live_snapshot_state(bump_seq=True)
                                    st.rerun()

                        # Synchronized state strip below captured preview (A2)
                        _snap_err_txt = st.session_state.get("live_snapshot_error")
                        _snap_res_list = st.session_state.get("live_snapshot_results") or ()
                        if _snap_err_txt:
                            render_html_block(_render_state_strip_html("Error", _snap_err_txt, "error"))
                        elif len(_snap_res_list) == 0:
                            render_html_block(_render_state_strip_html("No face found", "Snapshot analysed — no visible face detected.", "error"))
                        else:
                            render_html_block(_render_state_strip_html("Results ready", f"Snapshot analysed — {len(_snap_res_list)} face(s) detected.", "ready"))

                        # Expression settings card
                        with st.container(key="live_camera_expr_container"):
                            toggled_expr = st.checkbox(
                                "Also estimate visible expression",
                                value=include_expr,
                                key="live_camera_expr_checkbox",
                            )
                            render_html_block('<div class="expression-card-desc">Adds an expression label to each detected face.</div>')
                            if toggled_expr != include_expr:
                                st.session_state["live_expression"] = toggled_expr
                                res = st.session_state.get("live_snapshot_results")
                                orig_image = st.session_state.get("live_snapshot_img")
                                if res and orig_image:
                                    boxes = [box for box, _ in res]
                                    preds = [pred for _, pred in res]
                                    if toggled_expr:
                                        _render_snapshot_results_slot(
                                            snapshot_results_slot,
                                            "analysing",
                                            analysing_msg="Estimating visible expressions for detected faces…",
                                        )
                                        try:
                                            emotion_predictor, _ = cached_emotion_predictor()
                                            def _guarded_snap_toggle():
                                                with inference_slot(timeout_s=60.0):
                                                    return emotion_predictor.predict(orig_image, mode=EMOTION_TTA5, boxes=tuple(boxes))
                                            emotion_results = _run_with_timeout(
                                                _guarded_snap_toggle,
                                                timeout_s=60.0,
                                            )
                                            for pred, emotion in zip(preds, emotion_results):
                                                pred["emotion"] = emotion["emotion"]
                                            st.session_state["live_snapshot_warning"] = None
                                        except Exception as exc:
                                            LOGGER.error("snapshot_expression_toggle_failed error_type=%s", type(exc).__name__, exc_info=True)
                                            st.session_state["live_snapshot_warning"] = (
                                                "Visible expression analysis could not run. "
                                                "Age and gender results are still shown."
                                            )
                                    else:
                                        for pred in preds:
                                            pred.pop("emotion", None)
                                        st.session_state["live_snapshot_warning"] = None
                                    st.session_state["live_snapshot_annotated_img"] = draw_live_camera_detections(orig_image, boxes, preds)
                                    st.session_state["live_snapshot_annotated_uri"] = None
                                    st.session_state["live_snapshot_crop_uris"] = None
                                else:
                                    st.session_state["live_snapshot_warning"] = None
                                st.rerun()

                    else:
                        # No snapshot captured yet - display camera input widget inside container card
                        snap_seq = st.session_state.get("live_snapshot_seq", 0)
                        with st.container(key="live_camera_display_card"):
                            camera_file = st.camera_input(
                                "Camera Preview",
                                key=f"live_cam_input_{snap_seq}",
                                label_visibility="collapsed",
                            )
                            render_html_block(render_camera_error_banner_html())

                        snap_left_strip_slot = st.empty()
                        if camera_file is None:
                            st.session_state["live_snapshot_error"] = None
                            st.session_state["live_snapshot_warning"] = None
                            st.session_state["live_snapshot_failed_key"] = None
                            snap_left_strip_slot.markdown(
                                _render_state_strip_html("Waiting for input", "Ready — click Take Photo to capture a snapshot.", "waiting", snap_sync=True, py_status="waiting"),
                                unsafe_allow_html=True,
                            )
                        else:
                            snap_left_strip_slot.markdown(
                                _render_state_strip_html("Snapshot captured", "Processing captured snapshot…", "working", snap_sync=True, py_status="working"),
                                unsafe_allow_html=True,
                            )
                            try:
                                image_bytes = camera_file.getvalue()
                            except Exception as read_exc:
                                LOGGER.error("snapshot_read_failed error_type=%s", type(read_exc).__name__, exc_info=True)
                                image_bytes = b""
                            capture_token = f"{snap_seq}:{hashlib.sha256(image_bytes).hexdigest()}"
                            if st.session_state.get("live_snapshot_failed_key") == capture_token and st.session_state.get("live_snapshot_error"):
                                snap_left_strip_slot.markdown(
                                    _render_state_strip_html("Error", st.session_state["live_snapshot_error"], "error"),
                                    unsafe_allow_html=True,
                                )
                            if st.session_state.get("live_snapshot_failed_key") != capture_token:
                                snap_deadline = time.monotonic() + 60.0
                                snap_left_strip_slot.markdown(
                                    _render_state_strip_html("Detecting faces", "Decoding snapshot and detecting faces…", "working"),
                                    unsafe_allow_html=True,
                                )
                                _render_snapshot_results_slot(
                                    snapshot_results_slot,
                                    "analysing",
                                    analysing_msg="Snapshot captured — decoding image and detecting faces…",
                                )
                                decode_err = None
                                image = None
                                try:
                                    load_group_face_detector()
                                    image = _run_with_timeout(
                                        lambda: decode_image(image_bytes, max_bytes=MAX_UPLOAD_BYTES, max_pixels=MAX_IMAGE_PIXELS),
                                        timeout_s=max(5.0, snap_deadline - time.monotonic()),
                                    )
                                except ImageValidationError as exc:
                                    LOGGER.warning("snapshot_decode_validation_failed error=%s", str(exc))
                                    decode_err = str(exc)
                                except TimeoutError as exc:
                                    decode_err = str(exc)
                                except Exception as exc:
                                    LOGGER.error("snapshot_decode_failed error_type=%s", type(exc).__name__, exc_info=True)
                                    decode_err = f"Could not decode captured snapshot ({type(exc).__name__}). Click Clear photo and try again."

                                if decode_err or image is None:
                                    st.session_state["live_snapshot_error"] = decode_err or "Could not decode captured snapshot."
                                    st.session_state["live_snapshot_warning"] = None
                                    st.session_state["live_snapshot_failed_key"] = capture_token
                                else:
                                    try:
                                        if selected_backend == "clientscan":
                                            load_clientscan_model()
                                        else:
                                            if load_model() is None:
                                                _err_info = (st.session_state.get("_model_runtime_errors") or {}).get("gra_net_compact", {})
                                                _err_hint = _err_info.get("detail") or "Check Settings → Model."
                                                raise RuntimeError(f"The local GRA_Net model is unavailable ({_err_hint}).")
                                        analysis_results, analysis_error, analysis_truncated = _run_with_timeout(
                                            lambda: analyze_decoded_image(image, selected_backend),
                                            timeout_s=max(5.0, snap_deadline - time.monotonic()),
                                        )
                                    except TimeoutError as exc:
                                        analysis_results, analysis_error, analysis_truncated = (), str(exc), False
                                    except Exception as exc:
                                        LOGGER.error("snapshot_model_init_or_infer_failed error_type=%s", type(exc).__name__, exc_info=True)
                                        analysis_results, analysis_error, analysis_truncated = (
                                            (),
                                            "The selected model could not complete snapshot analysis. Check Settings → Model.",
                                            False,
                                        )

                                    if analysis_error:
                                        st.session_state["live_snapshot_error"] = analysis_error
                                        st.session_state["live_snapshot_warning"] = None
                                        st.session_state["live_snapshot_failed_key"] = capture_token
                                    else:
                                        boxes = [box for box, _ in analysis_results] if analysis_results else []
                                        predictions = [pred for _, pred in analysis_results] if analysis_results else []
                                        warning_parts = []
                                        emotion_results = []
                                        if include_expr and boxes:
                                            _render_snapshot_results_slot(
                                                snapshot_results_slot,
                                                "analysing",
                                                analysing_msg="Analyzing visible facial expressions for detected faces…",
                                            )
                                            try:
                                                emotion_predictor, _ = cached_emotion_predictor()
                                                def _guarded_snap_emo():
                                                    with inference_slot(timeout_s=max(5.0, snap_deadline - time.monotonic())):
                                                        return emotion_predictor.predict(image, mode=EMOTION_TTA5, boxes=tuple(boxes))
                                                emotion_results = _run_with_timeout(
                                                    _guarded_snap_emo,
                                                    timeout_s=max(5.0, snap_deadline - time.monotonic()),
                                                )
                                                for pred, emotion in zip(predictions, emotion_results):
                                                    pred["emotion"] = emotion["emotion"]
                                            except Exception as exc:
                                                LOGGER.error("snapshot_expression_failed error_type=%s", type(exc).__name__, exc_info=True)
                                                warning_parts.append(
                                                    "Visible expression estimation failed. Age and gender results are shown below."
                                                )

                                        try:
                                            annotated_img = draw_live_camera_detections(image, boxes, predictions) if boxes else image
                                        except Exception as draw_exc:
                                            LOGGER.error("snapshot_annotation_failed error_type=%s", type(draw_exc).__name__, exc_info=True)
                                            annotated_img = image
                                            warning_parts.append("Could not render bounding box overlays on the preview frame.")

                                        # Save to history without hiding failures from logs/UI
                                        try:
                                            snapshot_analysis_id = get_analysis_id("Live Camera Snapshot", image_bytes)
                                            save_history(getattr(camera_file, "name", "camera_snapshot"), "Live Camera Snapshot", predictions, image_data=image_bytes)
                                            if include_expr and emotion_results:
                                                save_emotion_history(image_bytes, emotion_results, EMOTION_TTA5, analysis_id=snapshot_analysis_id)
                                        except Exception as hist_exc:
                                            LOGGER.warning("snapshot_history_save_failed error_type=%s", type(hist_exc).__name__, exc_info=True)
                                            warning_parts.append("Analysis completed, but saving to history failed.")

                                        st.session_state["live_snapshot_error"] = None
                                        st.session_state["live_snapshot_failed_key"] = None
                                        st.session_state["live_snapshot_warning"] = " ".join(warning_parts) if warning_parts else None
                                        st.session_state["live_snapshot_raw_bytes"] = image_bytes
                                        st.session_state["live_snapshot_img"] = image
                                        st.session_state["live_snapshot_results"] = analysis_results
                                        st.session_state["live_snapshot_annotated_img"] = annotated_img
                                        st.session_state["live_snapshot_annotated_uri"] = None
                                        st.session_state["live_snapshot_orig_uri"] = None
                                        st.session_state["live_snapshot_crop_uris"] = None
                                        st.session_state["live_camera_view_mode"] = "Annotated"
                                        st.rerun()

                        # Expression settings card below camera input (no redundant rerun while camera is open)
                        with st.container(key="live_camera_expr_container"):
                            toggled_expr = st.checkbox(
                                "Also estimate visible expression",
                                value=include_expr,
                                key="live_camera_expr_checkbox",
                            )
                            st.markdown('<div class="expression-card-desc">Adds an expression label to each detected face.</div>', unsafe_allow_html=True)
                            st.session_state["live_expression"] = toggled_expr

                    _safe_html_bridge(render_camera_coordinator_js(page_mode="live_camera", camera_mode="Snapshot"), height=0)

                else:
                    # Live Stream Mode Dashboard (Decoupled native <video> + <canvas> + single in-flight HTTP)
                    if not secure_camera_context:
                        st.warning("Live camera is blocked on plain HTTP. Open localhost on this computer or use HTTPS on another device. Snapshot mode may still be available.")
                    else:
                        if not st.session_state.get("_user_touched_live_expr"):
                            st.session_state["live_expression"] = st.session_state.get("expr_default", False)
                        include_live_expression = st.session_state.get("live_expression", False)
                        dev_show_timing = bool(st.session_state.get("dev_show_live_timing", False))
                        mount_live_routes_on_streamlit()
                        from services.live_auth import issue_live_session_token, session_timing_prefix
                        _live_sid = _get_or_init_live_session_id()
                        _live_owner_uid = CURRENT_USER_ID or f"guest:{_live_sid}"
                        _live_token = issue_live_session_token(
                            session_id=_live_sid,
                            owner_uid=_live_owner_uid,
                            allow_dev_timing=dev_show_timing,
                            parent_session_id=_get_current_st_session_id(),
                        )
                        _live_warm_key = f"{selected_backend}:{int(bool(include_live_expression))}"
                        if st.session_state.get("_last_live_warm_key") != _live_warm_key:
                            st.session_state["_last_live_warm_key"] = _live_warm_key
                            threading.Thread(
                                target=lambda _b=selected_backend, _e=bool(include_live_expression): warmup_live_models(
                                    backend=_b,
                                    include_emotion=_e,
                                    root=BASE_DIR,
                                    registry=MODEL_REGISTRY,
                                ),
                                name="AgeVisionLiveWarmup",
                                daemon=True,
                            ).start()

                        with st.container(key="live_cam_mode_panel_stream"):
                            with st.container(key="live-camera-stream-card"):
                                _stream_html_parts = [
                                    render_live_stream_stage_html(
                                        backend=selected_backend,
                                        dev_timing=dev_show_timing,
                                        max_send_side=LIVE_MAX_SEND_SIDE,
                                        jpeg_quality=LIVE_JPEG_QUALITY,
                                        timeout_ms=LIVE_REQUEST_TIMEOUT_MS,
                                        hide_stale_ms=LIVE_BOX_HIDE_STALE_MS,
                                        live_token=_live_token,
                                    ),
                                    render_camera_error_banner_html(),
                                    render_device_selector_widget(),
                                    render_live_metrics_bar(),
                                ]
                                if dev_show_timing:
                                    _stream_html_parts.append(
                                        '<div id="live-dev-timing-mount">'
                                        + render_live_timing_debug_html(
                                            get_live_timing_tracker().get_summary(
                                                client_prefix=session_timing_prefix(_live_sid)
                                            )
                                        )
                                        + "</div>"
                                    )
                                render_html_block("".join(_stream_html_parts))

                                # Divider
                                st.markdown('<div class="live-stream-divider" style="height: 1px; background: #26263D; margin: 14px 0 12px 0;"></div>', unsafe_allow_html=True)

                                # Expression Checkbox
                                @st.fragment
                                def render_live_expression_control():
                                    with st.container(key="live_camera_expr_container_stream"):
                                        st.checkbox(
                                            "Also estimate visible expression",
                                            value=st.session_state.get("live_expression", False),
                                            key="live_expression_stream",
                                            on_change=_sync_live_expression,
                                        )
                                        st.markdown('<div class="expression-card-desc">Adds an expression label to each detected face.</div>', unsafe_allow_html=True)

                                def _sync_live_expression():
                                    st.session_state["_user_touched_live_expr"] = True
                                    st.session_state["live_expression"] = st.session_state["live_expression_stream"]

                                render_live_expression_control()
                        _safe_html_bridge(
                            render_camera_coordinator_js(
                                page_mode="live_camera",
                                camera_mode="Live Stream",
                                stream_playing=False,
                            ),
                            height=0,
                        )
                        _safe_html_bridge(render_native_live_controller_js(), height=0)

            # Right Column: Results Panel
            with col_res:
                if selected_camera_mode == "Snapshot":
                    snapshot_error = st.session_state.get("live_snapshot_error")
                    snapshot_results = st.session_state.get("live_snapshot_results")
                    snapshot_warning = st.session_state.get("live_snapshot_warning")
                    if snapshot_error:
                        with snapshot_results_slot.container():
                            st.markdown(
                                clean_html_string(
                                    """
                                    <div class="results-panel-header">
                                        <h3 class="results-panel-title">Results</h3>
                                        <span class="results-count-badge badge-error">Error</span>
                                    </div>
                                    """
                                )
                                + render_error_results_card_html(
                                    "Error analysing snapshot",
                                    snapshot_error,
                                ),
                                unsafe_allow_html=True,
                            )
                            if st.button("Retry analysis", key="snap_retry_btn", type="primary"):
                                _clear_all_streamlit_model_caches(only_if_errored=True)
                                st.session_state["live_snapshot_failed_key"] = None
                                st.session_state["live_snapshot_error"] = None
                                st.rerun()
                    elif snapshot_results is not None:
                        if len(snapshot_results) == 0:
                            _render_snapshot_results_slot(
                                snapshot_results_slot,
                                "no_face",
                                warning_msg=snapshot_warning,
                            )
                        else:
                            _render_snapshot_results_slot(
                                snapshot_results_slot,
                                "results",
                                results=snapshot_results,
                                orig_image=st.session_state.get("live_snapshot_img"),
                                warning_msg=snapshot_warning,
                            )
                    else:
                        _render_snapshot_results_slot(snapshot_results_slot, "waiting")
                else:
                    snapshot_results_slot.empty()
                    with st.container(key="live_cam_res_panel_stream"):
                        if secure_camera_context:
                            render_html_block(render_native_live_results_shell_html())
                        else:
                            render_html_block(
                                """
                                <div class="results-panel-header">
                                    <h3 class="results-panel-title">Detected faces</h3>
                                    <span class="results-count-badge">Unavailable</span>
                                </div>
                                """
                            )
                            render_html_block(
                                render_camera_unavailable_card_html(
                                    message="Live stream is unavailable. Connect a webcam or switch to Snapshot mode."
                                )
                            )


        # ============================================================
        # ANALYTICS
        # ============================================================
        elif page == "🕘 History" and history_view == "Emotion History":
            render_page_header("History / Emotion History")
            st.markdown('<div class="section-title">🎭 Expression Prediction History</div>', unsafe_allow_html=True)
            try:
                emotion_history = load_emotion_history()
            except Exception:
                st.error("Expression history is temporarily unavailable. Please try again.")
            else:
                if emotion_history.empty:
                    render_html_block(
                        render_empty_results_card_html(
                            "No expression history yet",
                            "Analyze a portrait, snapshot, or upload to record expression history for this session.",
                        )
                    )
                else:
                    emotion_view = emotion_history.drop(columns=["Analysis ID"], errors="ignore").copy()
                    if "Timestamp" in emotion_view.columns:
                        emotion_view.insert(0, "Time", emotion_view["Timestamp"].map(_format_local_timestamp))
                        emotion_csv = emotion_view.rename(columns={"Time": "Local Time"})
                        emotion_table = emotion_view.drop(columns=["Timestamp"], errors="ignore")
                    else:
                        emotion_csv = emotion_view
                        emotion_table = emotion_view
                    if theme_preference == "Light":
                        _render_light_history_table(emotion_table)
                    else:
                        st.dataframe(emotion_table, width="stretch", hide_index=True)
                    from services.exports import dataframe_to_safe_csv
                    st.download_button(
                        "Download expression history as CSV",
                        data=dataframe_to_safe_csv(emotion_csv),
                        file_name="my_emotion_history.csv",
                        mime="text/csv",
                    )

        elif page == "🕘 History" and history_view == "Analytics / Statistics":
            _ensure_pandas()
            render_page_header("History / Analytics & Statistics")

            st.markdown(
                '<div class="section-title">📈 Analytics / Statistics</div>',
                unsafe_allow_html=True
            )
            try:
                df = load_user_history()
            except Exception:
                st.error("Analytics are temporarily unavailable. Please try again.")
            else:
                if df.empty:
                    st.info("Analytics will appear after predictions are made in this session/account.")
                else:
                    metric1, metric2, metric3, metric4 = st.columns(4)
                    metric1.metric("Predictions", len(df))
                    metric2.metric("Average estimated age", f"{df['Estimated Age'].mean():.1f}")
                    metric3.metric("Male estimates", int((df["Gender"] == "Male").sum()))
                    metric4.metric("Female estimates", int((df["Gender"] == "Female").sum()))
                    st.subheader("Gender estimates")
                    render_bar_chart(df["Gender"].value_counts())
                    st.subheader("Age groups")
                    render_bar_chart(df["Age Group"].value_counts())
                    emotion_metrics = load_emotion_history()
                    st.subheader("Expression summary")
                    if emotion_metrics.empty:
                        st.info("Expression statistics will appear after expression analysis.")
                    else:
                        render_bar_chart(emotion_metrics["Emotion"].value_counts())
                        emotion_metrics["Day"] = pd.to_datetime(emotion_metrics["Timestamp"], utc=True, errors="coerce").dt.date
                        trend = emotion_metrics.dropna(subset=["Day"]).groupby(["Day", "Emotion"]).size().unstack(fill_value=0)
                        if not trend.empty:
                            st.subheader("Expression trend")
                            render_line_chart(trend)
        # ============================================================
        # HISTORY
        # ============================================================

        elif page == "🕘 History":
            _ensure_pandas()
            with st.container(key="history_page_root"):
                render_html_block(render_history_header_html())

                history_loading_slot = st.empty() if not IS_GUEST else None
                if history_loading_slot is not None:
                    history_loading_slot.markdown(render_history_loading_skeleton_html(), unsafe_allow_html=True)
                try:
                    df = load_user_history()
                except Exception as exc:
                    if history_loading_slot is not None:
                        history_loading_slot.empty()
                    LOGGER.error("history_load_failed error_type=%s", type(exc).__name__)
                    render_html_block(
                        render_history_error_card_html(
                            "Your private history is temporarily unavailable",
                            "Please try again later. Saved prediction records remain intact.",
                        )
                    )
                else:
                    if history_loading_slot is not None:
                        history_loading_slot.empty()
                    if not df.empty:
                        try:
                            emotion_rows = load_emotion_history()
                        except Exception:
                            emotion_rows = pd.DataFrame()
                        if not emotion_rows.empty:
                            emotion_lookup = emotion_rows[["Analysis ID", "Face", "Emotion"]].drop_duplicates(["Analysis ID", "Face"])
                            df = df.merge(emotion_lookup, how="left", on=["Analysis ID", "Face"])
                        else:
                            df["Emotion"] = "Not analyzed"
                        df["Emotion"] = df["Emotion"].fillna("Not analyzed")
                        df["Time"] = df["Timestamp"].map(_format_local_timestamp)
                        valid_dates = pd.to_datetime(df["Timestamp"], utc=True, errors="coerce").dropna().dt.date
                    else:
                        valid_dates = pd.Series(dtype="object")

                    today_local = datetime.now().astimezone().date()
                    if not valid_dates.empty:
                        date_bounds = (min(valid_dates), max(valid_dates))
                    else:
                        date_bounds = (today_local, today_local)
                    min_picker_date = min(date_bounds[0], today_local)
                    max_picker_date = max(date_bounds[1], today_local)

                    emotion_options = ["All"]
                    if not df.empty and "Emotion" in df.columns:
                        emotion_options += sorted(
                            value for value in df["Emotion"].dropna().unique() if value != "Not analyzed"
                        )
                        if (df["Emotion"] == "Not analyzed").any():
                            emotion_options.append("Not analyzed")

                    prev_known_bounds = st.session_state.get("_history_known_bounds")
                    if "history_applied_filters" not in st.session_state:
                        st.session_state["history_applied_filters"] = {
                            "search": "",
                            "gender": "All",
                            "age_range": (0, 100),
                            "expression": "All",
                            "dates": date_bounds,
                        }
                        st.session_state.setdefault("history_date_range", date_bounds)
                    elif prev_known_bounds != date_bounds:
                        if st.session_state["history_applied_filters"].get("dates") == prev_known_bounds:
                            st.session_state["history_applied_filters"]["dates"] = date_bounds
                        cur_staged_dates = st.session_state.get("history_date_range")
                        if cur_staged_dates == prev_known_bounds or cur_staged_dates is None:
                            st.session_state["history_date_range"] = date_bounds
                    st.session_state["_history_known_bounds"] = date_bounds

                    # Clamp staged widget defaults cleanly before instantiation
                    if st.session_state.get("history_expression_filter") not in emotion_options:
                        st.session_state["history_expression_filter"] = "All"
                    st.session_state.setdefault("history_search_text", "")
                    st.session_state.setdefault("history_gender_filter", "All")
                    st.session_state.setdefault("history_age_range", (0, 100))
                    st.session_state.setdefault("history_date_range", date_bounds)
                    cur_dr = st.session_state.get("history_date_range", date_bounds)
                    if isinstance(cur_dr, (list, tuple)) and len(cur_dr) == 2:
                        clamped_start = max(min_picker_date, min(max_picker_date, cur_dr[0]))
                        clamped_end = max(clamped_start, min(max_picker_date, cur_dr[1]))
                        st.session_state["history_date_range"] = (clamped_start, clamped_end)
                    else:
                        st.session_state["history_date_range"] = date_bounds

                    # Filter strictly using committed history_applied_filters (updated on Apply / Reset)
                    applied = st.session_state["history_applied_filters"]
                    filtered = df.copy()
                    if not filtered.empty:
                        if applied.get("search"):
                            q_txt = str(applied["search"])
                            mask = filtered.astype(str).apply(
                                lambda col: col.str.contains(q_txt, case=False, regex=False)
                            ).any(axis=1)
                            filtered = filtered[mask]
                        if applied.get("gender", "All") != "All":
                            filtered = filtered[filtered["Gender"] == applied["gender"]]
                        if applied.get("expression", "All") != "All":
                            filtered = filtered[filtered["Emotion"] == applied["expression"]]
                        app_dates = applied.get("dates", ())
                        if isinstance(app_dates, (list, tuple)) and len(app_dates) == 2:
                            row_dates = pd.to_datetime(filtered["Timestamp"], utc=True, errors="coerce").dt.date
                            filtered = filtered[(row_dates >= app_dates[0]) & (row_dates <= app_dates[1])]
                        age_lo, age_hi = applied.get("age_range", (0, 100))
                        filtered = filtered[filtered["Estimated Age"].between(age_lo, age_hi)]

                    total_count, single_count, group_count = compute_history_stats(filtered)
                    page_size = 25
                    page_count = max(1, (len(filtered) + page_size - 1) // page_size)
                    current_page = max(1, min(page_count, int(st.session_state.get("history_page", 1))))
                    st.session_state["history_page"] = current_page
                    shown = filtered.iloc[(current_page - 1) * page_size:current_page * page_size] if not filtered.empty else filtered

                    # 2. STAT CARDS
                    render_html_block(render_history_stat_cards_html(total_count, single_count, group_count))

                    # 3. FILTER / TOOLBAR BAR + COLLAPSIBLE MORE FILTERS
                    with st.container(key="history_toolbar_card"):
                        tb_left_wrap, tb_right_wrap = st.columns([1.65, 1.0], gap="medium")
                        with tb_left_wrap:
                            with st.container(key="history_toolbar_left"):
                                lbl_c, date_c, apply_c, reset_c = st.columns([0.9, 1.8, 0.8, 0.8], gap="small")
                                lbl_c.markdown(render_history_date_label_html(), unsafe_allow_html=True)
                                date_c.date_input(
                                    "Date Range",
                                    min_value=min_picker_date,
                                    max_value=max_picker_date,
                                    key="history_date_range",
                                    label_visibility="collapsed",
                                )
                                apply_c.button(
                                    "Apply",
                                    key="history_btn_apply",
                                    type="primary",
                                    on_click=_apply_history_filters,
                                )
                                reset_c.button(
                                    "Reset",
                                    key="history_btn_reset",
                                    type="secondary",
                                    on_click=_reset_history_filters,
                                    args=(date_bounds,),
                                )
                        with tb_right_wrap:
                            with st.container(key="history_toolbar_right"):
                                pg_txt_c, prev_c, chip_c, next_c = st.columns([1.1, 1.1, 0.6, 0.9], gap="small")
                                pg_txt_c.markdown(
                                    render_history_page_label_html(current_page, page_count),
                                    unsafe_allow_html=True,
                                )
                                prev_c.button(
                                    "< Previous",
                                    key="history_page_prev",
                                    type="secondary",
                                    disabled=(current_page <= 1),
                                    on_click=_step_history_page,
                                    args=(-1, page_count),
                                )
                                chip_c.button(
                                    f"{current_page}",
                                    key="history_page_chip",
                                    type="secondary",
                                )
                                next_c.button(
                                    "Next >",
                                    key="history_page_next",
                                    type="secondary",
                                    disabled=(current_page >= page_count),
                                    on_click=_step_history_page,
                                    args=(1, page_count),
                                )

                    with st.container(key="history_more_filters"):
                        with st.expander("More Filters", expanded=False):
                            f_col1, f_col2, f_col3, f_col4 = st.columns(4, gap="medium")
                            f_col1.text_input(
                                "Search history",
                                placeholder="Gender, mode, emotion, or age group",
                                key="history_search_text",
                            )
                            f_col2.selectbox(
                                "Gender",
                                ["All", "Male", "Female"],
                                key="history_gender_filter",
                            )
                            f_col3.slider(
                                "Estimated age range",
                                0,
                                100,
                                key="history_age_range",
                            )
                            f_col4.selectbox(
                                "Expression",
                                emotion_options,
                                key="history_expression_filter",
                            )

                    # 4. RECORDS TABLE / EMPTY STATE
                    compact_cols = ["Time", "Mode", "Face", "Gender", "Estimated Age", "Age Group", "Emotion"]
                    present_compact = [c for c in compact_cols if c in shown.columns]
                    if df.empty:
                        render_html_block(
                            render_history_empty_card_html(
                                "No history yet",
                                "Run Single Person, Group Analysis, or Live Camera Snapshot to see results here.",
                            )
                        )
                    elif filtered.empty:
                        render_html_block(
                            render_history_empty_card_html(
                                "No history yet",
                                "No records match the active filters. Adjust filters or clear them to view all records.",
                            )
                        )
                        with st.container(key="history_empty_actions"):
                            st.button(
                                "Clear filters",
                                key="history_btn_clear_filters",
                                type="primary",
                                on_click=_reset_history_filters,
                                args=(date_bounds,),
                            )
                    else:
                        render_html_block(
                            render_history_records_table_html(
                                shown,
                                columns=present_compact,
                                table_label="Prediction history records",
                                mode="records",
                            )
                        )

                    # 5. BOTTOM ROW: EXPORT HISTORY & MANAGE HISTORY SIDE BY SIDE (~5:6 ratio)
                    bot_left, bot_right = st.columns([5, 6], gap="medium")
                    with bot_left:
                        with st.container(key="history_export_card"):
                            render_html_block(
                                render_history_card_heading_html(
                                    "Export History",
                                    "Download the displayed history records as a CSV file.",
                                    "download",
                                )
                            )
                            export_source = filtered if not df.empty else df
                            full_export = export_source.drop(columns=["Analysis ID"], errors="ignore").rename(columns={"Time": "Local Time"})
                            if not full_export.empty:
                                export_order = ["Timestamp", "Local Time"] + [
                                    c for c in full_export.columns if c not in ("Timestamp", "Local Time")
                                ]
                                full_export = full_export[[c for c in export_order if c in full_export.columns]]
                            from services.exports import dataframe_to_safe_csv
                            with st.container(key="history_export_csv"):
                                st.download_button(
                                    "Export History (CSV)",
                                    data=dataframe_to_safe_csv(full_export),
                                    file_name="my_prediction_history.csv",
                                    mime="text/csv",
                                    disabled=export_source.empty,
                                )

                    with bot_right:
                        with st.container(key="history_manage_card"):
                            render_html_block(
                                render_history_card_heading_html(
                                    "Manage History",
                                    "Select a record to remove from history.",
                                    "trash",
                                )
                            )
                            row_choices = (
                                {
                                    f"{row['Time']} · {row['Mode']} · Face {row['Face']} · {row['Gender']} · age {row['Estimated Age']}": (
                                        row["Analysis ID"],
                                        int(row["Face"]),
                                    )
                                    for _, row in shown.iterrows()
                                }
                                if not filtered.empty
                                else {}
                            )
                            sel_col, btn_col = st.columns([1.6, 1.0], gap="small")
                            if row_choices:
                                selected_row = sel_col.selectbox(
                                    "Choose a history row to remove",
                                    list(row_choices),
                                    key="history_delete_row_choice",
                                    label_visibility="collapsed",
                                )
                                selected_target = (row_choices[selected_row][0], row_choices[selected_row][1], selected_row)
                            else:
                                sel_col.selectbox(
                                    "Choose a history row to remove",
                                    ["No records available"],
                                    disabled=True,
                                    key="history_delete_row_choice_empty",
                                    label_visibility="collapsed",
                                )
                                selected_target = None

                            if btn_col.button(
                                "Remove Selected Record",
                                key="delete_history_row",
                                type="secondary",
                                disabled=(selected_target is None),
                            ):
                                st.session_state["_history_pending_delete_target"] = selected_target
                                st.rerun()

                            pending_target = st.session_state.get("_history_pending_delete_target")
                            if pending_target is not None and selected_target is not None and pending_target[:2] == selected_target[:2]:
                                st.markdown(
                                    f'<div class="hist-confirm-banner">Remove <strong>{_html.escape(selected_target[2], quote=True)}</strong> permanently?</div>',
                                    unsafe_allow_html=True,
                                )
                                conf_c1, conf_c2 = st.columns(2, gap="small")
                                if conf_c1.button(
                                    "Confirm Removal",
                                    key="history_btn_confirm_delete_row",
                                    type="secondary",
                                    width="stretch",
                                ):
                                    try:
                                        delete_history_row(*selected_target[:2])
                                        st.session_state.pop("_history_pending_delete_target", None)
                                        st.success("Selected history row deleted.")
                                        st.rerun()
                                    except Exception as exc:
                                        LOGGER.error("history_row_delete_failed error_type=%s", type(exc).__name__)
                                        render_html_block(
                                            render_history_error_card_html(
                                                "Could not delete record",
                                                "The selected history row could not be deleted.",
                                            )
                                        )
                                if conf_c2.button(
                                    "Cancel",
                                    key="history_btn_cancel_delete_row",
                                    type="secondary",
                                    width="stretch",
                                ):
                                    st.session_state.pop("_history_pending_delete_target", None)
                                    st.rerun()

                    # COLLAPSED DANGER ZONE BELOW BOTTOM ROW
                    if not df.empty:
                        with st.container(key="history_danger_zone"):
                            with st.expander("Danger zone", expanded=False):
                                confirm_delete = st.checkbox(
                                    "I understand this permanently deletes all my saved prediction history.",
                                    key="delete_history_all_confirm",
                                )
                                if st.button(
                                    "Delete all my history",
                                    type="secondary",
                                    disabled=not confirm_delete,
                                    key="delete_history_all",
                                ):
                                    try:
                                        delete_user_history()
                                        st.session_state.pop("_history_pending_delete_target", None)
                                        st.session_state["history_page"] = 1
                                        st.success("Your saved history was deleted.")
                                        st.rerun()
                                    except Exception as exc:
                                        LOGGER.error("history_delete_all_failed error_type=%s", type(exc).__name__)
                                        render_html_block(
                                            render_history_error_card_html(
                                                "Could not delete history",
                                                "History could not be deleted. Please try again later.",
                                            )
                                        )
        # ============================================================
        # SETTINGS
        # ============================================================

        elif page == "⚙️ Settings":
            from services.model_diagnostics import (
                evaluate_models_nonblocking,
                run_full_model_diagnostics,
            )

            # 1. Settings data before breadcrumb/content (SETTINGS_PAGE_CSS already injected)

            current_theme = st.session_state.get("theme_preference", "Dark")
            keep_history_pref = bool(
                st.session_state.get(
                    "toggle_keep_history",
                    st.session_state.get("keep_history", True),
                )
            )

            active_meta = MODEL_REGISTRY["models"].get(age_gender_model_id(selected_backend), {})
            model_name = active_meta.get("display_name", "AgeVision AI")
            model_version = str(active_meta.get("version", ""))
            input_size = active_meta.get("input_size", "224 × 224 RGB").replace("—", "×")
            input_range = str(active_meta.get("input_range", "ImageNet normalized"))
            face_detector = "YuNet + Haar"
            runs_val = "Locally, from a model file on this machine"

            diag_report = evaluate_models_nonblocking(
                BASE_DIR,
                MODEL_REGISTRY,
                recorded_errors=st.session_state.get("_model_runtime_errors"),
                previous_report=st.session_state.get("_model_diag_report"),
            )
            overall_status = diag_report["overall_status"]
            settings_hero_html = build_settings_hero_html(
                current_theme=current_theme,
                keep_history=keep_history_pref,
                overall_status=overall_status,
            )

            render_page_header("Settings")

            # 2. Compact Settings Hero Banner aligned to About AI visual structure
            st.markdown(
                settings_hero_html,
                unsafe_allow_html=True,
            )

            # 3. Balanced stacked sections matching About AI container width & rhythm
            with st.container(key="settings-page-container"):

                # -------------------------------------------------------------
                # SECTION 1: Appearance
                # -------------------------------------------------------------
                with st.container(key="settings-card-appearance"):
                    st.markdown(
                        build_settings_section_header_html(
                            "settings-appearance",
                            "Appearance",
                            "Choose your preferred color theme across the workspace.",
                        ),
                        unsafe_allow_html=True,
                    )

                    col_theme_light, col_theme_dark = st.columns(2, gap="medium")
                    with col_theme_light:
                        light_label = "**Light**  \nCrisp lavender-white UI"
                        st.button(
                            light_label,
                            key="theme_light",
                            width="stretch",
                            on_click=_on_select_theme,
                            args=("Light",),
                        )

                    with col_theme_dark:
                        dark_label = "**Dark**  \nDeep violet studio UI"
                        st.button(
                            dark_label,
                            key="theme_dark",
                            width="stretch",
                            on_click=_on_select_theme,
                            args=("Dark",),
                        )

                # -------------------------------------------------------------
                # SECTION 2: Privacy
                # -------------------------------------------------------------
                with st.container(key="settings-card-privacy"):
                    st.markdown(
                        build_settings_section_header_html(
                            "settings-privacy",
                            "Privacy",
                            "Control local history retention and optional runtime overlays.",
                        ),
                        unsafe_allow_html=True,
                    )

                    with st.container(key="settings-privacy-box"):
                        # Row 1: Keep session history
                        c_p1_text, c_p1_toggle = st.columns([6, 1], vertical_alignment="center")
                        with c_p1_text:
                            st.markdown(
                                build_privacy_row_html(
                                    "history",
                                    "Keep session history",
                                    "Past analyses stay available until you leave this session.",
                                ),
                                unsafe_allow_html=True,
                            )
                        with c_p1_toggle:
                            keep_val = st.toggle(
                                "Keep session history",
                                value=st.session_state.get("keep_history", True),
                                key="toggle_keep_history",
                                label_visibility="collapsed",
                            )
                            if keep_val != st.session_state.get("keep_history", True):
                                st.session_state["keep_history"] = keep_val

                        st.markdown('<div class="settings-divider"></div>', unsafe_allow_html=True)

                        # Row 2: Include expression estimate by default
                        c_p2_text, c_p2_toggle = st.columns([6, 1], vertical_alignment="center")
                        with c_p2_text:
                            st.markdown(
                                build_privacy_row_html(
                                    "smile",
                                    "Include expression estimate by default",
                                    "Uses more CPU on Analyze and Live Camera.",
                                ),
                                unsafe_allow_html=True,
                            )
                        with c_p2_toggle:
                            expr_val = st.toggle(
                                "Include expression estimate by default",
                                value=st.session_state.get("expr_default", False),
                                key="toggle_expr_default",
                                label_visibility="collapsed",
                            )
                            if expr_val != st.session_state.get("expr_default", False):
                                st.session_state["expr_default"] = expr_val
                                if not st.session_state.get("_user_touched_analyze_expr"):
                                    st.session_state["include_ag44b_emotion"] = expr_val
                                if not st.session_state.get("_user_touched_live_expr"):
                                    st.session_state["live_expression"] = expr_val

                        st.markdown('<div class="settings-divider"></div>', unsafe_allow_html=True)

                        # Row 3: Developer: show live timing (off by default)
                        c_p3_text, c_p3_toggle = st.columns([6, 1], vertical_alignment="center")
                        with c_p3_text:
                            st.markdown(
                                build_privacy_row_html(
                                    "gauge",
                                    "Developer: show live timing",
                                    "Show rolling p50/p95 per-stage latency telemetry on Live Camera.",
                                ),
                                unsafe_allow_html=True,
                            )
                        with c_p3_toggle:
                            dev_timing_val = st.toggle(
                                "Developer: show live timing",
                                value=st.session_state.get("dev_show_live_timing", False),
                                key="toggle_dev_show_live_timing",
                                label_visibility="collapsed",
                            )
                            if dev_timing_val != st.session_state.get("dev_show_live_timing", False):
                                st.session_state["dev_show_live_timing"] = dev_timing_val

                # -------------------------------------------------------------
                # SECTION 3: Model & Runtime Diagnostics (Two-column About-AI layout)
                # -------------------------------------------------------------
                with st.container(key="settings-card-model"):
                    st.markdown(
                        build_settings_section_header_html(
                            "settings-model",
                            "Model",
                            "Active model specifications, local runtime status, and quick verification diagnostics.",
                        ),
                        unsafe_allow_html=True,
                    )

                    col_model_main, col_model_side = st.columns([1.45, 1], gap="medium")

                    with col_model_main:
                        with st.container(key="settings-model-spec-box"):
                            status_low = (overall_status or "").strip().lower()
                            status_tone = (
                                "ready"
                                if status_low == "ready"
                                else ("neutral" if status_low == "not tested" else "warn")
                            )
                            model_rows = [
                                ("Active model", model_name, False),
                                ("Input size", input_size, False),
                                ("Face detector", face_detector, False),
                                ("Runtime status", overall_status, True),
                                ("Runs", runs_val, False),
                            ]

                            for idx, (k, v, is_status) in enumerate(model_rows):
                                val_escaped = _html.escape(str(v), quote=True)
                                if is_status:
                                    value_markup = (
                                        f'<span class="settings-status-pill settings-status-pill--{status_tone}">'
                                        '<span class="settings-status-dot" aria-hidden="true"></span>'
                                        f'{val_escaped}</span>'
                                    )
                                else:
                                    value_markup = val_escaped
                                st.markdown(
                                    f"""<div class="settings-model-row">
        <span class="settings-model-key">{_html.escape(str(k), quote=True)}</span>
        <span class="settings-model-value">{value_markup}</span>
        </div>""",
                                    unsafe_allow_html=True,
                                )
                                if idx < len(model_rows) - 1:
                                    st.markdown('<div class="settings-divider"></div>', unsafe_allow_html=True)

                            st.markdown('<div class="settings-divider"></div>', unsafe_allow_html=True)
                            diag_c1, diag_c2 = st.columns(2, gap="medium")
                            with diag_c1:
                                if st.button("Run Model Diagnostics", key="btn_run_model_diagnostics", type="primary", width="stretch"):
                                    with st.spinner("Running local model & runtime checks…"):
                                        report_out, err_out = run_full_model_diagnostics(
                                            BASE_DIR,
                                            MODEL_REGISTRY,
                                            selected_backend=selected_backend,
                                        )
                                        st.session_state["_model_diag_report"] = report_out
                                        if err_out:
                                            st.session_state["_model_runtime_errors"] = err_out
                                        else:
                                            st.session_state.pop("_model_runtime_errors", None)
                                    st.rerun()
                            with diag_c2:
                                if st.button("Reinitialize Model Cache", key="btn_reinit_models", type="secondary", width="stretch"):
                                    _clear_all_streamlit_model_caches(only_if_errored=False)
                                    st.session_state["_model_reinit_notice"] = "Runtime caches cleared. Models will reinitialize on next check or inference."
                                    st.rerun()

                            reinit_msg = st.session_state.pop("_model_reinit_notice", None)
                            if reinit_msg:
                                st.info(reinit_msg)

                            from services.model_diagnostics import is_developer_diagnostics_authorized

                            if is_developer_diagnostics_authorized(
                                user_id=CURRENT_USER_ID,
                                user_email=st.session_state.get("authenticated_user_email"),
                                is_guest=IS_GUEST,
                            ):
                                with st.expander("Developer Diagnostics", expanded=False):
                                    env_meta = diag_report["environment"]
                                    st.caption(
                                        f"Python {env_meta['python_version']} ({'Compatible 3.11' if env_meta['python_compatible'] else 'Incompatible — use Python 3.11 venv'}) · "
                                        f"OS: {env_meta['platform']}"
                                    )
                                    st.caption(f"Executable: {env_meta['executable']}")
                                    pkg_summary = ", ".join(
                                        f"{pkg}={ver or 'MISSING'}"
                                        for pkg, ver in env_meta["packages"].items()
                                    )
                                    st.caption(f"Packages: {pkg_summary}")
                                    for mid, mrow in diag_report["models"].items():
                                        lat_str = f" · {mrow['latency_ms']} ms" if mrow.get("latency_ms") is not None else ""
                                        st.markdown(
                                            f"**{mrow['display_name']}** (`{mid}`): **{mrow['status']}**{lat_str} — {mrow['detail']}  \n"
                                            f"Path: `{mrow['path']}` ({mrow['size_mb']} MB)"
                                        )
                                        if mrow.get("traceback"):
                                            st.code(mrow["traceback"], language="text")

                    with col_model_side:
                        with st.container(key="settings-model-summary-box"):
                            st.markdown(
                                build_model_runtime_summary_html(
                                    project_root=BASE_DIR,
                                    model_name=model_name,
                                    model_version=model_version,
                                    input_range=input_range,
                                    overall_status=overall_status,
                                    models_map=diag_report.get("models", {}),
                                ),
                                unsafe_allow_html=True,
                            )

            # 4. Anchor scroll & scrollspy for sidebar Settings sub-items
            explicit_sec = st.session_state.pop("_scroll_to_settings_section", None)
            has_explicit_scroll = bool(explicit_sec)
            target_sec = explicit_sec or st.session_state.get("anonymous_settings_section", "Appearance")
            target_id = {
                "Appearance": "settings-appearance",
                "Privacy": "settings-privacy",
                "Model": "settings-model",
            }.get(target_sec or "Appearance", "settings-appearance")
            import time as _st_t
            _safe_html_bridge(
                f"""
                <script>
                (function() {{
                    try {{
                        const pWin = window.parent || window;
                        const pDoc = pWin.document;
                        if (!pDoc) return;

                        function findSettingsScroller() {{
                            const probe = pDoc.querySelector('.st-key-settings-card-model') || pDoc.getElementById('settings-model');
                            if (probe) {{
                                let cur = probe.parentElement;
                                while (cur && cur !== pDoc.body) {{
                                    if (cur.scrollHeight > cur.clientHeight + 4) {{
                                        const st = pWin.getComputedStyle(cur);
                                        if (/(auto|scroll|overlay)/.test(st.overflowY || '')) return cur;
                                    }}
                                    cur = cur.parentElement;
                                }}
                            }}
                            return pDoc.querySelector('[data-testid="stMain"]') || pDoc.querySelector('section.main') || pDoc.querySelector('.main');
                        }}

                        const container = findSettingsScroller();
                        const sectionDefs = [
                            {{ id: 'settings-appearance', sel: '.st-key-settings-card-appearance' }},
                            {{ id: 'settings-privacy', sel: '.st-key-settings-card-privacy' }},
                            {{ id: 'settings-model', sel: '.st-key-settings-card-model' }}
                        ];
                        const keyMap = {{
                            'settings-appearance': 'st-key-sub_item_appearance',
                            'settings-privacy': 'st-key-sub_item_privacy',
                            'settings-model': 'st-key-sub_item_model'
                        }};

                        function setActiveSettingsSub(activeId) {{
                            if (pWin.__ageVisionCurrentPageId !== 'settings' || !pDoc.querySelector('.st-key-settings-page-container')) return;
                            Object.entries(keyMap).forEach(([id, cls]) => {{
                                const btn = pDoc.querySelector('.' + cls + ' button');
                                if (!btn) return;
                                if (id === activeId) btn.classList.add('scrollspy-active');
                                else btn.classList.remove('scrollspy-active');
                            }});
                            if (activeId && pWin.location.hash !== '#' + activeId) {{
                                try {{ pWin.history.replaceState(null, '', '#' + activeId); }} catch (e) {{}}
                            }}
                        }}

                        function scrollToSettingsId(id, instant) {{
                            if (!container || !id) return;
                            pWin.__settingsScrollLockUntil = Date.now() + 900;
                            setActiveSettingsSub(id);
                            if (id === 'settings-appearance') {{
                                container.scrollTo({{ top: 0, behavior: instant ? 'auto' : 'smooth' }});
                                return;
                            }}
                            const def = sectionDefs.find(d => d.id === id);
                            const el = (def && pDoc.querySelector(def.sel)) || pDoc.getElementById(id);
                            if (el) {{
                                const cRect = container.getBoundingClientRect();
                                const eRect = el.getBoundingClientRect();
                                const targetTop = Math.max(0, (eRect.top - cRect.top) + container.scrollTop - 24);
                                container.scrollTo({{ top: targetTop, behavior: instant ? 'auto' : 'smooth' }});
                            }}
                        }}

                        const targetId = {json.dumps(target_id)};
                        const hasExplicitScroll = {json.dumps(has_explicit_scroll)};
                        if (hasExplicitScroll && targetId) {{
                            scrollToSettingsId(targetId, false);
                            const scrollLock = pWin.__settingsScrollLockUntil;
                            setTimeout(() => {{
                                if (pWin.__ageVisionCurrentPageId === 'settings' &&
                                    pWin.__settingsScrollLockUntil === scrollLock) {{
                                    scrollToSettingsId(targetId, true);
                                }}
                            }}, 380);
                        }} else {{
                            setActiveSettingsSub(targetId);
                        }}

                        function updateSettingsScrollSpy() {{
                            if (!container) return;
                            if (pWin.__ageVisionCurrentPageId !== 'settings') return;
                            if (!pDoc.querySelector('.st-key-settings-card-appearance')) return;
                            if (pWin.__settingsScrollLockUntil && Date.now() < pWin.__settingsScrollLockUntil) return;
                            if (container.scrollTop <= 24) {{
                                setActiveSettingsSub('settings-appearance');
                                return;
                            }}
                            const hasRealScroll = container.scrollHeight > container.clientHeight + 20;
                            if (hasRealScroll && (container.scrollTop + container.clientHeight) >= (container.scrollHeight - 12)) {{
                                setActiveSettingsSub('settings-model');
                                return;
                            }}
                            const cRect = container.getBoundingClientRect();
                            let activeId = 'settings-appearance';
                            for (const def of sectionDefs) {{
                                const el = pDoc.querySelector(def.sel) || pDoc.getElementById(def.id);
                                if (!el) continue;
                                const topOffset = el.getBoundingClientRect().top - cRect.top;
                                if (topOffset <= Math.min(180, cRect.height * 0.35)) {{
                                    activeId = def.id;
                                }}
                            }}
                            setActiveSettingsSub(activeId);
                        }}

                        if (pWin.__settingsSubClickHandler) {{
                            pDoc.removeEventListener('click', pWin.__settingsSubClickHandler, true);
                        }}
                        pWin.__settingsSubClickHandler = function(e) {{
                            for (const [id, cls] of Object.entries(keyMap)) {{
                                if (e.target.closest('.' + cls + ' button')) {{
                                    pWin.__settingsScrollLockUntil = Date.now() + 1400;
                                    setActiveSettingsSub(id);
                                    break;
                                }}
                            }}
                        }};
                        pDoc.addEventListener('click', pWin.__settingsSubClickHandler, true);

                        if (pWin.__settingsScrollObserver) {{
                            try {{ pWin.__settingsScrollObserver.disconnect(); }} catch (e) {{}}
                        }}
                        if (pWin.__settingsScrollHandler && container) {{
                            container.removeEventListener('scroll', pWin.__settingsScrollHandler);
                        }}
                        if (container) {{
                            let sTick = false;
                            pWin.__settingsScrollHandler = function() {{
                                if (!sTick) {{
                                    pWin.requestAnimationFrame(() => {{
                                        updateSettingsScrollSpy();
                                        sTick = false;
                                    }});
                                    sTick = true;
                                }}
                            }};
                            container.addEventListener('scroll', pWin.__settingsScrollHandler, {{ passive: true }});
                        }}
                    }} catch (e) {{}}
                }})();
                </script>
                <!-- nonce: {_st_t.time()} -->
                """,
                height=0,
            )

        # MODEL
        # ============================================================

        elif page == "ℹ️ About AI":
            about_breadcrumb_html = (
                '<div class="header-breadcrumb">'
                '<span class="breadcrumb-app">AgeVision AI</span> '
                '<span class="breadcrumb-sep">›</span> '
                '<span class="breadcrumb-parent">About AI</span> '
                '<span class="breadcrumb-sep">›</span> '
                '<span class="breadcrumb-current">How It Works</span>'
                '</div>'
            )

            with st.container(key="how-it-works-page-container"):
                render_html_block(about_breadcrumb_html + about_html)

            # Scroll-spy, deep-link, and Expression carousel controller via zero-height bridge (mounted after sections exist)
            import time as _spy_time
            scroll_spy_js = f"""
            <script>
            (function() {{
                try {{
                    const pWin = window.parent || window;
                    const pDoc = pWin.document;
                    if (!pDoc) return;

                    const sectionIds = [
                        'about-how-it-works',
                        'about-model',
                        'about-expression-model',
                        'about-dataset-training',
                        'about-evaluation',
                        'about-improvements',
                        'about-responsible-ai'
                    ];

                    const sectionTitles = {{
                        'about-how-it-works': 'How It Works',
                        'about-model': 'Model',
                        'about-expression-model': 'Expression Model',
                        'about-dataset-training': 'Dataset & Training',
                        'about-evaluation': 'Evaluation',
                        'about-improvements': 'Improvements',
                        'about-responsible-ai': 'Responsible AI'
                    }};

                    function getScrollContainer(probeEl) {{
                        const mainEl = pDoc.querySelector('[data-testid="stMain"]') || pDoc.querySelector('section.main') || pDoc.querySelector('.main');
                        if (mainEl && mainEl.scrollHeight > mainEl.clientHeight + 4) {{
                            return mainEl;
                        }}
                        const start = probeEl || pDoc.getElementById('about-how-it-works') || pDoc.getElementById('about-expression-model');
                        if (start) {{
                            let cur = start.parentElement;
                            while (cur && cur !== pDoc.body) {{
                                if (cur.scrollHeight > cur.clientHeight + 24) {{
                                    const st = pWin.getComputedStyle(cur);
                                    if (/(auto|scroll|overlay)/.test(st.overflowY || '')) {{
                                        return cur;
                                    }}
                                }}
                                cur = cur.parentElement;
                            }}
                        }}
                        return mainEl || pDoc.scrollingElement || null;
                    }}

                    function syncSidebarActive(anchorId) {{
                        if (!anchorId) return;
                        const links = pDoc.querySelectorAll('.sidebar-subnav-link, .about-subnav-link');
                        links.forEach(l => {{
                            const lAnchor = l.getAttribute('data-anchor') || (l.getAttribute('href') || '').replace('#', '');
                            if (lAnchor === anchorId) {{
                                l.classList.add('active');
                                l.setAttribute('data-active', 'true');
                                const subnavBox = pDoc.querySelector('.st-key-subnav_about');
                                const _subnavReady = !subnavBox || subnavBox.getBoundingClientRect().height >= 80;
                                const _reducedMotion = pWin.matchMedia && pWin.matchMedia('(prefers-reduced-motion: reduce)').matches;
                                const _smoothScroll = function(el, delta) {{
                                    if (!el || !delta) return;
                                    const nextTop = Math.max(0, el.scrollTop + delta);
                                    if (!_reducedMotion && typeof el.scrollTo === 'function') {{
                                        el.scrollTo({{ top: nextTop, behavior: 'smooth' }});
                                    }} else {{
                                        el.scrollTop = nextTop;
                                    }}
                                }};
                                if (_subnavReady && subnavBox && subnavBox.scrollHeight > subnavBox.clientHeight + 2) {{
                                    const sRect = subnavBox.getBoundingClientRect();
                                    const lRect = l.getBoundingClientRect();
                                    if (lRect.bottom > sRect.bottom - 6) {{
                                        _smoothScroll(subnavBox, lRect.bottom - sRect.bottom + 10);
                                    }} else if (lRect.top < sRect.top + 6) {{
                                        _smoothScroll(subnavBox, -(sRect.top - lRect.top + 10));
                                    }}
                                }}
                                const navContainer = pDoc.querySelector('.st-key-sb_nav');
                                const aboutGroup = pDoc.querySelector('.st-key-nav_group_about');
                                if (_subnavReady && navContainer && aboutGroup && navContainer.scrollHeight > navContainer.clientHeight + 2) {{
                                    const navRect = navContainer.getBoundingClientRect();
                                    const grpRect = aboutGroup.getBoundingClientRect();
                                    if (grpRect.bottom > navRect.bottom - 6) {{
                                        _smoothScroll(navContainer, grpRect.bottom - navRect.bottom + 10);
                                    }} else if (grpRect.top < navRect.top + 6) {{
                                        _smoothScroll(navContainer, -(navRect.top - grpRect.top + 8));
                                    }}
                                }}
                            }} else {{
                                l.classList.remove('active');
                                l.removeAttribute('data-active');
                            }}
                        }});
                        if (pWin.__ageVisionCurrentPageId === 'about' && pDoc.querySelector('.st-key-page_root_about')) {{
                            const breadcrumbCurrent = pDoc.querySelector('.st-key-page_root_about .header-breadcrumb .breadcrumb-current');
                            if (breadcrumbCurrent && sectionTitles[anchorId]) {{
                                breadcrumbCurrent.innerText = sectionTitles[anchorId];
                            }}
                        }}
                    }}

                    const scrollContainer = getScrollContainer();
                    let lastComputedActive = '';

                    function scrollToSection(anchorId, instant) {{
                        const targetEl = pDoc.getElementById(anchorId);
                        pWin.__aboutScrollLockUntil = Date.now() + 900;
                        const behavior = instant ? 'auto' : 'smooth';
                        if (anchorId === 'about-how-it-works') {{
                            const mainEl = pDoc.querySelector('[data-testid="stMain"]') || pDoc.querySelector('section.main');
                            const scroller = getScrollContainer(targetEl);
                            [scroller, mainEl, pDoc.scrollingElement, pDoc.documentElement].forEach(el => {{
                                if (el && typeof el.scrollTo === 'function') {{
                                    try {{ el.scrollTo({{ top: 0, behavior }}); }} catch (err) {{ el.scrollTop = 0; }}
                                }}
                            }});
                            try {{ pWin.scrollTo({{ top: 0, behavior }}); }} catch (err) {{}}
                            if (!instant) {{
                                setTimeout(() => {{
                                    [scroller, mainEl, pDoc.scrollingElement, pDoc.documentElement].forEach(el => {{
                                        if (el && el.scrollTop > 0) el.scrollTop = 0;
                                    }});
                                }}, 420);
                            }}
                            return;
                        }}
                        if (!targetEl) return;
                        const scroller = getScrollContainer(targetEl);
                        if (scroller) {{
                            const cRect = scroller.getBoundingClientRect();
                            const eRect = targetEl.getBoundingClientRect();
                            const rawTop = Math.max(0, (eRect.top - cRect.top) + scroller.scrollTop - 24);
                            const maxScroll = Math.max(0, scroller.scrollHeight - scroller.clientHeight);
                            const intendedTop = Math.min(rawTop, maxScroll);
                            scroller.scrollTo({{ top: intendedTop, behavior }});
                            if (!instant) {{
                                setTimeout(() => {{
                                    const sc2 = getScrollContainer(targetEl);
                                    if (!sc2) return;
                                    const max2 = Math.max(0, sc2.scrollHeight - sc2.clientHeight);
                                    const r2 = Math.min(Math.max(0, (targetEl.getBoundingClientRect().top - sc2.getBoundingClientRect().top) + sc2.scrollTop - 24), max2);
                                    if (Math.abs(sc2.scrollTop - intendedTop) > 24) {{
                                        sc2.scrollTop = r2;
                                    }}
                                }}, 420);
                            }}
                        }} else {{
                            try {{ targetEl.scrollIntoView({{ behavior, block: 'start' }}); }} catch (err) {{}}
                        }}
                    }}

                    // 1. Single delegated click handler on parent document for anchors
                    if (pWin.__sidebarSubnavDelegatedHandler) {{
                        pDoc.removeEventListener('click', pWin.__sidebarSubnavDelegatedHandler, true);
                    }}
                    pWin.__sidebarSubnavDelegatedHandler = function(e) {{
                        const link = e.target.closest('a[data-anchor], .sidebar-subnav-link, .about-subnav-link, .back-to-top-link');
                        if (!link) return;

                        const rawHref = link.getAttribute('href') || '';
                        const hashPart = rawHref.includes('#') ? rawHref.split('#').pop() : '';
                        const anchorId = link.getAttribute('data-anchor') || hashPart;
                        if (!anchorId || !sectionIds.includes(anchorId)) return;

                        const targetEl = pDoc.getElementById(anchorId);
                        if (!targetEl) return;

                        e.preventDefault();
                        e.stopPropagation();

                        lastComputedActive = anchorId;
                        syncSidebarActive(anchorId);

                        if (pWin.location.hash !== '#' + anchorId) {{
                            try {{
                                pWin.history.pushState(null, '', '#' + anchorId);
                            }} catch (err) {{}}
                        }}

                        scrollToSection(anchorId, false);
                    }};
                    pDoc.addEventListener('click', pWin.__sidebarSubnavDelegatedHandler, true);

                    // 1b. Expression 7-class gallery pager (instant client-side toggle, zero rerun)
                    function setExprPage(pageIdx) {{
                        const gallery = pDoc.querySelector('.about-expr-gallery-card');
                        if (!gallery) return;
                        const clamped = pageIdx === 1 ? 1 : 0;
                        gallery.dataset.currentPage = String(clamped);
                        const p0 = gallery.querySelector('.expr-panel-0');
                        const p1 = gallery.querySelector('.expr-panel-1');
                        const d0 = gallery.querySelector('.expr-dot-0');
                        const d1 = gallery.querySelector('.expr-dot-1');
                        const cap = gallery.querySelector('.about-expr-caption');
                        if (p0 && p1) {{
                            p0.classList.toggle('expr-panel-active', clamped === 0);
                            p1.classList.toggle('expr-panel-active', clamped === 1);
                        }}
                        if (d0 && d1) {{
                            d0.classList.toggle('active', clamped === 0);
                            d1.classList.toggle('active', clamped === 1);
                            d0.setAttribute('aria-selected', clamped === 0 ? 'true' : 'false');
                            d1.setAttribute('aria-selected', clamped === 1 ? 'true' : 'false');
                        }}
                        if (cap) {{
                            cap.textContent = clamped === 0 ? 'Classes 1\u20134 of 7' : 'Classes 5\u20137 of 7';
                        }}
                    }}
                    function handleExprInteraction(e) {{
                        const ctrl = e.target.closest('.expr-dot-btn, .expr-arrow-btn');
                        if (!ctrl) return;
                        if (e.type === 'keydown' && e.key !== 'Enter' && e.key !== ' ') return;
                        e.preventDefault();
                        e.stopPropagation();
                        const gallery = pDoc.querySelector('.about-expr-gallery-card');
                        const cur = gallery && gallery.dataset.currentPage === '1' ? 1 : 0;
                        if (ctrl.classList.contains('expr-dot-0')) {{ setExprPage(0); return; }}
                        if (ctrl.classList.contains('expr-dot-1')) {{ setExprPage(1); return; }}
                        if (ctrl.classList.contains('expr-prev')) {{ setExprPage((cur + 1) % 2); return; }}
                        if (ctrl.classList.contains('expr-next')) {{ setExprPage((cur + 1) % 2); return; }}
                    }}
                    if (pWin.__aboutExprClickHandler) pDoc.removeEventListener('click', pWin.__aboutExprClickHandler, true);
                    if (pWin.__aboutExprKeyHandler) pDoc.removeEventListener('keydown', pWin.__aboutExprKeyHandler, true);
                    pWin.__aboutExprClickHandler = handleExprInteraction;
                    pWin.__aboutExprKeyHandler = handleExprInteraction;
                    pDoc.addEventListener('click', pWin.__aboutExprClickHandler, true);
                    pDoc.addEventListener('keydown', pWin.__aboutExprKeyHandler, true);

                    // 2. Deep link support on page load
                    const initialHash = (pWin.location.hash || '').replace('#', '');
                    if (initialHash && sectionIds.includes(initialHash)) {{
                        lastComputedActive = initialHash;
                        syncSidebarActive(initialHash);
                        setTimeout(() => {{
                            syncSidebarActive(initialHash);
                            scrollToSection(initialHash, false);
                        }}, 120);
                    }}

                    // 3. Back / Forward navigation support (do not overwrite global hash handler)
                    if (pWin.__aboutHashHandler) {{
                        pWin.removeEventListener('hashchange', pWin.__aboutHashHandler);
                    }}
                    pWin.__aboutHashHandler = function() {{
                        const h = (pWin.location.hash || '').replace('#', '');
                        if (h && sectionIds.includes(h)) {{
                            lastComputedActive = h;
                            syncSidebarActive(h);
                            scrollToSection(h, false);
                        }}
                    }};
                    pWin.addEventListener('hashchange', pWin.__aboutHashHandler);

                    // 4. Scroll position calculation for active scrollspy
                    function applyActive(activeId) {{
                        if (!activeId || activeId === lastComputedActive) return;
                        lastComputedActive = activeId;
                        syncSidebarActive(activeId);
                    }}

                    function updateActiveSection() {{
                        if (!scrollContainer) return;
                        if (pWin.__ageVisionCurrentPageId !== 'about') return;
                        if (!pDoc.getElementById('about-how-it-works')) return;
                        if (pWin.__aboutScrollLockUntil && Date.now() < pWin.__aboutScrollLockUntil) return;
                        if (scrollContainer.scrollTop <= 30) {{
                            const curH = (pWin.location.hash || '').replace('#', '');
                            applyActive((curH && sectionIds.includes(curH)) ? curH : sectionIds[0]);
                            return;
                        }}
                        const containerRect = scrollContainer.getBoundingClientRect();
                        const hasRealScroll = scrollContainer.scrollHeight > scrollContainer.clientHeight + 80;
                        const isAtBottom = hasRealScroll && scrollContainer.scrollTop > 60 &&
                            (scrollContainer.scrollTop + scrollContainer.clientHeight) >= (scrollContainer.scrollHeight - 5);

                        let activeId = sectionIds[0];
                        if (isAtBottom) {{
                            activeId = sectionIds[sectionIds.length - 1];
                        }} else {{
                            for (const id of sectionIds) {{
                                const el = pDoc.getElementById(id);
                                if (el) {{
                                    const topOffset = el.getBoundingClientRect().top - containerRect.top;
                                    if (topOffset <= 120) {{
                                        activeId = id;
                                    }}
                                }}
                            }}
                        }}
                        applyActive(activeId);
                    }}

                    if (pWin.__aboutScrollObserver) {{
                        try {{ pWin.__aboutScrollObserver.disconnect(); }} catch (e) {{}}
                    }}
                    if (scrollContainer && 'IntersectionObserver' in pWin) {{
                        const aboutObserver = new pWin.IntersectionObserver(() => {{
                            updateActiveSection();
                        }}, {{ root: scrollContainer, threshold: [0.05, 0.25, 0.6] }});
                        sectionIds.forEach(id => {{
                            const el = pDoc.getElementById(id);
                            if (el) aboutObserver.observe(el);
                        }});
                        pWin.__aboutScrollObserver = aboutObserver;
                    }}

                    if (pWin.__aboutScrollHandler && scrollContainer) {{
                        scrollContainer.removeEventListener('scroll', pWin.__aboutScrollHandler);
                    }}

                    let ticking = false;
                    pWin.__aboutScrollHandler = function() {{
                        if (!ticking) {{
                            pWin.requestAnimationFrame(function() {{
                                updateActiveSection();
                                ticking = false;
                            }});
                            ticking = true;
                        }}
                    }};

                    if (scrollContainer) {{
                        scrollContainer.addEventListener('scroll', pWin.__aboutScrollHandler, {{ passive: true }});
                    }}

                    updateActiveSection();
                    setTimeout(updateActiveSection, 270);

                }} catch (e) {{
                    console.warn('Sidebar delegated handler error:', e);
                }}
            }})();
            </script>
            <!-- spy nonce: {_spy_time.time()} -->
            """
            _safe_html_bridge(scroll_spy_js, height=0)

        st.session_state["_committed_route_dom_key"] = _route_dom_key
        st.session_state["_committed_route_css"] = route_css
        st.session_state["_committed_page_slot"] = route_slot_index
        st.session_state["_committed_settings_sub"] = _curr_settings_sub
        _slot_dirty = st.session_state.setdefault("_slot_dirty", {0: False, 1: False})
        _slot_dirty[route_slot_index] = False
        _slot_dirty[1 - route_slot_index] = True
        st.html(f'<span class="av-page-ready" data-route="{_route_dom_key}" data-nav="{_active_nav_id}" hidden></span>')

if dashboard_loading_slot is not None and not st.session_state.get("_dashboard_rendered"):
    dashboard_loading_slot.empty()
if not st.session_state.get("_dashboard_rendered"):
    st.session_state["_dashboard_rendered"] = True
_start_deferred_model_warmup()

# End of application - theme styles are managed by the unified design system.
