"""Presentation helpers, semantic HTML builders, and theme-tokenized CSS for History & Records (#history)."""

from __future__ import annotations

import html
import re
from typing import Iterable

import pandas as pd

from ui.face_select import clean_html_string


# ---------------------------------------------------------------------------
# SVG ICON PRIMITIVES (single consistent stroke style, 0 emojis)
# ---------------------------------------------------------------------------

def _svg(paths: str, size: int = 16, cls: str = "hist-svg", stroke_width: float = 1.9) -> str:
    return (
        f'<svg class="{html.escape(cls, quote=True)}" width="{int(size)}" height="{int(size)}" '
        f'viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        f'stroke-width="{stroke_width}" stroke-linecap="round" stroke-linejoin="round" '
        f'aria-hidden="true">{paths}</svg>'
    )


_ICON_CLOCK_HISTORY_PATHS = (
    '<path d="M3 12a9 9 0 1 0 3-6.7L3 8"/>'
    '<path d="M3 3v5h5"/>'
    '<path d="M12 7v5l3 2"/>'
)
_ICON_CLOCK_PATHS = '<circle cx="12" cy="12" r="9"/><polyline points="12 7 12 12 15 14"/>'
_ICON_SHIELD_CHECK_PATHS = (
    '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>'
    '<path d="m9 12 2 2 4-4"/>'
)
_ICON_DATABASE_PATHS = (
    '<ellipse cx="12" cy="5" rx="8" ry="3"/>'
    '<path d="M4 5v14c0 1.66 3.58 3 8 3s8-1.34 8-3V5"/>'
    '<path d="M4 12c0 1.66 3.58 3 8 3s8-1.34 8-3"/>'
)
_ICON_USER_PATHS = (
    '<path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"/>'
    '<circle cx="12" cy="7" r="4"/>'
)
_ICON_USERS_PATHS = (
    '<path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/>'
    '<circle cx="9" cy="7" r="4"/>'
    '<path d="M22 21v-2a4 4 0 0 0-3-3.87"/>'
    '<path d="M16 3.13a4 4 0 0 1 0 7.75"/>'
)
_ICON_LAYERS_PATHS = (
    '<polygon points="12 2 2 7 12 12 22 7 12 2"/>'
    '<polyline points="2 12 12 17 22 12"/>'
    '<polyline points="2 17 12 22 22 17"/>'
)
_ICON_GENDER_HEADER_PATHS = (
    '<circle cx="10.5" cy="13.5" r="4.5"/>'
    '<path d="M13.8 10.2 19 5"/>'
    '<path d="M15 5h4v4"/>'
    '<path d="M10.5 18v3.5"/>'
    '<path d="M8.5 20h4"/>'
)
_ICON_MALE_PATHS = (
    '<circle cx="10" cy="14" r="5"/>'
    '<path d="M13.6 10.4 19 5"/>'
    '<path d="M14.5 5H19v4.5"/>'
)
_ICON_FEMALE_PATHS = (
    '<circle cx="12" cy="9" r="5"/>'
    '<path d="M12 14v7"/>'
    '<path d="M9 18h6"/>'
)
_ICON_CALENDAR_PATHS = (
    '<rect x="3" y="4" width="18" height="18" rx="2" ry="2"/>'
    '<line x1="16" y1="2" x2="16" y2="6"/>'
    '<line x1="8" y1="2" x2="8" y2="6"/>'
    '<line x1="3" y1="10" x2="21" y2="10"/>'
)
_ICON_SMILE_PATHS = (
    '<circle cx="12" cy="12" r="9"/>'
    '<path d="M8.5 14.5s1.4 2 3.5 2 3.5-2 3.5-2"/>'
    '<line x1="9" y1="9.5" x2="9.01" y2="9.5"/>'
    '<line x1="15" y1="9.5" x2="15.01" y2="9.5"/>'
)
_ICON_CAMERA_PATHS = (
    '<path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"/>'
    '<circle cx="12" cy="13" r="4"/>'
)
_ICON_DOWNLOAD_PATHS = (
    '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>'
    '<polyline points="7 10 12 15 17 10"/>'
    '<line x1="12" y1="15" x2="12" y2="3"/>'
)
_ICON_TRASH_PATHS = (
    '<polyline points="3 6 5 6 21 6"/>'
    '<path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/>'
    '<path d="M10 11v6"/>'
    '<path d="M14 11v6"/>'
    '<path d="M9 6V4a1 1 0 0 1 1-1h4a1 1 0 0 1 1 1v2"/>'
)
_ICON_ALERT_PATHS = (
    '<path d="M10.29 3.86 1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/>'
    '<line x1="12" y1="9" x2="12" y2="13"/>'
    '<line x1="12" y1="17" x2="12.01" y2="17"/>'
)


_HEADER_ICON_MAP = {
    "Time": _ICON_CLOCK_PATHS,
    "Mode": _ICON_LAYERS_PATHS,
    "Analysis Mode": _ICON_LAYERS_PATHS,
    "Face": _ICON_USERS_PATHS,
    "Gender": _ICON_GENDER_HEADER_PATHS,
    "Estimated Age": _ICON_CALENDAR_PATHS,
    "Age Group": _ICON_USERS_PATHS,
    "Emotion": _ICON_SMILE_PATHS,
    "Gender Confidence": _ICON_GENDER_HEADER_PATHS,
    "Age Confidence": _ICON_CALENDAR_PATHS,
    "Model": _ICON_DATABASE_PATHS,
    "Model Version": _ICON_LAYERS_PATHS,
    "Uncertain": _ICON_ALERT_PATHS,
}


# ---------------------------------------------------------------------------
# PURE DATA / FORMATTING HELPERS
# ---------------------------------------------------------------------------

def compute_history_stats(df: pd.DataFrame | None) -> tuple[int, int, int]:
    """Return (total_records, single_person_count, group_analysis_count) for the displayed frame."""
    if df is None or df.empty:
        return 0, 0, 0
    total = int(len(df))
    if "Mode" not in df.columns:
        return total, 0, 0
    modes = df["Mode"].astype(str)
    single_count = int((modes == "Single Person").sum())
    group_count = int((modes == "Group Analysis").sum())
    return total, single_count, group_count


def format_age_group_en_dash(value: object) -> str:
    """Format an age bracket such as '20-29' with an en dash ('20–29')."""
    raw = "—" if value is None or pd.isna(value) else str(value).strip()
    if not raw or raw == "—":
        return "—"
    return re.sub(r"(\d)\s*[-–—]\s*(\d)", "\\1\u2013\\2", raw)


def _format_cell_text(val: object) -> str:
    if val is None or pd.isna(val):
        return "—"
    s = str(val).strip()
    return s if s else "—"


def _mode_cell_html(mode_val: object) -> str:
    label = _format_cell_text(mode_val)
    if label == "Single Person":
        icon = _svg(_ICON_USER_PATHS, size=14, cls="hist-pill-svg")
    elif label == "Group Analysis":
        icon = _svg(_ICON_USERS_PATHS, size=14, cls="hist-pill-svg")
    else:
        icon = _svg(_ICON_CAMERA_PATHS, size=14, cls="hist-pill-svg")
    return f'<span class="hist-pill hist-pill-violet">{icon}<span>{html.escape(label, quote=True)}</span></span>'


def _gender_cell_html(gender_val: object) -> str:
    label = _format_cell_text(gender_val)
    low = label.lower()
    if low == "male":
        icon = _svg(_ICON_MALE_PATHS, size=15, cls="hist-gender-svg is-male", stroke_width=2.1)
    elif low == "female":
        icon = _svg(_ICON_FEMALE_PATHS, size=15, cls="hist-gender-svg is-female", stroke_width=2.1)
    else:
        icon = _svg(_ICON_GENDER_HEADER_PATHS, size=15, cls="hist-gender-svg")
    return f'<span class="hist-gender-cell">{icon}<span>{html.escape(label, quote=True)}</span></span>'


def _age_group_cell_html(age_group_val: object) -> str:
    formatted = format_age_group_en_dash(age_group_val)
    return f'<span class="hist-pill hist-pill-violet hist-pill-compact">{html.escape(formatted, quote=True)}</span>'


def _emotion_cell_html(emotion_val: object) -> str:
    label = _format_cell_text(emotion_val)
    icon = _svg(_ICON_SMILE_PATHS, size=14, cls="hist-pill-svg")
    if label.lower() == "not analyzed" or label == "—":
        return f'<span class="hist-pill hist-pill-muted">{icon}<span>{html.escape(label, quote=True)}</span></span>'
    return f'<span class="hist-pill hist-pill-violet">{icon}<span>{html.escape(label, quote=True)}</span></span>'


# ---------------------------------------------------------------------------
# SECTION HTML BUILDERS
# ---------------------------------------------------------------------------

def render_history_header_html() -> str:
    """Render Section 1: left clock icon centered against title+subtitle; right Privacy Protected pill."""
    clock_icon = _svg(_ICON_CLOCK_HISTORY_PATHS, size=36, cls="hist-header-svg", stroke_width=2.1)
    shield_icon = _svg(_ICON_SHIELD_CHECK_PATHS, size=16, cls="hist-privacy-svg", stroke_width=2.0)
    return clean_html_string(f"""
    <div class="hist-page-header">
        <div class="hist-header-left">
            <div class="hist-header-icon-wrap">{clock_icon}</div>
            <div class="hist-header-titles">
                <h1 class="hist-page-title">History &amp; Records</h1>
                <p class="hist-page-subtitle">Review your previous age, gender and emotion analysis results.</p>
            </div>
        </div>
        <div class="hist-privacy-pill" role="note" aria-label="Privacy Protected: Frames stay in memory and are never saved.">
            <span class="hist-privacy-badge">{shield_icon}<strong>Privacy Protected</strong></span>
            <span class="hist-privacy-sep" aria-hidden="true"></span>
            <span class="hist-privacy-desc">Frames stay in memory and are never saved.</span>
        </div>
    </div>
    """)


def render_history_stat_cards_html(total_count: int, single_count: int, group_count: int) -> str:
    """Render Section 2: 3 equal stat cards computed from the currently filtered records."""
    cards = [
        ("Total Records", int(total_count), _svg(_ICON_DATABASE_PATHS, size=22, cls="hist-stat-svg")),
        ("Single-Person Analyses", int(single_count), _svg(_ICON_USER_PATHS, size=22, cls="hist-stat-svg")),
        ("Group Analyses", int(group_count), _svg(_ICON_USERS_PATHS, size=22, cls="hist-stat-svg")),
    ]
    cards_html = []
    for label, value, icon_svg in cards:
        cards_html.append(
            '<div class="hist-stat-card">'
            f'<div class="hist-stat-badge">{icon_svg}</div>'
            '<div class="hist-stat-meta">'
            f'<div class="hist-stat-label">{html.escape(label, quote=True)}</div>'
            f'<div class="hist-stat-value">{value:,}</div>'
            '</div>'
            '</div>'
        )
    return clean_html_string(f'<div class="hist-stats-grid">{"".join(cards_html)}</div>')


def render_history_date_label_html() -> str:
    """Render calendar icon + 'Date Range' label for the Filter Toolbar."""
    cal_svg = _svg(_ICON_CALENDAR_PATHS, size=18, cls="hist-date-svg", stroke_width=2.0)
    return clean_html_string(
        f'<div class="hist-toolbar-date-label">{cal_svg}<span>Date Range</span></div>'
    )


def render_history_page_label_html(current_page: int, page_count: int) -> str:
    """Render 'Page X of Y' status text inside the toolbar pagination group."""
    return clean_html_string(
        f'<div class="hist-toolbar-page-text">Page {int(current_page)} of {int(page_count)}</div>'
    )


def render_history_records_table_html(
    frame: pd.DataFrame | None,
    *,
    columns: Iterable[str] | None = None,
    table_label: str = "Prediction history records",
    mode: str = "records",
) -> str:
    """Render Section 4 / 5 semantic HTML table with column icons, pills, and horizontal mobile scroll."""
    if frame is None or frame.empty:
        return ""
    cols = [c for c in (columns or frame.columns) if c in frame.columns]
    if not cols:
        return ""

    display_titles = {"Mode": "Analysis Mode"} if mode == "records" else {}
    center_cols = {"Face", "Estimated Age", "Analysis Mode", "Mode", "Age Group", "Emotion"}

    th_cells = []
    for col in cols:
        header_label = display_titles.get(col, col)
        icon_paths = _HEADER_ICON_MAP.get(header_label, _HEADER_ICON_MAP.get(col, _ICON_LAYERS_PATHS))
        icon_svg = _svg(icon_paths, size=15, cls="hist-th-svg", stroke_width=2.0)
        th_cls = "is-center" if col in center_cols or header_label in center_cols else "is-left"
        th_cells.append(
            f'<th scope="col" class="{th_cls}">'
            f'<span class="hist-th-inner">{icon_svg}<span>{html.escape(header_label, quote=True)}</span></span>'
            '</th>'
        )

    body_rows = []
    for _, row in frame.iterrows():
        tds = []
        for col in cols:
            raw_val = row[col]
            if col == "Mode":
                tds.append(f'<td class="is-center">{_mode_cell_html(raw_val)}</td>')
            elif col == "Gender":
                tds.append(f'<td class="is-left">{_gender_cell_html(raw_val)}</td>')
            elif col == "Age Group":
                tds.append(f'<td class="is-center">{_age_group_cell_html(raw_val)}</td>')
            elif col == "Emotion":
                tds.append(f'<td class="is-center">{_emotion_cell_html(raw_val)}</td>')
            elif col in ("Face", "Estimated Age"):
                tds.append(f'<td class="is-center hist-num-cell">{html.escape(_format_cell_text(raw_val), quote=True)}</td>')
            else:
                tds.append(f'<td class="is-left">{html.escape(_format_cell_text(raw_val), quote=True)}</td>')
        body_rows.append(f'<tr>{"".join(tds)}</tr>')

    safe_label = html.escape(table_label, quote=True)
    return clean_html_string(f"""
    <div class="hist-table-card">
        <div class="hist-table-scroll" tabindex="0" role="region" aria-label="{safe_label}">
            <table class="hist-table">
                <thead><tr>{"".join(th_cells)}</tr></thead>
                <tbody>{"".join(body_rows)}</tbody>
            </table>
        </div>
    </div>
    """)


def _folder_clock_illustration_svg() -> str:
    """Render CSS-variable-driven inline SVG folder-with-clock illustration (adapts to light & dark)."""
    return (
        '<svg class="hist-empty-illus" width="108" height="88" viewBox="0 0 120 98" fill="none" aria-hidden="true">'
        '<defs>'
        '<linearGradient id="histEmptyFolderGrad" x1="22" y1="36" x2="88" y2="86" gradientUnits="userSpaceOnUse">'
        '<stop offset="0%" stop-color="var(--av-illus-front-top)"/>'
        '<stop offset="100%" stop-color="var(--av-illus-front-bottom)"/>'
        '</linearGradient>'
        '</defs>'
        '<g transform="rotate(-7 54 54)">'
        '<path d="M18 30C18 26.69 20.69 24 24 24H41.5C43.7 24 45.7 25.1 46.8 27L49.2 31H84C87.31 31 90 33.69 90 37V75C90 78.31 87.31 81 84 81H24C20.69 81 18 78.31 18 75V30Z" '
        'fill="var(--av-illus-back)" stroke="var(--av-illus-stroke)" stroke-width="1.6"/>'
        '<rect x="27" y="18" width="52" height="32" rx="4" transform="rotate(-3 53 34)" '
        'fill="var(--av-illus-paper-2)" stroke="var(--av-illus-paper-border)" stroke-width="1.2"/>'
        '<rect x="31" y="15" width="53" height="34" rx="4" transform="rotate(4 57 32)" '
        'fill="var(--av-illus-paper-1)" stroke="var(--av-illus-paper-border)" stroke-width="1.2"/>'
        '<line x1="40" y1="22" x2="71" y2="24" stroke="var(--av-illus-paper-line)" stroke-width="2.2" stroke-linecap="round"/>'
        '<line x1="39" y1="28" x2="64" y2="29.5" stroke="var(--av-illus-paper-line)" stroke-width="2.2" stroke-linecap="round"/>'
        '<path d="M16 40C16 36.69 18.69 34 22 34H86C89.31 34 92 36.69 92 40L90 77C89.8 80.3 87.1 82.8 83.8 82.8H24.2C20.9 82.8 18.2 80.3 18 77L16 40Z" '
        'fill="url(#histEmptyFolderGrad)" stroke="var(--av-illus-stroke)" stroke-width="1.6"/>'
        '</g>'
        '<circle cx="58" cy="59" r="15.5" fill="var(--av-illus-clock-bg)" stroke="var(--av-illus-clock-stroke)" stroke-width="2.6"/>'
        '<polyline points="58 50.5 58 59.5 64 63" stroke="var(--av-illus-clock-stroke)" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>'
        '<line x1="94" y1="20" x2="98" y2="10" stroke="var(--av-illus-sparkle)" stroke-width="2.4" stroke-linecap="round"/>'
        '<line x1="99" y1="23" x2="108" y2="17" stroke="var(--av-illus-sparkle)" stroke-width="2.4" stroke-linecap="round"/>'
        '<line x1="101" y1="28" x2="109" y2="27" stroke="var(--av-illus-sparkle)" stroke-width="2.4" stroke-linecap="round"/>'
        '</svg>'
    )


def render_history_empty_card_html(
    title: str = "No history yet",
    hint: str = "Run Single Person, Group Analysis, or Live Camera Snapshot to see results here.",
) -> str:
    """Render Section 4 empty-state card with folder-with-clock inline SVG illustration."""
    illus_svg = _folder_clock_illustration_svg()
    return clean_html_string(f"""
    <div class="hist-empty-card" role="status">
        <div class="hist-empty-illus-wrap">{illus_svg}</div>
        <div class="hist-empty-title">{html.escape(title, quote=True)}</div>
        <div class="hist-empty-desc">{html.escape(hint, quote=True)}</div>
    </div>
    """)


def render_history_card_heading_html(title: str, subtitle: str, icon_kind: str) -> str:
    """Render heading + subtitle for bottom Export History or Manage History cards."""
    paths = _ICON_DOWNLOAD_PATHS if icon_kind == "download" else _ICON_TRASH_PATHS
    icon_svg = _svg(paths, size=20, cls="hist-bottom-svg", stroke_width=2.0)
    return clean_html_string(f"""
    <div class="hist-bottom-card-head">
        <div class="hist-bottom-title-row">{icon_svg}<h3 class="hist-bottom-title">{html.escape(title, quote=True)}</h3></div>
        <p class="hist-bottom-desc">{html.escape(subtitle, quote=True)}</p>
    </div>
    """)


def render_history_loading_skeleton_html() -> str:
    """Render skeleton placeholders matching 3 stat cards, toolbar, and table layout."""
    stat_skels = "".join(
        '<div class="hist-stat-card">'
        '<div class="av-skel hist-skel-circle"></div>'
        '<div class="hist-stat-meta" style="flex:1">'
        '<div class="av-skel hist-skel-line-sm"></div>'
        '<div class="av-skel hist-skel-num"></div>'
        '</div></div>'
        for _ in range(3)
    )
    row_skels = "".join(
        '<div class="hist-skel-row">'
        '<div class="av-skel hist-skel-cell-wide"></div>'
        '<div class="av-skel hist-skel-cell-pill"></div>'
        '<div class="av-skel hist-skel-cell-sm"></div>'
        '<div class="av-skel hist-skel-cell-md"></div>'
        '<div class="av-skel hist-skel-cell-sm"></div>'
        '<div class="av-skel hist-skel-cell-pill"></div>'
        '<div class="av-skel hist-skel-cell-pill"></div>'
        '</div>'
        for _ in range(3)
    )
    return clean_html_string(f"""
    <div class="hist-skel-wrap" aria-busy="true" aria-label="Loading history records">
        <div class="hist-stats-grid">{stat_skels}</div>
        <div class="hist-skel-toolbar"><div class="av-skel hist-skel-bar"></div></div>
        <div class="hist-table-card hist-skel-table-card">
            <div class="hist-skel-thead"><div class="av-skel hist-skel-bar"></div></div>
            <div class="hist-skel-tbody">{row_skels}</div>
        </div>
    </div>
    """)


def render_history_error_card_html(
    title: str = "History temporarily unavailable",
    message: str = "Your saved prediction history could not be loaded right now. Please try again shortly.",
) -> str:
    """Render friendly styled error card without stack traces."""
    alert_svg = _svg(_ICON_ALERT_PATHS, size=24, cls="hist-error-svg", stroke_width=2.0)
    return clean_html_string(f"""
    <div class="hist-error-card" role="alert">
        <div class="hist-error-badge">{alert_svg}</div>
        <div class="hist-error-body">
            <div class="hist-error-title">{html.escape(title, quote=True)}</div>
            <div class="hist-error-desc">{html.escape(message, quote=True)}</div>
        </div>
    </div>
    """)


# ---------------------------------------------------------------------------
# INLINE SVG MASK URIS FOR STREAMLIT NATIVE CONTROLS & EXPANDERS
# ---------------------------------------------------------------------------

_MASK_FILTER = "url(\"data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2.1' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpolygon points='22 3 2 3 10 12.46 10 19 14 21 14 12.46 22 3'/%3E%3C/svg%3E\")"
_MASK_RESET = "url(\"data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2.1' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpolyline points='1 4 1 10 7 10'/%3E%3Cpath d='M3.51 15a9 9 0 1 0 2.13-9.36L1 10'/%3E%3C/svg%3E\")"
_MASK_DOWNLOAD = "url(\"data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2.1' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4'/%3E%3Cpolyline points='7 10 12 15 17 10'/%3E%3Cline x1='12' y1='15' x2='12' y2='3'/%3E%3C/svg%3E\")"
_MASK_TRASH = "url(\"data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2.1' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpolyline points='3 6 5 6 21 6'/%3E%3Cpath d='M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6'/%3E%3Cpath d='M10 11v6'/%3E%3Cpath d='M14 11v6'/%3E%3Cpath d='M9 6V4a1 1 0 0 1 1-1h4a1 1 0 0 1 1 1v2'/%3E%3C/svg%3E\")"
_MASK_SLIDERS = "url(\"data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2.1' stroke-linecap='round' stroke-linejoin='round'%3E%3Cline x1='4' y1='21' x2='4' y2='14'/%3E%3Cline x1='4' y1='10' x2='4' y2='3'/%3E%3Cline x1='12' y1='21' x2='12' y2='12'/%3E%3Cline x1='12' y1='8' x2='12' y2='3'/%3E%3Cline x1='20' y1='21' x2='20' y2='16'/%3E%3Cline x1='20' y1='12' x2='20' y2='3'/%3E%3Cline x1='1' y1='14' x2='7' y2='14'/%3E%3Cline x1='9' y1='8' x2='15' y2='8'/%3E%3Cline x1='17' y1='16' x2='23' y2='16'/%3E%3C/svg%3E\")"
_MASK_ALERT = "url(\"data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2.1' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M10.29 3.86 1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z'/%3E%3Cline x1='12' y1='9' x2='12' y2='13'/%3E%3Cline x1='12' y1='17' x2='12.01' y2='17'/%3E%3C/svg%3E\")"
_MASK_CHEVRON_DOWN = "url(\"data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2.3' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpolyline points='6 9 12 15 18 9'/%3E%3C/svg%3E\")"


HISTORY_CSS = f"""
<style>
/* ==========================================================================
   AGEVISION HISTORY & RECORDS PAGE (#history)
   All History component colors live exclusively inside theme token blocks
   (--av-*); no raw hex values appear inside component rules.
   Scoped strictly to .st-key-history_page_root (and active app shell when on History).
   ========================================================================== */

/* --------------------------------------------------------------------------
   THEME COLOR TOKENS: DARK MODE DEFAULT
   -------------------------------------------------------------------------- */
.stApp:not([data-theme="light"]):has([class*="st-key-page_root_history"] .av-page-ready[data-nav="history"]),
.stApp:not([data-theme="light"]):has(.av-route-intent[data-target-nav="history"]):has([class*="st-key-page_root_history"] .av-page-ready[data-nav="history"]),
.stApp:not([data-theme="light"]) [data-testid="stAppViewContainer"]:has([class*="st-key-page_root_history"] .av-page-ready[data-nav="history"]),
.stApp:not([data-theme="light"]) .st-key-history_page_root {{
    --av-bg: #181425;
    --av-card-bg: #1B1628;
    --av-card-border: #443258;
    --av-shadow: 0 4px 14px rgba(0, 0, 0, 0.24);
    --av-text: #F5F0FF;
    --av-text-muted: #A99DBD;
    --av-primary: #B18AF4;
    --av-primary-accent: #783BE5;
    --av-primary-border: #9560E8;
    --av-primary-gradient: linear-gradient(135deg, #8754E5 0%, #7137C7 100%);
    --av-primary-gradient-hover: linear-gradient(135deg, #9560E8 0%, #7C44D4 100%);
    --av-primary-shadow: 0 4px 12px rgba(119, 53, 232, 0.28);
    --av-on-primary: #FFFFFF;
    --av-export-disabled-bg: #493367;
    --av-export-disabled-border: #5E4287;
    --av-export-disabled-text: #E9DDFB;
    --av-privacy-pill-bg: #211B30;
    --av-privacy-pill-border: #443258;
    --av-privacy-pill-shadow: 0 2px 10px rgba(0, 0, 0, 0.22);
    --av-accent-soft: #271E3E;
    --av-accent-border: #4A3866;
    --av-divider: #352A46;
    --av-input-bg: #211B30;
    --av-input-border: #443258;
    --av-btn-bg: #211B30;
    --av-btn-border: #443258;
    --av-btn-hover-bg: #2C2342;
    --av-btn-disabled-bg: #1B1628;
    --av-btn-disabled-border: #352A46;
    --av-btn-disabled-text: #9486AD;
    --av-chip-bg: #2B2046;
    --av-chip-border: #9560E8;
    --av-chip-text: #F5F0FF;
    --av-thead-bg: #241D38;
    --av-thead-text: #F5F0FF;
    --av-row-divider: #352A46;
    --av-row-hover: rgba(149, 96, 232, 0.09);
    --av-pill-bg: #2C2146;
    --av-pill-border: #4E3975;
    --av-pill-text: #E9DDFB;
    --av-muted-pill-bg: rgba(169, 157, 189, 0.14);
    --av-muted-pill-border: rgba(169, 157, 189, 0.28);
    --av-muted-pill-text: #CDC2DF;
    --av-male-color: #60A5FA;
    --av-female-color: #F472B6;
    --av-danger-bg: rgba(239, 68, 68, 0.12);
    --av-danger-border: rgba(248, 113, 113, 0.48);
    --av-danger-text: #FCA5A5;
    --av-danger-hover-bg: rgba(239, 68, 68, 0.22);
    --av-danger-disabled-bg: rgba(239, 68, 68, 0.10);
    --av-danger-disabled-border: rgba(248, 113, 113, 0.40);
    --av-danger-disabled-text: #FCA5A5;
    --av-danger-solid: #DC2626;
    --av-error-bg: rgba(239, 68, 68, 0.12);
    --av-error-border: rgba(248, 113, 113, 0.42);
    --av-focus-ring: rgba(149, 96, 232, 0.32);
    --av-illus-back: #2B2246;
    --av-illus-paper-1: #211B30;
    --av-illus-paper-2: #282040;
    --av-illus-paper-border: #56417A;
    --av-illus-paper-line: #483668;
    --av-illus-front-top: #382B59;
    --av-illus-front-bottom: #271E40;
    --av-illus-stroke: #B18AF4;
    --av-illus-clock-bg: #1B1628;
    --av-illus-clock-stroke: #E9DDFB;
    --av-illus-sparkle: #D8C6F2;
}}

/* --------------------------------------------------------------------------
   THEME COLOR TOKENS: LIGHT MODE (TARGET IMAGE PALETTE)
   -------------------------------------------------------------------------- */
.stApp[data-theme="light"]:has([class*="st-key-page_root_history"] .av-page-ready[data-nav="history"]),
.stApp[data-theme="light"]:has(.av-route-intent[data-target-nav="history"]):has([class*="st-key-page_root_history"] .av-page-ready[data-nav="history"]),
.stApp[data-theme="light"] [data-testid="stAppViewContainer"]:has([class*="st-key-page_root_history"] .av-page-ready[data-nav="history"]),
.stApp[data-theme="light"] .st-key-history_page_root {{
    --av-bg: #F7F4FD;
    --av-card-bg: #FFFFFF;
    --av-card-border: #DFD2F7;
    --av-shadow: 0 4px 12px rgba(83, 42, 145, 0.08);
    --av-text: #191331;
    --av-text-muted: #51476B;
    --av-primary: #7735E8;
    --av-primary-accent: #783BE5;
    --av-primary-border: #6E33DB;
    --av-primary-gradient: linear-gradient(135deg, #8754E5 0%, #7137C7 100%);
    --av-primary-gradient-hover: linear-gradient(135deg, #7735E8 0%, #5F28BE 100%);
    --av-primary-shadow: 0 4px 12px rgba(119, 53, 232, 0.24);
    --av-on-primary: #FFFFFF;
    --av-export-disabled-bg: linear-gradient(135deg, #9868E8 0%, #8450D6 100%);
    --av-export-disabled-border: #A882EA;
    --av-export-disabled-text: #FFFFFF;
    --av-privacy-pill-bg: #FFFFFF;
    --av-privacy-pill-border: #DFD2F7;
    --av-privacy-pill-shadow: 0 2px 10px rgba(83, 42, 145, 0.06);
    --av-accent-soft: #EDE3FC;
    --av-accent-border: #DFD2F7;
    --av-divider: #E8DFF5;
    --av-input-bg: #F5F0FC;
    --av-input-border: #DFD2F7;
    --av-btn-bg: #F5F0FC;
    --av-btn-border: #DFD2F7;
    --av-btn-hover-bg: #EDE3FC;
    --av-btn-disabled-bg: #F8F4FD;
    --av-btn-disabled-border: #E8DFF5;
    --av-btn-disabled-text: #746B88;
    --av-chip-bg: #FFFFFF;
    --av-chip-border: #8B5CF6;
    --av-chip-text: #4C1D95;
    --av-thead-bg: #F3ECFE;
    --av-thead-text: #191331;
    --av-row-divider: #E8DFF5;
    --av-row-hover: #FAF7FF;
    --av-pill-bg: #EEE5FC;
    --av-pill-border: #DFD2F7;
    --av-pill-text: #5B21B6;
    --av-muted-pill-bg: #F3F0FA;
    --av-muted-pill-border: #DFD2F7;
    --av-muted-pill-text: #51476B;
    --av-male-color: #2563EB;
    --av-female-color: #DB2777;
    --av-danger-bg: #FEF2F2;
    --av-danger-border: #FCA5A5;
    --av-danger-text: #B91C1C;
    --av-danger-hover-bg: #FEE2E2;
    --av-danger-disabled-bg: #FEF2F2;
    --av-danger-disabled-border: #FECACA;
    --av-danger-disabled-text: #B91C1C;
    --av-danger-solid: #DC2626;
    --av-error-bg: #FEF2F2;
    --av-error-border: #FCA5A5;
    --av-focus-ring: rgba(119, 53, 232, 0.20);
    --av-illus-back: #D8CDF9;
    --av-illus-paper-1: #FFFFFF;
    --av-illus-paper-2: #F5F2FF;
    --av-illus-paper-border: #C4B5FD;
    --av-illus-paper-line: #DDD6FE;
    --av-illus-front-top: #F2EEFF;
    --av-illus-front-bottom: #D7C9FB;
    --av-illus-stroke: #8B5CF6;
    --av-illus-clock-bg: #FFFFFF;
    --av-illus-clock-stroke: #5B21B6;
    --av-illus-sparkle: #1E1B4B;
}}

/* History Page Base Surface (leaves [data-testid="stMain"] decorative waves visible) */
.stApp:has([class*="st-key-page_root_history"] .av-page-ready[data-nav="history"]),
.stApp:has(.av-route-intent[data-target-nav="history"]):has([class*="st-key-page_root_history"] .av-page-ready[data-nav="history"]) {{
    background: var(--av-bg) !important;
    background-color: var(--av-bg) !important;
}}
[data-testid="stAppViewContainer"]:has([class*="st-key-page_root_history"] .av-page-ready[data-nav="history"]) {{
    background: transparent !important;
    background-image: none !important;
}}

/* Consistent Vertical Rhythm Across All Stacked Blocks (stVerticalBlock IS history_page_root in Streamlit 1.64) */
.stApp .st-key-history_page_root {{
    display: flex !important;
    flex-direction: column !important;
    gap: 16px !important;
    width: 100% !important;
    box-sizing: border-box !important;
}}

/* Neutralize Streamlit negative markdown margin that collapses adjacent card spacing */
.stApp .st-key-history_page_root [data-testid="stMarkdownContainer"],
.stApp .st-key-history_page_root [data-testid="stMarkdownContainer"] > div {{
    margin-bottom: 0 !important;
}}
.stApp .st-key-history_page_root [data-testid="stLayoutWrapper"],
.stApp .st-key-history_page_root [data-testid="stElementContainer"] {{
    margin-top: 0 !important;
    margin-bottom: 0 !important;
}}

.stApp .st-key-history_page_root [data-testid="stElementContainer"]:has(> .stMarkdown style:only-child),
.stApp .st-key-history_page_root div:has(> .stMarkdown > div > style:only-child) {{
    display: none !important;
    height: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
}}

/* --------------------------------------------------------------------------
   1. PAGE HEADER + PRIVACY PILL
   -------------------------------------------------------------------------- */
.hist-page-header {{
    display: flex !important;
    align-items: center !important;
    justify-content: space-between !important;
    gap: 20px !important;
    flex-wrap: wrap !important;
    margin: 0 !important;
}}
.hist-header-left {{
    display: flex !important;
    align-items: center !important;
    gap: 14px !important;
    min-width: 0 !important;
}}
.hist-header-icon-wrap {{
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    flex-shrink: 0 !important;
    width: 42px !important;
    height: 42px !important;
    color: var(--av-primary) !important;
}}
.hist-header-svg {{
    width: 36px !important;
    height: 36px !important;
    display: block !important;
}}
.hist-header-titles {{
    display: flex !important;
    flex-direction: column !important;
    justify-content: center !important;
    gap: 3px !important;
    min-width: 0 !important;
}}
.stApp .st-key-history_page_root h1.hist-page-title,
.hist-page-title {{
    font-family: var(--font-heading) !important;
    font-size: clamp(1.9rem, 2.1vw, 2.25rem) !important;
    font-weight: 700 !important;
    line-height: 1.15 !important;
    letter-spacing: -0.025em !important;
    color: var(--av-text) !important;
    margin: 0 !important;
    padding: 0 !important;
}}
.hist-page-subtitle {{
    font-family: var(--font-family) !important;
    font-size: clamp(0.92rem, 0.98vw, 1rem) !important;
    font-weight: 400 !important;
    line-height: 1.4 !important;
    color: var(--av-text-muted) !important;
    margin: 0 !important;
}}
.hist-privacy-pill {{
    display: inline-flex !important;
    align-items: center !important;
    gap: 12px !important;
    padding: 10px 18px !important;
    border-radius: 999px !important;
    background: var(--av-privacy-pill-bg) !important;
    border: 1px solid var(--av-privacy-pill-border) !important;
    box-shadow: var(--av-privacy-pill-shadow) !important;
    font-size: 13.5px !important;
    line-height: 1.3 !important;
    flex-wrap: wrap !important;
    box-sizing: border-box !important;
    margin-inline-start: auto !important;
}}
.hist-privacy-badge {{
    display: inline-flex !important;
    align-items: center !important;
    gap: 7px !important;
    color: var(--av-primary) !important;
    font-weight: 700 !important;
    white-space: nowrap !important;
}}
.hist-privacy-svg {{
    width: 16px !important;
    height: 16px !important;
    flex-shrink: 0 !important;
}}
.hist-privacy-sep {{
    width: 1px !important;
    height: 15px !important;
    background: var(--av-divider) !important;
    display: inline-block !important;
    flex-shrink: 0 !important;
}}
.hist-privacy-desc {{
    color: var(--av-text-muted) !important;
    font-weight: 400 !important;
}}

/* --------------------------------------------------------------------------
   2. STAT CARDS ROW (3 equal cards, 16px-20px gap)
   -------------------------------------------------------------------------- */
.hist-stats-grid {{
    display: grid !important;
    grid-template-columns: repeat(3, minmax(0, 1fr)) !important;
    gap: 18px !important;
    width: 100% !important;
}}
.hist-stat-card {{
    display: flex !important;
    align-items: center !important;
    gap: 16px !important;
    background: var(--av-card-bg) !important;
    border: 1px solid var(--av-card-border) !important;
    border-radius: 16px !important;
    padding: 20px 22px !important;
    box-shadow: var(--av-shadow) !important;
    box-sizing: border-box !important;
    min-width: 0 !important;
}}
.hist-stat-badge {{
    width: 48px !important;
    height: 48px !important;
    min-width: 48px !important;
    min-height: 48px !important;
    border-radius: 50% !important;
    background: var(--av-accent-soft) !important;
    color: var(--av-primary) !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    flex-shrink: 0 !important;
}}
.hist-stat-svg {{
    width: 22px !important;
    height: 22px !important;
}}
.hist-stat-meta {{
    display: flex !important;
    flex-direction: column !important;
    gap: 3px !important;
    min-width: 0 !important;
}}
.hist-stat-label {{
    font-size: 13.5px !important;
    font-weight: 600 !important;
    color: var(--av-text) !important;
    line-height: 1.3 !important;
    white-space: nowrap !important;
    overflow: hidden !important;
    text-overflow: ellipsis !important;
}}
.hist-stat-value {{
    font-family: var(--font-heading) !important;
    font-size: 28px !important;
    font-weight: 700 !important;
    line-height: 1.05 !important;
    letter-spacing: -0.02em !important;
    color: var(--av-primary) !important;
    font-variant-numeric: tabular-nums !important;
}}

/* --------------------------------------------------------------------------
   3. FILTER & PAGINATION TOOLBAR CARD
   -------------------------------------------------------------------------- */
.stApp .st-key-history_toolbar_card {{
    background: var(--av-card-bg) !important;
    border: 1px solid var(--av-card-border) !important;
    border-radius: 16px !important;
    padding: 14px 20px !important;
    box-shadow: var(--av-shadow) !important;
    box-sizing: border-box !important;
    width: 100% !important;
}}
.stApp .st-key-history_toolbar_card [data-testid="stHorizontalBlock"] {{
    display: flex !important;
    align-items: center !important;
    gap: 10px !important;
    margin: 0 !important;
}}
.stApp .st-key-history_toolbar_card [data-testid="stHorizontalBlock"]:has(.st-key-history_toolbar_right) {{
    flex-wrap: wrap !important;
    justify-content: space-between !important;
    gap: 12px !important;
}}
.stApp .st-key-history_toolbar_card [data-testid="stColumn"]:has(.st-key-history_toolbar_left) {{
    flex: 1 1 auto !important;
    width: auto !important;
    min-width: 0 !important;
}}
.stApp .st-key-history_toolbar_card [data-testid="stColumn"]:has(.st-key-history_toolbar_right) {{
    flex: 0 0 auto !important;
    width: auto !important;
    min-width: 0 !important;
    margin-left: auto !important;
}}
.stApp .st-key-history_page_root .st-key-history_toolbar_right {{
    padding-left: 20px !important;
    position: relative !important;
}}
.stApp .st-key-history_page_root .st-key-history_toolbar_right::before {{
    content: "" !important;
    position: absolute !important;
    left: 0 !important;
    top: 50% !important;
    transform: translateY(-50%) !important;
    width: 1px !important;
    height: 26px !important;
    background: var(--av-divider) !important;
}}
.stApp .st-key-history_toolbar_left [data-testid="stHorizontalBlock"] {{
    flex-wrap: wrap !important;
    align-items: center !important;
    gap: 10px !important;
}}
.stApp .st-key-history_toolbar_left [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {{
    flex: 0 0 auto !important;
    width: auto !important;
    min-width: 0 !important;
}}
.stApp .st-key-history_toolbar_left [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(2) {{
    flex: 0 1 245px !important;
    min-width: 215px !important;
}}
.stApp .st-key-history_toolbar_right [data-testid="stHorizontalBlock"] {{
    flex-wrap: nowrap !important;
    align-items: center !important;
    gap: 8px !important;
}}
.stApp .st-key-history_toolbar_right [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {{
    flex: 0 0 auto !important;
    width: auto !important;
    min-width: 0 !important;
}}
.hist-toolbar-date-label {{
    display: inline-flex !important;
    align-items: center !important;
    gap: 8px !important;
    height: 44px !important;
    font-size: 13.5px !important;
    font-weight: 700 !important;
    color: var(--av-text) !important;
    white-space: nowrap !important;
}}
.hist-date-svg {{
    color: var(--av-primary) !important;
    flex-shrink: 0 !important;
}}
.hist-toolbar-page-text {{
    font-size: 13.5px !important;
    font-weight: 700 !important;
    color: var(--av-text) !important;
    white-space: nowrap !important;
    margin-right: 4px !important;
    height: 40px !important;
    display: inline-flex !important;
    align-items: center !important;
}}

/* Date Input styled as 44px dropdown with trailing chevron */
.stApp .st-key-history_page_root [data-testid="stDateInput"] > div,
.stApp .st-key-history_page_root [data-testid="stDateInput"] > div > div,
.stApp .st-key-history_page_root [data-testid="stDateInput"] [data-testid="stDateInputField"] {{
    min-height: 44px !important;
    height: 44px !important;
    border-radius: 12px !important;
    border-color: var(--av-input-border) !important;
    background: var(--av-input-bg) !important;
    color: var(--av-text) !important;
}}
.stApp .st-key-history_page_root [data-testid="stDateInput"] [data-testid="stDateInputField"] {{
    position: relative !important;
    padding-right: 34px !important;
    display: flex !important;
    align-items: center !important;
}}
.stApp .st-key-history_page_root [data-testid="stDateInput"] [data-testid="stDateInputField"]::after {{
    content: "" !important;
    position: absolute !important;
    right: 12px !important;
    top: 50% !important;
    transform: translateY(-50%) !important;
    width: 14px !important;
    height: 14px !important;
    background-color: var(--av-text) !important;
    -webkit-mask-image: {_MASK_CHEVRON_DOWN} !important;
    mask-image: {_MASK_CHEVRON_DOWN} !important;
    -webkit-mask-size: contain !important;
    mask-size: contain !important;
    -webkit-mask-repeat: no-repeat !important;
    mask-repeat: no-repeat !important;
    pointer-events: none !important;
}}
.stApp .st-key-history_page_root [data-testid="stDateInput"] input,
.stApp .st-key-history_page_root [data-testid="stDateInput"] .react-aria-DateField,
.stApp .st-key-history_page_root [data-testid="stDateInput"] .react-aria-DateField * {{
    font-size: 13.5px !important;
    font-weight: 500 !important;
    color: var(--av-text) !important;
    -webkit-text-fill-color: var(--av-text) !important;
}}

/* Apply / Reset / Clear Filters Toolbar Buttons (44px tall, 12px radius) */
.stApp .st-key-history_page_root .st-key-history_btn_apply div[data-testid="stButton"] > button,
.stApp .st-key-history_page_root .st-key-history_btn_reset div[data-testid="stButton"] > button,
.stApp .st-key-history_page_root .st-key-history_btn_clear_filters div[data-testid="stButton"] > button {{
    height: 44px !important;
    min-height: 44px !important;
    padding: 0 16px !important;
    border-radius: 12px !important;
    font-size: 13.5px !important;
    font-weight: 600 !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    gap: 8px !important;
    white-space: nowrap !important;
    width: auto !important;
    box-sizing: border-box !important;
}}
.stApp .st-key-history_page_root .st-key-history_btn_apply div[data-testid="stButton"] > button,
.stApp .st-key-history_page_root .st-key-history_btn_clear_filters div[data-testid="stButton"] > button {{
    background-color: var(--av-primary-accent) !important;
    background-image: var(--av-primary-gradient) !important;
    border: 1px solid var(--av-primary-border) !important;
    color: var(--av-on-primary) !important;
    -webkit-text-fill-color: var(--av-on-primary) !important;
    box-shadow: var(--av-primary-shadow) !important;
}}
.stApp .st-key-history_page_root .st-key-history_btn_apply div[data-testid="stButton"] > button *,
.stApp .st-key-history_page_root .st-key-history_btn_clear_filters div[data-testid="stButton"] > button * {{
    color: var(--av-on-primary) !important;
    -webkit-text-fill-color: var(--av-on-primary) !important;
}}
.stApp .st-key-history_page_root .st-key-history_btn_apply div[data-testid="stButton"] > button:hover,
.stApp .st-key-history_page_root .st-key-history_btn_clear_filters div[data-testid="stButton"] > button:hover {{
    background-image: var(--av-primary-gradient-hover) !important;
    transform: translateY(-1px) !important;
}}
.stApp .st-key-history_btn_apply button::before,
.stApp .st-key-history_btn_clear_filters button::before {{
    content: "" !important;
    width: 14px !important;
    height: 14px !important;
    flex-shrink: 0 !important;
    background-color: var(--av-on-primary) !important;
    -webkit-mask-image: {_MASK_FILTER} !important;
    mask-image: {_MASK_FILTER} !important;
    -webkit-mask-size: contain !important;
    mask-size: contain !important;
    -webkit-mask-repeat: no-repeat !important;
    mask-repeat: no-repeat !important;
}}
.stApp .st-key-history_page_root .st-key-history_btn_reset div[data-testid="stButton"] > button {{
    background: var(--av-btn-bg) !important;
    background-color: var(--av-btn-bg) !important;
    border: 1px solid var(--av-btn-border) !important;
    color: var(--av-text) !important;
    -webkit-text-fill-color: var(--av-text) !important;
    box-shadow: none !important;
}}
.stApp .st-key-history_page_root .st-key-history_btn_reset div[data-testid="stButton"] > button:hover {{
    background: var(--av-btn-hover-bg) !important;
    background-color: var(--av-btn-hover-bg) !important;
    border-color: var(--av-primary) !important;
    color: var(--av-primary) !important;
    -webkit-text-fill-color: var(--av-primary) !important;
}}
.stApp .st-key-history_page_root .st-key-history_btn_reset div[data-testid="stButton"] > button::before {{
    content: "" !important;
    width: 14px !important;
    height: 14px !important;
    flex-shrink: 0 !important;
    background-color: currentColor !important;
    -webkit-mask-image: {_MASK_RESET} !important;
    mask-image: {_MASK_RESET} !important;
    -webkit-mask-size: contain !important;
    mask-size: contain !important;
    -webkit-mask-repeat: no-repeat !important;
    mask-repeat: no-repeat !important;
}}

/* Pagination Controls & Active Page Chip */
.stApp .st-key-history_page_root .st-key-history_page_prev div[data-testid="stButton"] > button,
.stApp .st-key-history_page_root .st-key-history_page_next div[data-testid="stButton"] > button {{
    height: 40px !important;
    min-height: 40px !important;
    padding: 0 13px !important;
    border-radius: 10px !important;
    font-size: 13px !important;
    font-weight: 500 !important;
    white-space: nowrap !important;
    width: auto !important;
    background: var(--av-btn-bg) !important;
    background-color: var(--av-btn-bg) !important;
    border: 1px solid var(--av-btn-border) !important;
    color: var(--av-text) !important;
    box-shadow: none !important;
}}
.stApp .st-key-history_page_root .st-key-history_page_prev div[data-testid="stButton"] > button:hover:not(:disabled),
.stApp .st-key-history_page_root .st-key-history_page_next div[data-testid="stButton"] > button:hover:not(:disabled) {{
    background: var(--av-btn-hover-bg) !important;
    background-color: var(--av-btn-hover-bg) !important;
    border-color: var(--av-primary) !important;
    color: var(--av-primary) !important;
}}
.stApp .st-key-history_page_root .st-key-history_page_prev div[data-testid="stButton"] > button:disabled,
.stApp .st-key-history_page_root .st-key-history_page_next div[data-testid="stButton"] > button:disabled {{
    background: var(--av-btn-disabled-bg) !important;
    background-color: var(--av-btn-disabled-bg) !important;
    border-color: var(--av-btn-disabled-border) !important;
    color: var(--av-btn-disabled-text) !important;
    -webkit-text-fill-color: var(--av-btn-disabled-text) !important;
    opacity: 1 !important;
    cursor: not-allowed !important;
}}
.stApp .st-key-history_page_root .st-key-history_page_prev div[data-testid="stButton"] > button:disabled *,
.stApp .st-key-history_page_root .st-key-history_page_next div[data-testid="stButton"] > button:disabled * {{
    color: var(--av-btn-disabled-text) !important;
    -webkit-text-fill-color: var(--av-btn-disabled-text) !important;
}}
.stApp .st-key-history_page_root .st-key-history_page_chip div[data-testid="stButton"] > button {{
    height: 40px !important;
    min-height: 40px !important;
    min-width: 40px !important;
    padding: 0 11px !important;
    border-radius: 10px !important;
    font-size: 13.5px !important;
    font-weight: 700 !important;
    background: var(--av-chip-bg) !important;
    background-color: var(--av-chip-bg) !important;
    border: 1.5px solid var(--av-chip-border) !important;
    color: var(--av-chip-text) !important;
    -webkit-text-fill-color: var(--av-chip-text) !important;
    box-shadow: none !important;
    cursor: default !important;
}}
.stApp .st-key-history_page_root .st-key-history_page_chip div[data-testid="stButton"] > button *,
.stApp .st-key-history_page_root .st-key-history_page_chip div[data-testid="stButton"] > button:hover * {{
    color: var(--av-chip-text) !important;
    -webkit-text-fill-color: var(--av-chip-text) !important;
}}
.stApp .st-key-history_page_root .st-key-history_page_chip div[data-testid="stButton"] > button:hover {{
    background: var(--av-chip-bg) !important;
    background-color: var(--av-chip-bg) !important;
    border-color: var(--av-chip-border) !important;
    color: var(--av-chip-text) !important;
}}

/* --------------------------------------------------------------------------
   4. MORE FILTERS & DANGER ZONE EXPANDERS
   -------------------------------------------------------------------------- */
.stApp .st-key-history_page_root [data-testid="stExpander"] {{
    background: transparent !important;
    border: none !important;
}}
.stApp .st-key-history_page_root [data-testid="stExpander"] details {{
    background: var(--av-card-bg) !important;
    border: 1px solid var(--av-card-border) !important;
    border-radius: 16px !important;
    box-shadow: var(--av-shadow) !important;
    overflow: hidden !important;
}}
.stApp .st-key-history_page_root [data-testid="stExpander"] details summary {{
    background: var(--av-card-bg) !important;
    color: var(--av-text) !important;
    padding: 15px 22px !important;
    font-size: 14px !important;
    font-weight: 600 !important;
    border: none !important;
    box-shadow: none !important;
}}
.stApp .st-key-history_page_root .st-key-history_more_filters details:not([open]) > summary [data-testid="stIconMaterial"] {{
    transform: rotate(90deg) !important;
    transition: transform 0.16s ease !important;
    color: var(--av-text) !important;
}}
.stApp .st-key-history_page_root .st-key-history_more_filters details[open] > summary [data-testid="stIconMaterial"] {{
    transform: rotate(-90deg) !important;
    transition: transform 0.16s ease !important;
    color: var(--av-text) !important;
}}
.stApp .st-key-history_page_root [data-testid="stExpander"] details summary:focus {{
    outline: none !important;
    box-shadow: none !important;
    border-color: transparent !important;
}}
.stApp .st-key-history_page_root [data-testid="stExpander"] details summary:focus-visible {{
    outline: 2px solid var(--av-primary) !important;
    outline-offset: -2px !important;
    box-shadow: none !important;
    border-color: transparent !important;
}}
.stApp .st-key-history_page_root [data-testid="stExpander"] details > div[data-testid="stExpanderDetails"] {{
    padding: 16px 22px 20px 22px !important;
    border-top: 1px solid var(--av-divider) !important;
    background: var(--av-card-bg) !important;
}}
.stApp .st-key-history_page_root .st-key-history_more_filters [data-testid="stExpander"] details summary p,
.stApp .st-key-history_page_root .st-key-history_danger_zone [data-testid="stExpander"] details summary p {{
    display: inline-flex !important;
    align-items: center !important;
    gap: 10px !important;
    font-weight: 600 !important;
    color: var(--av-text) !important;
}}
.stApp .st-key-history_page_root .st-key-history_more_filters [data-testid="stExpander"] details summary p::before {{
    content: "" !important;
    width: 16px !important;
    height: 16px !important;
    flex-shrink: 0 !important;
    background-color: var(--av-primary) !important;
    -webkit-mask-image: {_MASK_SLIDERS} !important;
    mask-image: {_MASK_SLIDERS} !important;
    -webkit-mask-size: contain !important;
    mask-size: contain !important;
    -webkit-mask-repeat: no-repeat !important;
    mask-repeat: no-repeat !important;
}}
.stApp .st-key-history_page_root .st-key-history_danger_zone [data-testid="stExpander"] details summary p {{
    color: var(--av-danger-text) !important;
}}
.stApp .st-key-history_page_root .st-key-history_danger_zone [data-testid="stExpander"] details summary p::before {{
    content: "" !important;
    width: 15px !important;
    height: 15px !important;
    flex-shrink: 0 !important;
    background-color: var(--av-danger-text) !important;
    -webkit-mask-image: {_MASK_ALERT} !important;
    mask-image: {_MASK_ALERT} !important;
    -webkit-mask-size: contain !important;
    mask-size: contain !important;
    -webkit-mask-repeat: no-repeat !important;
    mask-repeat: no-repeat !important;
}}

/* Inputs, Selects & Sliders inside History Scope */
.stApp .st-key-history_page_root [data-testid="stTextInput"] > div > div,
.stApp .st-key-history_page_root [data-testid="stSelectbox"] > div > div,
.stApp .st-key-history_page_root [data-testid="stSelectbox"] .react-aria-ComboBox > div {{
    min-height: 44px !important;
    height: 44px !important;
    border-radius: 12px !important;
    border-color: var(--av-input-border) !important;
    background: var(--av-input-bg) !important;
    color: var(--av-text) !important;
}}
.stApp .st-key-history_page_root [data-testid="stSelectbox"] input,
.stApp .st-key-history_page_root [data-testid="stSelectbox"] button,
.stApp .st-key-history_page_root [data-testid="stSelectbox"] svg,
.stApp .st-key-history_page_root [data-testid="stTextInput"] input {{
    color: var(--av-text) !important;
    -webkit-text-fill-color: var(--av-text) !important;
    opacity: 1 !important;
}}
.stApp .st-key-history_page_root [data-testid="stSelectbox"] button {{
    background: transparent !important;
    background-color: transparent !important;
    border: none !important;
    box-shadow: none !important;
}}
.stApp .st-key-history_page_root [data-testid="stTextInput"] input::placeholder {{
    color: var(--av-text-muted) !important;
    -webkit-text-fill-color: var(--av-text-muted) !important;
}}
.stApp .st-key-history_page_root [data-testid="stWidgetLabel"] p {{
    color: var(--av-text) !important;
}}
.stApp .st-key-history_page_root [data-testid="stTextInput"] > div > div:focus-within,
.stApp .st-key-history_page_root [data-testid="stSelectbox"] > div > div:focus-within,
.stApp .st-key-history_page_root [data-testid="stDateInput"] > div > div:focus-within {{
    outline: none !important;
    border-color: var(--av-primary) !important;
    box-shadow: 0 0 0 3px var(--av-focus-ring) !important;
}}
.stApp .st-key-history_page_root button:focus {{
    outline: none !important;
}}
.stApp .st-key-history_page_root button:focus-visible {{
    outline: 2px solid var(--av-primary) !important;
    outline-offset: 2px !important;
    box-shadow: 0 0 0 3px var(--av-focus-ring) !important;
}}
.stApp .st-key-history_page_root [data-testid="stSlider"] [data-testid="stWidgetLabel"] p,
.stApp .st-key-history_page_root [data-testid="stSlider"] [data-testid="stSliderTickBar"],
.stApp .st-key-history_page_root [data-testid="stSlider"] [data-testid="stSliderTickBar"] div,
.stApp .st-key-history_page_root [data-testid="stSlider"] [data-testid="stSliderTickBar"] p,
.stApp .st-key-history_page_root [data-testid="stSlider"] [data-testid="stSliderTickBarMin"],
.stApp .st-key-history_page_root [data-testid="stSlider"] [data-testid="stSliderTickBarMax"] {{
    color: var(--av-text-muted) !important;
    -webkit-text-fill-color: var(--av-text-muted) !important;
}}
.stApp .st-key-history_page_root [data-testid="stSlider"] [data-testid="stSliderThumbValue"] {{
    color: var(--av-primary) !important;
    -webkit-text-fill-color: var(--av-primary) !important;
}}
.stApp .st-key-history_page_root [data-testid="stSlider"] div[role="slider"] {{
    background-color: var(--av-primary-accent) !important;
    border-color: var(--av-primary-border) !important;
}}

/* Date Range Calendar (#stFloatingOverlayPortal [data-testid="stDateInputCalendar"]) & Select Popovers inside History Scope */
body:has(.stApp:not([data-theme="light"]) .st-key-history_page_root) [data-testid="stDateInputCalendar"],
body:has(.stApp:not([data-theme="light"]) .st-key-history_page_root) [data-testid="stDateInputCalendar"] [role="application"],
body:has(.stApp:not([data-theme="light"]) .st-key-history_page_root) [data-testid="stDateInputCalendar"] header,
body:has(.stApp:not([data-theme="light"]) .st-key-history_page_root) [data-testid="stDateInputCalendar"] table[role="grid"],
body:has(.stApp:not([data-theme="light"]) .st-key-history_page_root) [data-baseweb="popover"],
body:has(.stApp:not([data-theme="light"]) .st-key-history_page_root) [data-baseweb="menu"],
body:has(.stApp:not([data-theme="light"]) .st-key-history_page_root) #stFloatingOverlayPortal [role="listbox"],
body:has(.stApp:not([data-theme="light"]) .st-key-history_page_root) [role="listbox"] {{
    background: #1B1628 !important;
    background-color: #1B1628 !important;
    border-color: #443258 !important;
    color: #F5F0FF !important;
}}
body:has(.stApp:not([data-theme="light"]) .st-key-history_page_root) [data-testid="stDateInputCalendar"] {{
    border: 1px solid #443258 !important;
    border-radius: 14px !important;
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.45) !important;
}}
body:has(.stApp:not([data-theme="light"]) .st-key-history_page_root) [data-testid="stDateInputCalendar"] :is(span, th, button, div[role="button"]),
body:has(.stApp:not([data-theme="light"]) .st-key-history_page_root) [data-baseweb="menu"] [role="option"],
body:has(.stApp:not([data-theme="light"]) .st-key-history_page_root) #stFloatingOverlayPortal [role="option"] {{
    color: #F5F0FF !important;
}}
body:has(.stApp:not([data-theme="light"]) .st-key-history_page_root) [data-testid="stDateInputCalendar"] button[data-rac],
body:has(.stApp:not([data-theme="light"]) .st-key-history_page_root) [data-testid="stDateInputCalendar"] div[role="button"][data-rac]:not([data-selected="true"]):not([aria-selected="true"]) {{
    background: transparent !important;
    background-color: transparent !important;
}}
body:has(.stApp:not([data-theme="light"]) .st-key-history_page_root) [data-testid="stDateInputCalendar"] div[role="button"][data-rac][data-selected="true"]:not([data-selection-start="true"]):not([data-selection-end="true"]),
body:has(.stApp:not([data-theme="light"]) .st-key-history_page_root) [data-testid="stDateInputCalendar"] [data-selected="true"]:not([data-selection-start="true"]):not([data-selection-end="true"]) {{
    background: #30224B !important;
    background-color: #30224B !important;
    color: #EFE7FF !important;
    border-radius: 8px !important;
}}
body:has(.stApp:not([data-theme="light"]) .st-key-history_page_root) [data-testid="stDateInputCalendar"] div[role="button"][data-rac][data-selected="true"][data-selection-start="true"],
body:has(.stApp:not([data-theme="light"]) .st-key-history_page_root) [data-testid="stDateInputCalendar"] div[role="button"][data-rac][data-selected="true"][data-selection-end="true"],
body:has(.stApp:not([data-theme="light"]) .st-key-history_page_root) [data-testid="stDateInputCalendar"] [data-selected="true"][data-selection-start="true"],
body:has(.stApp:not([data-theme="light"]) .st-key-history_page_root) [data-testid="stDateInputCalendar"] [data-selected="true"][data-selection-end="true"],
body:has(.stApp:not([data-theme="light"]) .st-key-history_page_root) [data-testid="stDateInputCalendar"] [aria-selected="true"],
body:has(.stApp:not([data-theme="light"]) .st-key-history_page_root) [data-baseweb="menu"] [aria-selected="true"] {{
    background: #783BE5 !important;
    background-color: #783BE5 !important;
    color: #FFFFFF !important;
    border-radius: 8px !important;
}}
body:has(.stApp[data-theme="light"] .st-key-history_page_root) [data-testid="stDateInputCalendar"],
body:has(.stApp[data-theme="light"] .st-key-history_page_root) [data-testid="stDateInputCalendar"] > div,
body:has(.stApp[data-theme="light"] .st-key-history_page_root) [data-testid="stDateInputCalendar"] [role="application"],
body:has(.stApp[data-theme="light"] .st-key-history_page_root) [data-testid="stDateInputCalendar"] header,
body:has(.stApp[data-theme="light"] .st-key-history_page_root) [data-testid="stDateInputCalendar"] table[role="grid"],
body:has(.stApp[data-theme="light"] .st-key-history_page_root) [data-testid="stDateInputCalendar"] thead,
body:has(.stApp[data-theme="light"] .st-key-history_page_root) [data-testid="stDateInputCalendar"] tbody,
body:has(.stApp[data-theme="light"] .st-key-history_page_root) [data-testid="stDateInputCalendar"] td[role="gridcell"],
body:has(.stApp[data-theme="light"] .st-key-history_page_root) #stFloatingOverlayPortal [role="listbox"],
body:has(.stApp[data-theme="light"] .st-key-history_page_root) [data-baseweb="popover"],
body:has(.stApp[data-theme="light"] .st-key-history_page_root) [data-baseweb="menu"],
body:has(.stApp[data-theme="light"] .st-key-history_page_root) [role="listbox"] {{
    background: #FFFFFF !important;
    background-color: #FFFFFF !important;
    border-color: #DFD2F7 !important;
    color: #191331 !important;
    color-scheme: light !important;
}}
body:has(.stApp[data-theme="light"] .st-key-history_page_root) [data-testid="stDateInputCalendar"] {{
    border: 1px solid #DFD2F7 !important;
    border-radius: 14px !important;
    box-shadow: 0 12px 32px rgba(83, 42, 145, 0.16) !important;
}}
body:has(.stApp[data-theme="light"] .st-key-history_page_root) [data-testid="stDateInputCalendar"] *,
body:has(.stApp[data-theme="light"] .st-key-history_page_root) #stFloatingOverlayPortal [role="option"] {{
    color: #191331 !important;
}}
body:has(.stApp[data-theme="light"] .st-key-history_page_root) [data-testid="stDateInputCalendar"] button[data-rac],
body:has(.stApp[data-theme="light"] .st-key-history_page_root) [data-testid="stDateInputCalendar"] div[role="button"][data-rac]:not([data-selected="true"]):not([aria-selected="true"]) {{
    background: transparent !important;
    background-color: transparent !important;
}}
body:has(.stApp[data-theme="light"] .st-key-history_page_root) [data-testid="stDateInputCalendar"] [data-outside-month="true"],
body:has(.stApp[data-theme="light"] .st-key-history_page_root) [data-testid="stDateInputCalendar"] [data-disabled="true"] {{
    color: #A297BB !important;
}}
body:has(.stApp[data-theme="light"] .st-key-history_page_root) [data-testid="stDateInputCalendar"] svg {{
    color: #51476B !important;
    fill: currentColor !important;
}}
body:has(.stApp[data-theme="light"] .st-key-history_page_root) [data-testid="stDateInputCalendar"] button[data-rac]:hover,
body:has(.stApp[data-theme="light"] .st-key-history_page_root) [data-testid="stDateInputCalendar"] div[role="button"][data-rac]:not([data-selected="true"]):not([data-disabled="true"]):hover,
body:has(.stApp[data-theme="light"] .st-key-history_page_root) #stFloatingOverlayPortal [role="option"]:hover {{
    background: #F5F0FC !important;
    background-color: #F5F0FC !important;
    color: #4C1D95 !important;
    border-radius: 8px !important;
}}
body:has(.stApp[data-theme="light"] .st-key-history_page_root) [data-testid="stDateInputCalendar"] div[role="button"][data-rac][data-selected="true"]:not([data-selection-start="true"]):not([data-selection-end="true"]),
body:has(.stApp[data-theme="light"] .st-key-history_page_root) [data-testid="stDateInputCalendar"] [data-selected="true"]:not([data-selection-start="true"]):not([data-selection-end="true"]) {{
    background: #EDE3FC !important;
    background-color: #EDE3FC !important;
    color: #4C1D95 !important;
    border-radius: 8px !important;
}}
body:has(.stApp[data-theme="light"] .st-key-history_page_root) [data-testid="stDateInputCalendar"] div[role="button"][data-rac][data-selected="true"][data-selection-start="true"],
body:has(.stApp[data-theme="light"] .st-key-history_page_root) [data-testid="stDateInputCalendar"] div[role="button"][data-rac][data-selected="true"][data-selection-end="true"],
body:has(.stApp[data-theme="light"] .st-key-history_page_root) [data-testid="stDateInputCalendar"] [data-selected="true"][data-selection-start="true"],
body:has(.stApp[data-theme="light"] .st-key-history_page_root) [data-testid="stDateInputCalendar"] [data-selected="true"][data-selection-end="true"],
body:has(.stApp[data-theme="light"] .st-key-history_page_root) [data-testid="stDateInputCalendar"] [aria-selected="true"],
body:has(.stApp[data-theme="light"] .st-key-history_page_root) [data-baseweb="menu"] [aria-selected="true"] {{
    background: #7735E8 !important;
    background-color: #7735E8 !important;
    color: #FFFFFF !important;
    border-radius: 8px !important;
}}
body:has(.stApp[data-theme="light"] .st-key-history_page_root) [data-testid="stDateInputCalendar"] [data-selection-start="true"] *,
body:has(.stApp[data-theme="light"] .st-key-history_page_root) [data-testid="stDateInputCalendar"] [data-selection-end="true"] * {{
    color: #FFFFFF !important;
}}
body:has(.stApp[data-theme="light"] .st-key-history_page_root) [data-baseweb="menu"] [role="option"]:hover,
body:has(.stApp:not([data-theme="light"]) .st-key-history_page_root) [data-baseweb="menu"] [role="option"]:hover {{
    background: rgba(119, 53, 232, 0.14) !important;
}}

/* --------------------------------------------------------------------------
   5. RECORDS HTML TABLE
   -------------------------------------------------------------------------- */
.hist-table-card {{
    width: 100% !important;
    background: var(--av-card-bg) !important;
    border: 1px solid var(--av-card-border) !important;
    border-radius: 16px !important;
    box-shadow: var(--av-shadow) !important;
    overflow: hidden !important;
    box-sizing: border-box !important;
}}
.hist-table-scroll {{
    width: 100% !important;
    overflow-x: auto !important;
    max-width: 100% !important;
    -webkit-overflow-scrolling: touch !important;
}}
.hist-table-scroll:focus {{
    outline: none !important;
}}
.hist-table-scroll:focus-visible {{
    outline: 2px solid var(--av-primary) !important;
    outline-offset: -2px !important;
}}
.hist-table {{
    width: 100% !important;
    border-collapse: separate !important;
    border-spacing: 0 !important;
    background: var(--av-card-bg) !important;
    font-family: var(--font-family) !important;
    font-size: 13.5px !important;
    color: var(--av-text) !important;
}}
.hist-table thead {{
    position: sticky !important;
    top: 0 !important;
    z-index: 1 !important;
}}
.hist-table thead th {{
    background: var(--av-thead-bg) !important;
    color: var(--av-thead-text) !important;
    font-size: 13.5px !important;
    font-weight: 600 !important;
    padding: 13px 16px !important;
    border-bottom: 1px solid var(--av-divider) !important;
    white-space: nowrap !important;
    vertical-align: middle !important;
}}
.hist-table thead th.is-left {{ text-align: left !important; }}
.hist-table thead th.is-center {{ text-align: center !important; }}
.hist-th-inner {{
    display: inline-flex !important;
    align-items: center !important;
    gap: 7px !important;
}}
.hist-th-svg {{
    color: var(--av-primary) !important;
    flex-shrink: 0 !important;
}}
.hist-table tbody td {{
    padding: 14px 16px !important;
    border-bottom: 1px solid var(--av-row-divider) !important;
    color: var(--av-text) !important;
    white-space: nowrap !important;
    vertical-align: middle !important;
    background: transparent !important;
    transition: background-color 0.14s ease !important;
}}
.hist-table tbody td.is-left {{ text-align: left !important; }}
.hist-table tbody td.is-center {{ text-align: center !important; }}
.hist-table tbody tr:last-child td {{
    border-bottom: none !important;
}}
.hist-table tbody tr:hover td {{
    background: var(--av-row-hover) !important;
}}
.hist-num-cell {{
    font-variant-numeric: tabular-nums !important;
    font-weight: 500 !important;
}}

/* Table Pills & Gender Cell */
.hist-pill {{
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    gap: 6px !important;
    padding: 4px 12px !important;
    border-radius: 999px !important;
    font-size: 12.5px !important;
    font-weight: 600 !important;
    line-height: 1.25 !important;
    white-space: nowrap !important;
}}
.hist-pill-compact {{
    padding: 4px 13px !important;
    font-variant-numeric: tabular-nums !important;
}}
.hist-pill-violet {{
    background: var(--av-pill-bg) !important;
    border: 1px solid var(--av-pill-border) !important;
    color: var(--av-pill-text) !important;
}}
.hist-pill-muted {{
    background: var(--av-muted-pill-bg) !important;
    border: 1px solid var(--av-muted-pill-border) !important;
    color: var(--av-muted-pill-text) !important;
}}
.hist-pill-svg {{
    width: 14px !important;
    height: 14px !important;
    flex-shrink: 0 !important;
}}
.hist-gender-cell {{
    display: inline-flex !important;
    align-items: center !important;
    gap: 7px !important;
    color: var(--av-text) !important;
    font-weight: 500 !important;
}}
.hist-gender-svg.is-male {{ color: var(--av-male-color) !important; }}
.hist-gender-svg.is-female {{ color: var(--av-female-color) !important; }}

/* --------------------------------------------------------------------------
   6. EMPTY STATE CARD (FOLDER-WITH-CLOCK ILLUSTRATION)
   -------------------------------------------------------------------------- */
.hist-empty-card {{
    display: flex !important;
    flex-direction: column !important;
    align-items: center !important;
    justify-content: center !important;
    text-align: center !important;
    padding: 58px 24px !important;
    background: var(--av-card-bg) !important;
    border: 1px solid var(--av-card-border) !important;
    border-radius: 16px !important;
    box-shadow: var(--av-shadow) !important;
    gap: 10px !important;
    box-sizing: border-box !important;
}}
.hist-empty-illus-wrap {{
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    margin-bottom: 4px !important;
}}
.hist-empty-illus {{
    width: 112px !important;
    height: 92px !important;
    display: block !important;
}}
.hist-empty-title {{
    font-family: var(--font-heading) !important;
    font-size: clamp(1.4rem, 1.55vw, 1.65rem) !important;
    font-weight: 700 !important;
    line-height: 1.25 !important;
    color: var(--av-text) !important;
    margin: 0 !important;
}}
.hist-empty-desc {{
    font-size: 14.5px !important;
    line-height: 1.5 !important;
    color: var(--av-text-muted) !important;
    max-width: 520px !important;
}}
.stApp .st-key-history_empty_actions {{
    display: flex !important;
    justify-content: center !important;
    margin-top: 4px !important;
}}

/* --------------------------------------------------------------------------
   7. BOTTOM ROW (~5:6 RATIO, EQUAL-HEIGHT CARDS, FULL-WIDTH EXPORT BUTTON)
   -------------------------------------------------------------------------- */
.stApp .st-key-history_page_root [data-testid="stHorizontalBlock"]:has(.st-key-history_export_card) {{
    display: flex !important;
    align-items: stretch !important;
    gap: 18px !important;
}}
.stApp .st-key-history_page_root [data-testid="stHorizontalBlock"]:has(.st-key-history_export_card) > [data-testid="stColumn"] {{
    display: flex !important;
    flex-direction: column !important;
    min-width: 0 !important;
}}
.stApp .st-key-history_page_root [data-testid="stHorizontalBlock"]:has(.st-key-history_export_card) > [data-testid="stColumn"] > [data-testid="stVerticalBlock"],
.stApp .st-key-history_page_root [data-testid="stHorizontalBlock"]:has(.st-key-history_export_card) > [data-testid="stColumn"] [data-testid="stLayoutWrapper"] {{
    display: flex !important;
    flex-direction: column !important;
    flex: 1 1 auto !important;
    height: 100% !important;
}}
.stApp .st-key-history_export_card,
.stApp .st-key-history_manage_card {{
    background: var(--av-card-bg) !important;
    border: 1px solid var(--av-card-border) !important;
    border-radius: 16px !important;
    padding: 22px 24px !important;
    box-shadow: var(--av-shadow) !important;
    box-sizing: border-box !important;
    flex: 1 1 auto !important;
    height: 100% !important;
    display: flex !important;
    flex-direction: column !important;
    justify-content: space-between !important;
    gap: 16px !important;
}}
.hist-bottom-card-head {{
    display: flex !important;
    flex-direction: column !important;
    gap: 6px !important;
}}
.hist-bottom-title-row {{
    display: flex !important;
    align-items: center !important;
    gap: 10px !important;
    color: var(--av-primary) !important;
}}
.stApp .st-key-history_page_root h3.hist-bottom-title,
.hist-bottom-title {{
    font-family: var(--font-heading) !important;
    font-size: 18px !important;
    font-weight: 700 !important;
    line-height: 1.25 !important;
    color: var(--av-text) !important;
    margin: 0 !important;
}}
.hist-bottom-desc {{
    font-size: 13.5px !important;
    color: var(--av-text-muted) !important;
    margin: 0 !important;
    line-height: 1.45 !important;
}}

/* Full-width Solid Purple Gradient Export History (CSV) Button (Light + Dark, Enabled + Disabled) */
.stApp .st-key-history_page_root .st-key-history_export_csv,
.stApp .st-key-history_page_root .st-key-history_export_csv > [data-testid="stVerticalBlock"],
.stApp .st-key-history_page_root .st-key-history_export_csv [data-testid="stElementContainer"],
.stApp .st-key-history_page_root .st-key-history_export_csv [data-testid="stDownloadButton"] {{
    display: flex !important;
    justify-content: stretch !important;
    align-items: center !important;
    width: 100% !important;
}}
.stApp .st-key-history_page_root .st-key-history_export_csv button {{
    background-color: var(--av-primary-accent) !important;
    background-image: var(--av-primary-gradient) !important;
    border: 1px solid var(--av-primary-border) !important;
    border-radius: 12px !important;
    color: var(--av-on-primary) !important;
    -webkit-text-fill-color: var(--av-on-primary) !important;
    font-size: 14px !important;
    font-weight: 600 !important;
    height: 48px !important;
    min-height: 48px !important;
    padding: 0 20px !important;
    box-shadow: var(--av-primary-shadow) !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    gap: 8px !important;
    width: 100% !important;
    min-width: 100% !important;
    white-space: nowrap !important;
    margin: 0 !important;
}}
.stApp .st-key-history_export_csv button * {{
    color: var(--av-on-primary) !important;
    -webkit-text-fill-color: var(--av-on-primary) !important;
}}
.stApp .st-key-history_export_csv button:hover:not(:disabled) {{
    background-image: var(--av-primary-gradient-hover) !important;
    transform: translateY(-1px) !important;
}}
.stApp .st-key-history_export_csv button:disabled {{
    background: var(--av-export-disabled-bg) !important;
    background-color: var(--av-export-disabled-bg) !important;
    background-image: var(--av-export-disabled-bg) !important;
    border-color: var(--av-export-disabled-border) !important;
    color: var(--av-export-disabled-text) !important;
    -webkit-text-fill-color: var(--av-export-disabled-text) !important;
    box-shadow: none !important;
    opacity: 0.94 !important;
    cursor: not-allowed !important;
}}
.stApp .st-key-history_export_csv button:disabled * {{
    color: var(--av-export-disabled-text) !important;
    -webkit-text-fill-color: var(--av-export-disabled-text) !important;
}}
.stApp .st-key-history_export_csv button::before {{
    content: "" !important;
    width: 16px !important;
    height: 16px !important;
    flex-shrink: 0 !important;
    background-color: var(--av-on-primary) !important;
    -webkit-mask-image: {_MASK_DOWNLOAD} !important;
    mask-image: {_MASK_DOWNLOAD} !important;
    -webkit-mask-size: contain !important;
    mask-size: contain !important;
    -webkit-mask-repeat: no-repeat !important;
    mask-repeat: no-repeat !important;
}}
.stApp .st-key-history_export_csv button:disabled::before {{
    background-color: var(--av-export-disabled-text) !important;
}}

/* Manage History Selectbox + Remove Button (matched 44px height, 12px radius) */
.stApp .st-key-history_manage_card [data-testid="stHorizontalBlock"]:has(.st-key-delete_history_row) {{
    display: flex !important;
    align-items: center !important;
    gap: 10px !important;
    flex-wrap: wrap !important;
}}
.stApp .st-key-history_manage_card [data-testid="stHorizontalBlock"]:has(.st-key-delete_history_row) > [data-testid="stColumn"]:first-child {{
    flex: 1 1 200px !important;
    min-width: 170px !important;
    width: auto !important;
}}
.stApp .st-key-history_manage_card [data-testid="stHorizontalBlock"]:has(.st-key-delete_history_row) > [data-testid="stColumn"]:last-child {{
    flex: 0 0 auto !important;
    width: auto !important;
}}
.stApp .st-key-history_page_root .st-key-history_manage_card div.st-key-delete_history_row div[data-testid="stButton"] > button,
.stApp .st-key-history_page_root .st-key-history_danger_zone div.st-key-delete_history_all div[data-testid="stButton"] > button:not(:disabled) {{
    background: var(--av-danger-bg) !important;
    background-color: var(--av-danger-bg) !important;
    background-image: none !important;
    border: 1px solid var(--av-danger-border) !important;
    color: var(--av-danger-text) !important;
    -webkit-text-fill-color: var(--av-danger-text) !important;
    border-radius: 12px !important;
    font-size: 13.5px !important;
    font-weight: 600 !important;
    height: 44px !important;
    min-height: 44px !important;
    padding: 0 16px !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    gap: 8px !important;
    white-space: nowrap !important;
    box-shadow: none !important;
}}
.stApp .st-key-history_page_root .st-key-history_manage_card div.st-key-delete_history_row div[data-testid="stButton"] > button *,
.stApp .st-key-history_page_root .st-key-history_danger_zone div.st-key-delete_history_all div[data-testid="stButton"] > button:not(:disabled) * {{
    color: var(--av-danger-text) !important;
    -webkit-text-fill-color: var(--av-danger-text) !important;
}}
.stApp .st-key-history_page_root .st-key-history_manage_card div.st-key-delete_history_row div[data-testid="stButton"] > button:hover:not(:disabled),
.stApp .st-key-history_page_root .st-key-history_danger_zone div.st-key-delete_history_all div[data-testid="stButton"] > button:not(:disabled):hover {{
    background: var(--av-danger-hover-bg) !important;
    background-color: var(--av-danger-hover-bg) !important;
    border-color: var(--av-danger-border) !important;
}}
.stApp .st-key-history_page_root .st-key-history_manage_card div.st-key-delete_history_row div[data-testid="stButton"] > button::before,
.stApp .st-key-history_page_root .st-key-history_danger_zone div.st-key-delete_history_all div[data-testid="stButton"] > button::before {{
    content: "" !important;
    width: 15px !important;
    height: 15px !important;
    flex-shrink: 0 !important;
    background-color: currentColor !important;
    -webkit-mask-image: {_MASK_TRASH} !important;
    mask-image: {_MASK_TRASH} !important;
    -webkit-mask-size: contain !important;
    mask-size: contain !important;
    -webkit-mask-repeat: no-repeat !important;
    mask-repeat: no-repeat !important;
}}
.stApp .st-key-history_page_root .st-key-history_manage_card div.st-key-delete_history_row div[data-testid="stButton"] > button:disabled,
.stApp .st-key-history_page_root .st-key-history_danger_zone div.st-key-delete_history_all div[data-testid="stButton"] > button:disabled {{
    background: var(--av-danger-disabled-bg) !important;
    background-color: var(--av-danger-disabled-bg) !important;
    background-image: none !important;
    border-color: var(--av-danger-disabled-border) !important;
    color: var(--av-danger-disabled-text) !important;
    -webkit-text-fill-color: var(--av-danger-disabled-text) !important;
    opacity: 0.92 !important;
    cursor: not-allowed !important;
}}
.stApp .st-key-history_page_root .st-key-history_manage_card div.st-key-delete_history_row div[data-testid="stButton"] > button:disabled *,
.stApp .st-key-history_page_root .st-key-history_danger_zone div.st-key-delete_history_all div[data-testid="stButton"] > button:disabled * {{
    color: var(--av-danger-disabled-text) !important;
    -webkit-text-fill-color: var(--av-danger-disabled-text) !important;
}}
.stApp .st-key-history_page_root .st-key-history_manage_card div.st-key-history_btn_confirm_delete_row div[data-testid="stButton"] > button {{
    background: var(--av-danger-solid) !important;
    background-color: var(--av-danger-solid) !important;
    background-image: none !important;
    border: 1px solid var(--av-danger-solid) !important;
    color: var(--av-on-primary) !important;
    -webkit-text-fill-color: var(--av-on-primary) !important;
    border-radius: 10px !important;
    font-size: 13px !important;
    font-weight: 600 !important;
    height: 36px !important;
    min-height: 36px !important;
    padding: 0 14px !important;
    box-shadow: none !important;
}}
.stApp .st-key-history_page_root .st-key-history_manage_card div.st-key-history_btn_confirm_delete_row div[data-testid="stButton"] > button:hover {{
    background: #B91C1C !important;
    background-color: #B91C1C !important;
    border-color: #B91C1C !important;
}}
.stApp .st-key-history_page_root .st-key-history_manage_card div.st-key-history_btn_confirm_delete_row div[data-testid="stButton"] > button * {{
    color: var(--av-on-primary) !important;
    -webkit-text-fill-color: var(--av-on-primary) !important;
}}
.stApp .st-key-history_page_root .st-key-history_manage_card div.st-key-history_btn_cancel_delete_row div[data-testid="stButton"] > button {{
    background: var(--av-btn-bg) !important;
    background-color: var(--av-btn-bg) !important;
    background-image: none !important;
    border: 1px solid var(--av-btn-border) !important;
    color: var(--av-text) !important;
    -webkit-text-fill-color: var(--av-text) !important;
    border-radius: 10px !important;
    font-size: 13px !important;
    font-weight: 600 !important;
    height: 36px !important;
    min-height: 36px !important;
    padding: 0 14px !important;
    box-shadow: none !important;
}}
.stApp .st-key-history_page_root .st-key-history_manage_card div.st-key-history_btn_cancel_delete_row div[data-testid="stButton"] > button * {{
    color: var(--av-text) !important;
    -webkit-text-fill-color: var(--av-text) !important;
}}
.hist-confirm-banner {{
    font-size: 13px !important;
    color: var(--av-danger-text) !important;
    background: var(--av-danger-hover-bg) !important;
    border: 1px solid var(--av-danger-disabled-border) !important;
    border-radius: 10px !important;
    padding: 8px 12px !important;
}}

/* Friendly Error Card & Skeleton */
.hist-error-card {{
    display: flex !important;
    align-items: center !important;
    gap: 14px !important;
    padding: 18px 22px !important;
    border-radius: 16px !important;
    background: var(--av-error-bg) !important;
    border: 1px solid var(--av-error-border) !important;
}}
.hist-error-badge {{
    width: 44px !important;
    height: 44px !important;
    border-radius: 50% !important;
    background: var(--av-danger-hover-bg) !important;
    color: var(--av-danger-text) !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    flex-shrink: 0 !important;
}}
.hist-error-title {{
    font-size: 15.5px !important;
    font-weight: 700 !important;
    color: var(--av-text) !important;
}}
.hist-error-desc {{
    font-size: 13.5px !important;
    color: var(--av-text-muted) !important;
}}
.hist-skel-wrap {{
    display: flex !important;
    flex-direction: column !important;
    gap: 16px !important;
}}
.hist-skel-circle {{ width: 48px; height: 48px; border-radius: 50%; flex-shrink: 0; }}
.hist-skel-line-sm {{ width: 110px; height: 13px; margin-bottom: 6px; }}
.hist-skel-num {{ width: 56px; height: 28px; }}
.hist-skel-toolbar {{
    padding: 14px 20px;
    border-radius: 16px;
    background: var(--av-card-bg);
    border: 1px solid var(--av-card-border);
}}
.hist-skel-bar {{ width: 100%; height: 36px; }}
.hist-skel-thead {{ padding: 13px 16px; background: var(--av-thead-bg); border-bottom: 1px solid var(--av-divider); }}
.hist-skel-tbody {{ padding: 14px 16px; display: flex; flex-direction: column; gap: 16px; }}
.hist-skel-row {{ display: grid; grid-template-columns: 2fr 1.4fr 0.6fr 1fr 0.8fr 1fr 1.3fr; gap: 14px; align-items: center; }}
.hist-skel-cell-wide, .hist-skel-cell-pill, .hist-skel-cell-sm, .hist-skel-cell-md {{ height: 18px; }}

/* Reduced Motion */
@media (prefers-reduced-motion: reduce) {{
    .stApp .st-key-history_page_root button,
    .hist-table tbody td,
    .stApp .st-key-history_page_root .st-key-history_more_filters summary [data-testid="stIconMaterial"] {{
        transition: none !important;
    }}
    .stApp .st-key-history_page_root button:hover {{
        transform: none !important;
    }}
    .stApp .st-key-history_page_root .av-skel {{
        animation: none !important;
    }}
}}

/* RESPONSIVE: COMPACT DESKTOP / TABLET (<= 1120px) */
@media (max-width: 1120px) {{
    .hist-stat-card {{
        padding: 16px 18px !important;
        gap: 12px !important;
    }}
    .hist-stat-badge {{
        width: 44px !important;
        height: 44px !important;
        min-width: 44px !important;
        min-height: 44px !important;
    }}
    .hist-stat-label {{
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: clip !important;
        line-height: 1.25 !important;
    }}
    .hist-stat-value {{
        font-size: 24px !important;
    }}
    .stApp .st-key-history_toolbar_card [data-testid="stColumn"]:has(.st-key-history_toolbar_right) {{
        margin-left: 0 !important;
        width: 100% !important;
        padding-top: 8px !important;
        border-top: 1px solid var(--av-divider) !important;
    }}
    .stApp .st-key-history_page_root .st-key-history_toolbar_right {{
        padding-left: 0 !important;
    }}
    .stApp .st-key-history_page_root .st-key-history_toolbar_right::before {{
        display: none !important;
    }}
    .stApp .st-key-history_page_root [data-testid="stHorizontalBlock"]:has(.st-key-history_export_card) {{
        flex-direction: column !important;
        align-items: stretch !important;
    }}
    .stApp .st-key-history_page_root [data-testid="stHorizontalBlock"]:has(.st-key-history_export_card) > [data-testid="stColumn"] {{
        flex: 1 1 100% !important;
        width: 100% !important;
        max-width: 100% !important;
        min-width: 0 !important;
    }}
}}

/* RESPONSIVE: MOBILE (<= 720px) */
@media (max-width: 720px) {{
    .hist-stats-grid {{
        grid-template-columns: 1fr !important;
        gap: 12px !important;
    }}
    .hist-privacy-pill {{
        margin-inline-start: 0 !important;
    }}
    .stApp .st-key-history_toolbar_left [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(2) {{
        flex: 1 1 100% !important;
        width: 100% !important;
    }}
    .stApp .st-key-history_manage_card [data-testid="stHorizontalBlock"] {{
        flex-direction: column !important;
        align-items: stretch !important;
    }}
    .stApp .st-key-history_manage_card [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {{
        flex: 1 1 100% !important;
        width: 100% !important;
        max-width: 100% !important;
        min-width: 0 !important;
    }}
    .stApp .st-key-delete_history_row button {{
        width: 100% !important;
    }}
    .stApp .st-key-history_toolbar_right [data-testid="stHorizontalBlock"] {{
        flex-wrap: wrap !important;
    }}
}}
</style>
"""
