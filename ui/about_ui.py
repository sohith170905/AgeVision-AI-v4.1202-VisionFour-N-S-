"""Structured UI components and authoritative data helpers for the About AI page."""

from __future__ import annotations

import base64
import functools
import html
import json
from pathlib import Path
from typing import Any, Dict, List

from ui.face_select import clean_html_string, load_evaluation_metrics_data, render_evaluation_table


_EXPRESSION_ITEMS: List[Dict[str, str]] = [
    {"name": "Happy", "tone": "happy", "asset": "agevision_expr_happy.svg"},
    {"name": "Neutral", "tone": "neutral", "asset": "agevision_expr_neutral.svg"},
    {"name": "Sad", "tone": "sad", "asset": "agevision_expr_sad.svg"},
    {"name": "Angry", "tone": "angry", "asset": "agevision_expr_angry.svg"},
    {"name": "Surprise", "tone": "surprise", "asset": "agevision_expr_surprise.svg"},
    {"name": "Fear", "tone": "fear", "asset": "agevision_expr_fear.svg"},
    {"name": "Disgust", "tone": "disgust", "asset": "agevision_expr_disgust.svg"},
]


def _with_fixed_svg_bounds(icons: Dict[str, str]) -> Dict[str, str]:
    """Ensure every inline UI icon has explicit width/height bounds even before CSS parses."""
    return {
        k: v.replace('<svg viewBox="', '<svg width="20" height="20" viewBox="', 1)
        for k, v in icons.items()
    }


_ABOUT_ICONS: Dict[str, str] = _with_fixed_svg_bounds({
    "camera": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"/>'
        '<circle cx="12" cy="13" r="4"/></svg>'
    ),
    "sliders": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<line x1="4" y1="21" x2="4" y2="14"/><line x1="4" y1="10" x2="4" y2="3"/>'
        '<line x1="12" y1="21" x2="12" y2="12"/><line x1="12" y1="8" x2="12" y2="3"/>'
        '<line x1="20" y1="21" x2="20" y2="16"/><line x1="20" y1="12" x2="20" y2="3"/>'
        '<line x1="1" y1="14" x2="7" y2="14"/><line x1="9" y1="8" x2="15" y2="8"/>'
        '<line x1="17" y1="16" x2="23" y2="16"/></svg>'
    ),
    "cpu": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/>'
        '<line x1="9" y1="1" x2="9" y2="4"/><line x1="15" y1="1" x2="15" y2="4"/>'
        '<line x1="9" y1="20" x2="9" y2="23"/><line x1="15" y1="20" x2="15" y2="23"/>'
        '<line x1="20" y1="9" x2="23" y2="9"/><line x1="20" y1="14" x2="23" y2="14"/>'
        '<line x1="1" y1="9" x2="4" y2="9"/><line x1="1" y1="14" x2="4" y2="14"/></svg>'
    ),
    "bar_chart": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/>'
        '<line x1="6" y1="20" x2="6" y2="14"/></svg>'
    ),
    "image": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8.5" cy="8.5" r="1.5"/>'
        '<polyline points="21 15 16 10 5 21"/></svg>'
    ),
    "layers": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<polygon points="12 2 2 7 12 12 22 7 12 2"/>'
        '<polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/></svg>'
    ),
    "monitor": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<rect x="2" y="3" width="20" height="14" rx="2"/>'
        '<line x1="8" y1="21" x2="16" y2="21"/><line x1="12" y1="17" x2="12" y2="21"/></svg>'
    ),
    "users": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<path d="M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2"/>'
        '<circle cx="9" cy="7" r="4"/>'
        '<path d="M23 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/></svg>'
    ),
    "trending_up": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<polyline points="23 6 13.5 15.5 8.5 10.5 1 18"/>'
        '<polyline points="17 6 23 6 23 12"/></svg>'
    ),
    "target": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/>'
        '<circle cx="12" cy="12" r="2"/></svg>'
    ),
    "scan_face": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<path d="M3 7V5a2 2 0 0 1 2-2h2"/><path d="M17 3h2a2 2 0 0 1 2 2v2"/>'
        '<path d="M21 17v2a2 2 0 0 1-2 2h-2"/><path d="M7 21H5a2 2 0 0 1-2-2v-2"/>'
        '<circle cx="12" cy="10" r="3"/><path d="M8.5 16.5a5 5 0 0 1 7 0"/></svg>'
    ),
    "smile": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<circle cx="12" cy="12" r="10"/>'
        '<path d="M8 14s1.5 2 4 2 4-2 4-2"/>'
        '<line x1="9" y1="9" x2="9.01" y2="9"/><line x1="15" y1="9" x2="15.01" y2="9"/></svg>'
    ),
    "check_circle": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" '
        'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<circle cx="12" cy="12" r="10"/><polyline points="9 12 11.5 14.5 16 9.5"/></svg>'
    ),
    "info": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/>'
        '<line x1="12" y1="8" x2="12.01" y2="8"/></svg>'
    ),
    "shield": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>'
    ),
    "table_grid": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<rect x="3" y="3" width="18" height="18" rx="2"/>'
        '<line x1="3" y1="9" x2="21" y2="9"/><line x1="9" y1="21" x2="9" y2="9"/></svg>'
    ),
    "chevron_down": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" '
        'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<polyline points="6 9 12 15 18 9"/></svg>'
    ),
    "arrow_right": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" '
        'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<line x1="5" y1="12" x2="19" y2="12"/><polyline points="13 6 19 12 13 18"/></svg>'
    ),
    "calendar": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<rect x="3" y="4" width="18" height="18" rx="2"/><line x1="16" y1="2" x2="16" y2="6"/>'
        '<line x1="8" y1="2" x2="8" y2="6"/><line x1="3" y1="10" x2="21" y2="10"/></svg>'
    ),
    "gender": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<circle cx="10" cy="14" r="5"/><path d="M19 5l-5.4 5.4"/>'
        '<polyline points="15 5 19 5 19 9"/></svg>'
    ),
})


def _svg_data_uri(asset_path: Path) -> str:
    """Return base64 SVG data URI when file exists, else empty string."""
    if not asset_path.is_file():
        return ""
    encoded = base64.b64encode(asset_path.read_bytes()).decode("ascii")
    return f"data:image/svg+xml;base64,{encoded}"


@functools.lru_cache(maxsize=8)
def _load_about_svg_assets_cached(root_resolved: str) -> Dict[str, Any]:
    assets_dir = Path(root_resolved) / "assets"
    expr_uris: Dict[str, str] = {}
    for item in _EXPRESSION_ITEMS:
        expr_uris[item["tone"]] = _svg_data_uri(assets_dir / item["asset"])

    return {
        "hero_light": _svg_data_uri(assets_dir / "agevision_about_hero_light.svg"),
        "hero_dark": _svg_data_uri(assets_dir / "agevision_about_hero_dark.svg"),
        "model_face": _svg_data_uri(assets_dir / "agevision_about_model_face.svg"),
        "training_light": _svg_data_uri(assets_dir / "agevision_about_training_light.svg"),
        "training_dark": _svg_data_uri(assets_dir / "agevision_about_training_dark.svg"),
        "improvements_light": _svg_data_uri(assets_dir / "agevision_about_improvements_light.svg"),
        "improvements_dark": _svg_data_uri(assets_dir / "agevision_about_improvements_dark.svg"),
        "expressions": expr_uris,
    }


def load_about_svg_assets(project_root: Path) -> Dict[str, Any]:
    """Load local About AI vector assets as cached base64 data URIs."""
    return _load_about_svg_assets_cached(str(Path(project_root).resolve()))


def load_about_evaluation_summary(
    project_root: Path,
    acc_rel: str = "experiments/evaluation/acc_eval_20261108_104640/metrics.json",
    grp_rel: str = "experiments/evaluation/group_eval_20261108_124335/metrics.json",
) -> Dict[str, Any]:
    """Read authoritative offline and group benchmark summary values from one JSON source."""
    root = Path(project_root)
    acc_file = root / acc_rel
    grp_file = root / grp_rel

    summary: Dict[str, Any] = {
        "gender_acc": "Not available",
        "age_mae": "Not available",
        "age_cs5": "Not available",
        "clean_n": "3,457",
        "face_det": "Not available",
        "det_n": "3,556",
        "emotion_acc": "Not available",
        "emotion_n": "2,872",
        "group_age_mae": "Not available",
        "group_n": "8,817",
        "detailed_rows": load_evaluation_metrics_data(acc_path=str(acc_file), grp_path=str(grp_file)),
    }

    if acc_file.is_file():
        try:
            acc = json.loads(acc_file.read_text(encoding="utf-8"))
            p1 = acc.get("phase1_offline_validation", {})
            clean = p1.get("clean_validation_excluding_all_cross_leakage_N3457", {})
            if clean:
                summary["clean_n"] = f"{int(clean.get('sample_count', 3457)):,}"
                g_acc = clean.get("gender", {}).get("accuracy_pct")
                age_mae = clean.get("age", {}).get("mae")
                age_cs5 = clean.get("age", {}).get("cs_5yr_pct")
                if g_acc is not None:
                    summary["gender_acc"] = f"{float(g_acc):.2f}%"
                if age_mae is not None:
                    summary["age_mae"] = f"{float(age_mae):.3f}"
                if age_cs5 is not None:
                    summary["age_cs5"] = f"{float(age_cs5):.2f}%"

            det = acc.get("phase2_real_app_paths", {}).get("detector_comparison", {})
            if det:
                summary["det_n"] = f"{int(det.get('sample_count', 3556)):,}"
                yunet_pct = det.get("yunet_detection_rate_pct")
                if yunet_pct is not None:
                    summary["face_det"] = f"{float(yunet_pct):.2f}%"

            em = acc.get("emotion_validation_N2872", {})
            if em and em.get("accuracy_pct") is not None:
                summary["emotion_acc"] = f"{float(em['accuracy_pct']):.2f}%"
        except Exception:
            pass

    if grp_file.is_file():
        try:
            grp = json.loads(grp_file.read_text(encoding="utf-8"))
            ov = grp.get("phase1_synthetic_group_benchmark", {}).get("streamlit_pipeline", {}).get("overall", {})
            if ov:
                if ov.get("total_matched_faces") is not None:
                    summary["group_n"] = f"{int(ov['total_matched_faces']):,}"
                if ov.get("age_mae") is not None:
                    summary["group_age_mae"] = f"{float(ov['age_mae']):.3f}"
        except Exception:
            pass

    return summary


def _section_heading(title: str, anchor_id: str, subtitle: str = "") -> str:
    sub_html = f'<p class="about-sec-subtitle">{html.escape(subtitle)}</p>' if subtitle else ""
    return (
        f'<div id="{html.escape(anchor_id)}" class="section-anchor" tabindex="-1"></div>'
        f'<div class="about-sec-head">'
        f'<div class="about-sec-title-row">'
        f'<span class="about-accent-bar" aria-hidden="true"></span>'
        f'<h2 class="about-sec-title">{html.escape(title)}</h2>'
        f'</div>'
        f'{sub_html}'
        f'</div>'
    )


def _dual_theme_img(
    light_uri: str,
    dark_uri: str,
    css_class: str,
    alt: str = "",
    max_width: int = 320,
) -> str:
    alt_esc = html.escape(alt)
    style_attr = f'style="display:block;width:100%;max-width:{int(max_width)}px;height:auto;object-fit:contain;"'
    parts: List[str] = []
    if light_uri:
        parts.append(f'<img class="{css_class} about-img-light" src="{light_uri}" alt="{alt_esc}" {style_attr} decoding="async"/>')
    if dark_uri:
        parts.append(f'<img class="{css_class} about-img-dark" src="{dark_uri}" alt="{alt_esc}" {style_attr} decoding="async"/>')
    return "".join(parts)


def build_about_page_html(
    *,
    project_root: Path,
    active_model_id: str,
    active_model_info: Dict[str, Any],
    expression_model_info: Dict[str, Any],
    model_display_name: str,
    model_version: str,
    model_input_size: str,
    detector_name: str,
    expr_display_name: str,
    expr_version: str,
    expr_input_size: str,
) -> str:
    """Build complete, theme-synchronized HTML markup for the 10-section About AI dashboard."""
    svgs = load_about_svg_assets(project_root)
    eval_summary = load_about_evaluation_summary(project_root)

    # 1. Hero Banner
    hero_art = _dual_theme_img(svgs["hero_light"], svgs["hero_dark"], "about-hero-img", alt="")
    hero_html = (
        '<div id="about-how-it-works" class="section-anchor" tabindex="-1"></div>'
        '<section class="about-hero-banner" aria-labelledby="about-hero-heading">'
        '<div class="about-hero-copy">'
        '<h1 id="about-hero-heading" class="about-hero-title">'
        'How it <span class="about-hero-accent">Works</span>'
        '</h1>'
        '<p class="about-hero-desc">'
        'A complete overview of the Age &amp; Gender AI system — from input and models to training and evaluation.'
        '</p>'
        '</div>'
        f'<div class="about-hero-art" aria-hidden="true">{hero_art}</div>'
        '</section>'
    )

    # 2. System Overview (4 equal cards)
    overview_cards_spec = [
        ("camera", "Camera Input", "Capture or upload a face image from camera or file."),
        ("sliders", "Image Preprocessing", "Detect and crop each face, then prepare it for model input."),
        (
            "cpu",
            "AI Inference",
            "Use trained models to estimate age, gender, and visible facial expressions through the respective analysis workflows.",
        ),
        ("bar_chart", "Results", "Display the estimated results and available model confidence information."),
    ]
    ov_cards_html = "".join(
        f'<article class="about-overview-card">'
        f'<div class="about-icon-tile">{_ABOUT_ICONS[icon]}</div>'
        f'<h3 class="about-card-h3">{html.escape(title)}</h3>'
        f'<p class="about-card-p">{html.escape(desc)}</p>'
        f'</article>'
        for icon, title, desc in overview_cards_spec
    )
    overview_html = (
        '<section class="about-block">'
        '<div class="about-sec-head">'
        '<div class="about-sec-title-row">'
        '<span class="about-accent-bar" aria-hidden="true"></span>'
        '<h2 class="about-sec-title">System Overview</h2>'
        '</div>'
        '</div>'
        f'<div class="about-overview-grid">{ov_cards_html}</div>'
        '</section>'
    )

    # 3. Workflow Pipeline
    pipeline_steps = [
        ("camera", "Input", "Camera / Image"),
        ("image", "Preprocessing", "Detect & Crop"),
        ("layers", "Model Prediction", "Age, Gender, or Expression"),
        ("monitor", "Results", "Display Output"),
    ]
    pipeline_parts: List[str] = []
    for idx, (icon, title, sub) in enumerate(pipeline_steps):
        if idx > 0:
            pipeline_parts.append(f'<div class="about-pipe-arrow" aria-hidden="true">{_ABOUT_ICONS["arrow_right"]}</div>')
        pipeline_parts.append(
            f'<div class="about-pipe-stage">'
            f'<div class="about-icon-tile about-icon-tile-sm">{_ABOUT_ICONS[icon]}</div>'
            f'<div class="about-pipe-text">'
            f'<div class="about-pipe-title">{html.escape(title)}</div>'
            f'<div class="about-pipe-sub">{html.escape(sub)}</div>'
            f'</div>'
            f'</div>'
        )
    pipeline_html = (
        '<section class="about-block">'
        '<div class="about-sec-head">'
        '<div class="about-sec-title-row">'
        '<span class="about-accent-bar" aria-hidden="true"></span>'
        '<h2 class="about-sec-title">Workflow Pipeline (End-to-End Flow)</h2>'
        '</div>'
        '</div>'
        f'<div class="about-pipeline-box">{"".join(pipeline_parts)}</div>'
        '</section>'
    )

    # 4. Model Section (2-col: spec table + illustrative visual card)
    model_task = str(active_model_info.get("task", "Age and gender estimation"))
    model_arch = str(active_model_info.get("architecture") or "Not documented yet")
    model_range = str(active_model_info.get("input_range", "ImageNet normalized"))
    model_outputs = active_model_info.get("outputs") or ["age estimate", "visual gender classification"]
    model_outputs_str = " · ".join(str(x) for x in model_outputs)
    model_filename = Path(str(active_model_info.get("path", "faceage_dino_fp32.onnx"))).name
    runtime_text = f"Locally in-memory ({model_filename}; ONNX Runtime)" if model_filename.endswith(".onnx") else f"Locally in-memory ({model_filename})"

    if active_model_id == "agevision_onnx":
        perf_badges_html = (
            f'<span class="about-perf-pill">Age MAE: {html.escape(eval_summary["age_mae"])} yrs</span>'
            f'<span class="about-perf-pill">Gender Accuracy: {html.escape(eval_summary["gender_acc"])}</span>'
            f'<span class="about-perf-note">Clean val (N={html.escape(eval_summary["clean_n"])})</span>'
        )
    else:
        perf_badges_html = '<span class="about-perf-note">No matching evaluation file is available for this checkpoint</span>'

    model_rows = [
        ("Model Name", model_display_name),
        ("Version", model_version),
        ("Task", model_task),
        ("Architecture", model_arch),
        ("Face Detector", f"{detector_name} (detection only)"),
        ("Input", f"{model_input_size} ({model_range})"),
        ("Output", model_outputs_str),
        ("Runtime", runtime_text),
    ]
    model_rows_html = "".join(
        f'<div class="about-spec-row">'
        f'<div class="about-spec-key">{html.escape(k)}</div>'
        f'<div class="about-spec-val">{html.escape(v)}</div>'
        f'</div>'
        for k, v in model_rows
    ) + (
        f'<div class="about-spec-row about-spec-row-perf">'
        f'<div class="about-spec-key">Performance</div>'
        f'<div class="about-spec-val about-perf-wrap">{perf_badges_html}</div>'
        f'</div>'
    )
    model_face_img = (
        f'<img class="about-model-face-img" width="162" height="162" style="display:block;width:100%;max-width:162px;height:auto;" src="{svgs["model_face"]}" alt="" aria-hidden="true" decoding="async"/>'
        if svgs["model_face"]
        else ""
    )
    model_html = (
        '<section class="about-block">'
        + _section_heading(
            "Model",
            "about-model",
            "Technical specification and runtime details for the active age and gender estimation model.",
        )
        + '<div class="about-two-col about-two-col-model">'
        f'<div class="about-card about-spec-card">{model_rows_html}</div>'
        '<div class="about-card about-model-preview-card">'
        f'<div class="about-model-face-wrap">{model_face_img}</div>'
        '<div class="about-model-examples">'
        '<div class="about-example-tag">Illustrative example output</div>'
        f'<div class="about-example-pill"><span class="about-ex-icon">{_ABOUT_ICONS["calendar"]}</span><span>Age: <strong>24</strong></span></div>'
        f'<div class="about-example-pill"><span class="about-ex-icon">{_ABOUT_ICONS["gender"]}</span><span>Gender: <strong>Male</strong></span></div>'
        '</div>'
        '</div>'
        '</div>'
        '</section>'
    )

    # 5. Expression Model Section (2-col: spec table + interactive 7-class gallery + notice below)
    expr_task = str(expression_model_info.get("task", "Facial expression classification"))
    expr_classes = expression_model_info.get("class_order") or ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]
    expr_classes_str = ", ".join(str(c) for c in expr_classes)
    expr_range = str(expression_model_info.get("input_range", "[0, 1]"))
    expr_file = Path(str(expression_model_info.get("path", "emotion_model.keras"))).name

    expr_rows = [
        ("Model Name", expr_display_name),
        ("Version", expr_version),
        ("Task", expr_task),
        ("Architecture", "Not documented in model registry"),
        ("Input", f"{expr_input_size} ({expr_range})"),
        ("Output Classes", f"7 ({expr_classes_str})"),
        ("High-Accuracy Mode", "Averages augmented views across camera snapshots and uploads"),
        ("Runtime", f"Locally in-memory ({expr_file})"),
    ]
    expr_rows_html = "".join(
        f'<div class="about-spec-row">'
        f'<div class="about-spec-key">{html.escape(k)}</div>'
        f'<div class="about-spec-val">{html.escape(v)}</div>'
        f'</div>'
        for k, v in expr_rows
    ) + (
        '<div class="about-spec-row about-spec-row-perf">'
        '<div class="about-spec-key">Performance</div>'
        '<div class="about-spec-val about-perf-wrap">'
        f'<span class="about-perf-pill">Top-1 Accuracy: {html.escape(eval_summary["emotion_acc"])}</span>'
        f'<span class="about-perf-pill">Classes: 7</span>'
        f'<span class="about-perf-note">FER-2013 val (N={html.escape(eval_summary["emotion_n"])})</span>'
        '</div>'
        '</div>'
    )

    def _expr_card_html(item: Dict[str, str]) -> str:
        tone = item["tone"]
        uri = svgs["expressions"].get(tone, "")
        img_tag = f'<img class="about-expr-svg" width="78" height="78" style="display:block;width:100%;max-width:78px;height:auto;" src="{uri}" alt="{html.escape(item["name"])}" decoding="async"/>' if uri else ""
        return (
            f'<div class="about-expr-tile">'
            f'<div class="about-expr-avatar">{img_tag}</div>'
            f'<span class="about-expr-pill tone-{html.escape(tone)}">{html.escape(item["name"])}</span>'
            f'</div>'
        )

    page1_cards = "".join(_expr_card_html(it) for it in _EXPRESSION_ITEMS[:4])
    page2_cards = "".join(_expr_card_html(it) for it in _EXPRESSION_ITEMS[4:])
    expr_gallery_html = (
        '<div class="about-card about-expr-gallery-card">'
        '<div class="about-expr-gallery-head">'
        '<span class="about-expr-caption">Classes 1–4 of 7</span>'
        '<div class="about-expr-arrows">'
        '<a href="#expr-prev" role="button" tabindex="0" class="expr-arrow-btn expr-prev" aria-label="Previous expressions">‹</a>'
        '<a href="#expr-next" role="button" tabindex="0" class="expr-arrow-btn expr-next" aria-label="Next expressions">›</a>'
        '</div>'
        '</div>'
        '<div class="about-expr-pages">'
        f'<div class="about-expr-grid expr-page-panel expr-panel-0 expr-panel-active">{page1_cards}</div>'
        f'<div class="about-expr-grid about-expr-grid-3 expr-page-panel expr-panel-1">{page2_cards}</div>'
        '</div>'
        '<div class="about-expr-dots" role="tablist" aria-label="Expression pages">'
        '<a href="#expr-page-0" role="tab" tabindex="0" class="expr-dot-btn expr-dot-0 active" aria-selected="true" aria-label="Show Happy, Neutral, Sad, Angry"></a>'
        '<a href="#expr-page-1" role="tab" tabindex="0" class="expr-dot-btn expr-dot-1" aria-selected="false" aria-label="Show Surprise, Fear, Disgust"></a>'
        '</div>'
        '</div>'
    )

    expr_notice_html = (
        '<div class="about-notice-banner">'
        f'<span class="about-notice-badge" aria-hidden="true">{_ABOUT_ICONS["info"]}</span>'
        '<p class="about-notice-copy">'
        'Emotion is a visual expression estimate, not a diagnosis. Expression recognition is substantially less reliable than age/gender models; disgust and fear are especially difficult classes.'
        '</p>'
        '</div>'
    )

    expression_html = (
        '<section class="about-block">'
        + _section_heading("Expression Model", "about-expression-model", "Estimates seven visible facial expressions.")
        + '<div class="about-two-col about-two-col-model">'
        f'<div class="about-card about-spec-card">{expr_rows_html}</div>'
        f'{expr_gallery_html}'
        '</div>'
        f'{expr_notice_html}'
        '</section>'
    )

    # 6. Dataset & Training Section (2-col: verified facts + missing docs vs diagram)
    dataset_verified_items = [
        ("GRA_Net Compact:", "Documented as trained on the UTKFace dataset for age and gender classification."),
        ("YuNet Face Detector:", "Pretrained OpenCV Zoo face detection model (2023-mar checkpoint)."),
        (
            "Preprocessing Pipeline:",
            "OpenCV YuNet with 5-point landmark geometry and score thresholding (Haar cascade fallback); crops normalized to 224 × 224 RGB ImageNet for AgeVision AI and 48 × 48 grayscale [0, 1] for Expression Model v1.",
        ),
        (
            "Production Release & Runtime:",
            "Production models are used as released and are not retrained inside this application. All inference runs locally in-memory.",
        ),
    ]
    dataset_missing_items = [
        ("AgeVision AI (faceage_dino_fp32.onnx):", "Training dataset provenance & training scripts are Not documented yet in repository metadata."),
        ("Expression Model v1 (emotion_model.keras):", "Evaluated on FER-2013 canonical validation benchmark; training logs & source datasets are Not documented yet."),
        ("Empirical Group Photo Benchmark:", "Real ground-truth group bounding boxes are Not documented yet (evaluated using 1,500 synthetic composites across group sizes K=2..10)."),
    ]
    ds_verified_html = "".join(
        f'<li class="about-fact-item">'
        f'<span class="about-fact-icon about-fact-ok" aria-hidden="true">{_ABOUT_ICONS["check_circle"]}</span>'
        f'<span><strong>{html.escape(lead)}</strong> {html.escape(body)}</span>'
        f'</li>'
        for lead, body in dataset_verified_items
    )
    ds_missing_html = "".join(
        f'<li class="about-fact-item about-fact-item-muted">'
        f'<span class="about-fact-icon about-fact-info" aria-hidden="true">{_ABOUT_ICONS["info"]}</span>'
        f'<span><strong>{html.escape(lead)}</strong> {html.escape(body)}</span>'
        f'</li>'
        for lead, body in dataset_missing_items
    )
    training_img = _dual_theme_img(svgs["training_light"], svgs["training_dark"], "about-training-img", alt="", max_width=360)

    dataset_html = (
        '<section class="about-block">'
        + _section_heading(
            "Dataset & Training",
            "about-dataset-training",
            "Training sources, preprocessing pipelines, and deployment parameters documented in project metadata.",
        )
        + '<div class="about-two-col about-two-col-dataset">'
        '<div class="about-card about-facts-card">'
        f'<ul class="about-fact-list">{ds_verified_html}</ul>'
        '<details class="about-missing-details">'
        '<summary class="about-missing-summary">'
        f'<span class="about-fact-icon about-fact-info" aria-hidden="true">{_ABOUT_ICONS["info"]}</span>'
        '<span class="about-missing-title">Missing Documentation Items (Not documented yet)</span>'
        f'<span class="about-missing-chevron" aria-hidden="true">{_ABOUT_ICONS["chevron_down"]}</span>'
        '</summary>'
        f'<ul class="about-fact-list about-missing-list">{ds_missing_html}</ul>'
        '</details>'
        '</div>'
        '<div class="about-card about-diagram-card">'
        f'<div class="about-diagram-media" aria-hidden="true">{training_img}</div>'
        '<p class="about-diagram-caption">Conceptual model-development workflow (deployment uses pre-released checkpoints)</p>'
        '</div>'
        '</div>'
        '</section>'
    )

    # 7. Evaluation & Performance (6 metric cards) + 8. Detailed Evaluation Results (collapsible table)
    metric_cards_spec = [
        ("users", "Gender Accuracy", eval_summary["gender_acc"], f"Clean validation (N={eval_summary['clean_n']})"),
        ("trending_up", "Age MAE", eval_summary["age_mae"], "Years · Clean validation"),
        ("target", "Age Within 5 Years", eval_summary["age_cs5"], "Clean validation"),
        ("scan_face", "Face Detection", eval_summary["face_det"], "YuNet detection rate"),
        ("smile", "Emotion Accuracy", eval_summary["emotion_acc"], f"FER-2013 validation (N={eval_summary['emotion_n']})"),
        ("users", "Group Age MAE", eval_summary["group_age_mae"], f"Years · Group benchmark ({eval_summary['group_n']} faces)"),
    ]
    eval_cards_html = "".join(
        f'<article class="about-metric-card">'
        f'<div class="about-metric-top">'
        f'<div class="about-icon-tile about-icon-tile-sm">{_ABOUT_ICONS[icon]}</div>'
        f'<div class="about-metric-label">{html.escape(label)}</div>'
        f'</div>'
        f'<div class="about-metric-val">{html.escape(val)}</div>'
        f'<div class="about-metric-sub">{html.escape(sub)}</div>'
        f'</article>'
        for icon, label, val, sub in metric_cards_spec
    )

    raw_table_html = render_evaluation_table(eval_summary["detailed_rows"])
    # Wrap table region with accessible region landmark for keyboard horizontal scroll
    table_region_html = raw_table_html.replace(
        '<div class="eval-table-wrap">',
        '<div class="eval-table-wrap" tabindex="0" role="region" aria-label="Detailed benchmark results table">',
    )

    detailed_expander_html = (
        '<details class="about-eval-details">'
        '<summary class="about-eval-summary">'
        f'<div class="about-icon-tile">{_ABOUT_ICONS["table_grid"]}</div>'
        '<div class="about-eval-sum-text">'
        '<div class="about-eval-sum-title">Detailed Evaluation Results</div>'
        '<div class="about-eval-sum-sub">Complete benchmark table with evaluation IDs, dates, datasets, sample sizes, metrics, and results.</div>'
        '</div>'
        f'<span class="about-eval-chevron" aria-hidden="true">{_ABOUT_ICONS["chevron_down"]}</span>'
        '</summary>'
        f'<div class="about-eval-body">{table_region_html}</div>'
        '</details>'
    )

    eval_notice_html = (
        '<div class="about-notice-banner">'
        f'<span class="about-notice-badge" aria-hidden="true">{_ABOUT_ICONS["info"]}</span>'
        '<p class="about-notice-copy">'
        'Confidence values come from model outputs and are not independently calibrated. Evaluation benchmarks reflect controlled test splits and synthetic composite evaluations.'
        '</p>'
        '</div>'
    )

    evaluation_html = (
        '<section class="about-block">'
        + _section_heading(
            "Evaluation & Performance",
            "about-evaluation",
            "Model performance across documented validation benchmarks.",
        )
        + f'<div class="about-metric-grid">{eval_cards_html}</div>'
        + detailed_expander_html
        + eval_notice_html
        + '</section>'
    )

    # 9. Improvements Section (2-col: future possibilities without invented completed features/ethnicity)
    improvements_items = [
        "Use larger and more diverse datasets to improve generalization.",
        "Evaluate more advanced model architectures.",
        "Improve real-time processing performance and reduce inference latency.",
        "Improve robustness under challenging lighting, viewing angles, and partial face occlusion.",
        "Explore web or mobile deployment for broader accessibility.",
        "Improve training provenance documentation and real-world evaluation coverage.",
    ]
    imp_list_html = "".join(
        f'<li class="about-fact-item">'
        f'<span class="about-fact-icon about-fact-ok" aria-hidden="true">{_ABOUT_ICONS["check_circle"]}</span>'
        f'<span>{html.escape(text)}</span>'
        f'</li>'
        for text in improvements_items
    )
    imp_img = _dual_theme_img(svgs["improvements_light"], svgs["improvements_dark"], "about-imp-img", alt="", max_width=300)

    improvements_html = (
        '<section class="about-block">'
        + _section_heading(
            "Improvements",
            "about-improvements",
            "Possible future enhancements to make the system more robust and accurate.",
        )
        + '<div class="about-two-col about-two-col-imp">'
        f'<div class="about-card about-facts-card"><ul class="about-fact-list">{imp_list_html}</ul></div>'
        f'<div class="about-card about-diagram-card" aria-hidden="true">{imp_img}</div>'
        '</div>'
        '</section>'
    )

    # 10. Responsible AI Section (preserved content in compact styled card) + Back to Top
    responsible_items = [
        "Results are visual estimates and can be wrong; they are not facts about a person.",
        "Only analyze images of people who have given permission.",
        "Age, gender and expression estimates can be less reliable with poor lighting, extreme angles, occlusion, very young or very old faces, and small faces in group photos.",
        "Gender output reflects visual appearance and may not match a person's identity.",
        "Emotion output describes a visible expression, not a feeling or a diagnosis.",
        "Do not use the results for decisions about people (employment, credit, housing, law enforcement or surveillance).",
        "Images and camera frames are processed in memory on this machine and are not saved; no account details or tokens are sent anywhere.",
    ]
    resp_list_html = "".join(
        f'<li class="about-fact-item">'
        f'<span class="about-fact-icon about-fact-ok" aria-hidden="true">{_ABOUT_ICONS["shield"]}</span>'
        f'<span>{html.escape(text)}</span>'
        f'</li>'
        for text in responsible_items
    )
    responsible_html = (
        '<section class="about-block">'
        + _section_heading(
            "Responsible AI",
            "about-responsible-ai",
            "Guidelines, ethical considerations, and operational boundaries for visual biometric inference.",
        )
        + f'<div class="about-card about-responsible-card"><ul class="about-fact-list">{resp_list_html}</ul></div>'
        '</section>'
    )

    back_to_top_html = (
        '<div class="back-to-top-wrap">'
        '<a href="#about-how-it-works" class="back-to-top-link" data-anchor="about-how-it-works">↑ Back to top</a>'
        '</div>'
    )

    full_html = (
        '<div class="about-dashboard-root">'
        + hero_html
        + overview_html
        + pipeline_html
        + model_html
        + expression_html
        + dataset_html
        + evaluation_html
        + improvements_html
        + responsible_html
        + back_to_top_html
        + '</div>'
    )
    return clean_html_string(full_html)
