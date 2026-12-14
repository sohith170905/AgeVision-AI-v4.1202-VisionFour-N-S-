"""Settings page UI builders, wave vectors, and structured markup helpers."""

from __future__ import annotations

import base64
import html
from pathlib import Path
from typing import Any


_SETTINGS_ICONS: dict[str, str] = {
    "history": (
        '<svg width="19" height="19" style="width:19px;height:19px;flex-shrink:0;display:block;" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"/>'
        '<path d="M3 3v5h5"/><path d="M12 7v5l4 2"/></svg>'
    ),
    "smile": (
        '<svg width="19" height="19" style="width:19px;height:19px;flex-shrink:0;display:block;" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<circle cx="12" cy="12" r="10"/><path d="M8 14s1.5 2 4 2 4-2 4-2"/>'
        '<line x1="9" y1="9" x2="9.01" y2="9"/><line x1="15" y1="9" x2="15.01" y2="9"/></svg>'
    ),
    "gauge": (
        '<svg width="19" height="19" style="width:19px;height:19px;flex-shrink:0;display:block;" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<path d="M12 14l4-4"/><path d="M3.34 19a10 10 0 1 1 17.32 0"/></svg>'
    ),
    "sliders": (
        '<svg width="19" height="19" style="width:19px;height:19px;flex-shrink:0;display:block;" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<line x1="4" y1="21" x2="4" y2="14"/><line x1="4" y1="10" x2="4" y2="3"/>'
        '<line x1="12" y1="21" x2="12" y2="12"/><line x1="12" y1="8" x2="12" y2="3"/>'
        '<line x1="20" y1="21" x2="20" y2="16"/><line x1="20" y1="12" x2="20" y2="3"/>'
        '<line x1="1" y1="14" x2="7" y2="14"/><line x1="9" y1="8" x2="15" y2="8"/>'
        '<line x1="17" y1="16" x2="23" y2="16"/></svg>'
    ),
    "shield": (
        '<svg width="19" height="19" style="width:19px;height:19px;flex-shrink:0;display:block;" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>'
    ),
    "cpu": (
        '<svg width="19" height="19" style="width:19px;height:19px;flex-shrink:0;display:block;" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<rect x="4" y="4" width="16" height="16" rx="2"/>'
        '<rect x="9" y="9" width="6" height="6"/><line x1="9" y1="1" x2="9" y2="4"/>'
        '<line x1="15" y1="1" x2="15" y2="4"/><line x1="9" y1="20" x2="9" y2="23"/>'
        '<line x1="15" y1="20" x2="15" y2="23"/><line x1="20" y1="9" x2="23" y2="9"/>'
        '<line x1="20" y1="14" x2="23" y2="14"/><line x1="1" y1="9" x2="4" y2="9"/>'
        '<line x1="1" y1="14" x2="4" y2="14"/></svg>'
    ),
}


def _svg_bytes_to_data_uri(svg_markup: str) -> str:
    encoded = base64.b64encode(svg_markup.encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{encoded}"


def _file_svg_data_uri(asset_path: Path) -> str:
    if not asset_path.is_file():
        return ""
    encoded = base64.b64encode(asset_path.read_bytes()).decode("ascii")
    return f"data:image/svg+xml;base64,{encoded}"


def build_settings_wave_data_uris() -> dict[str, str]:
    """Generate continuous seam-free decorative SVG wave layers for Settings."""
    dark_waves = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1600 1200" preserveAspectRatio="none" aria-hidden="true">
  <defs>
    <radialGradient id="sgTopD" cx="88%" cy="7%" r="36%">
      <stop offset="0%" stop-color="#4A2B80" stop-opacity="0.46"/>
      <stop offset="52%" stop-color="#39225D" stop-opacity="0.24"/>
      <stop offset="100%" stop-color="#181425" stop-opacity="0"/>
    </radialGradient>
    <radialGradient id="sgMidD" cx="92%" cy="54%" r="38%">
      <stop offset="0%" stop-color="#39225D" stop-opacity="0.34"/>
      <stop offset="56%" stop-color="#291A47" stop-opacity="0.16"/>
      <stop offset="100%" stop-color="#181425" stop-opacity="0"/>
    </radialGradient>
    <radialGradient id="sgBotRD" cx="84%" cy="91%" r="40%">
      <stop offset="0%" stop-color="#4A2B80" stop-opacity="0.44"/>
      <stop offset="54%" stop-color="#39225D" stop-opacity="0.22"/>
      <stop offset="100%" stop-color="#181425" stop-opacity="0"/>
    </radialGradient>
    <radialGradient id="sgBotLD" cx="14%" cy="86%" r="30%">
      <stop offset="0%" stop-color="#39225D" stop-opacity="0.24"/>
      <stop offset="100%" stop-color="#181425" stop-opacity="0"/>
    </radialGradient>
    <linearGradient id="swTopD" x1="35%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#271A44" stop-opacity="0.24"/>
      <stop offset="58%" stop-color="#39225D" stop-opacity="0.58"/>
      <stop offset="100%" stop-color="#4C2D84" stop-opacity="0.44"/>
    </linearGradient>
    <linearGradient id="swRibbonD" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#39225D" stop-opacity="0"/>
      <stop offset="45%" stop-color="#9560E8" stop-opacity="0.24"/>
      <stop offset="100%" stop-color="#5B339D" stop-opacity="0.34"/>
    </linearGradient>
    <linearGradient id="swBotD" x1="25%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#22173B" stop-opacity="0.16"/>
      <stop offset="55%" stop-color="#39225D" stop-opacity="0.54"/>
      <stop offset="100%" stop-color="#492B7F" stop-opacity="0.38"/>
    </linearGradient>
  </defs>
  <rect width="1600" height="1200" fill="url(#sgTopD)"/>
  <rect width="1600" height="1200" fill="url(#sgMidD)"/>
  <rect width="1600" height="1200" fill="url(#sgBotRD)"/>
  <rect width="1600" height="1200" fill="url(#sgBotLD)"/>
  <path d="M 880 0 C 1055 78, 1215 162, 1390 158 C 1495 156, 1555 118, 1600 84 L 1600 0 Z" fill="url(#swTopD)" opacity="0.72"/>
  <path d="M 865 0 C 1045 84, 1210 172, 1390 168 C 1495 166, 1555 126, 1600 92" fill="none" stroke="url(#swRibbonD)" stroke-width="2"/>
  <path d="M 1080 390 C 1275 450, 1445 505, 1600 470 L 1600 680 C 1425 655, 1245 565, 1080 390 Z" fill="#39225D" opacity="0.20"/>
  <path d="M 520 1200 C 745 1110, 960 1005, 1215 960 C 1385 930, 1500 885, 1600 830 L 1600 1200 Z" fill="url(#swBotD)" opacity="0.68"/>
  <path d="M 790 1200 C 985 1142, 1185 1072, 1395 1020 C 1495 995, 1560 965, 1600 940 L 1600 1200 Z" fill="url(#swBotD)" opacity="0.54"/>
  <path d="M 510 1196 C 740 1106, 955 1002, 1215 958 C 1385 928, 1500 882, 1600 828" fill="none" stroke="url(#swRibbonD)" stroke-width="1.8"/>
</svg>"""

    light_waves = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1600 1200" preserveAspectRatio="none" aria-hidden="true">
  <defs>
    <radialGradient id="sgTopL" cx="88%" cy="7%" r="38%">
      <stop offset="0%" stop-color="#E6D8FA" stop-opacity="0.86"/>
      <stop offset="56%" stop-color="#EFE6FE" stop-opacity="0.38"/>
      <stop offset="100%" stop-color="#F7F4FD" stop-opacity="0"/>
    </radialGradient>
    <radialGradient id="sgMidL" cx="92%" cy="54%" r="38%">
      <stop offset="0%" stop-color="#E6D8FA" stop-opacity="0.64"/>
      <stop offset="60%" stop-color="#F1E9FE" stop-opacity="0.26"/>
      <stop offset="100%" stop-color="#F7F4FD" stop-opacity="0"/>
    </radialGradient>
    <radialGradient id="sgBotRL" cx="84%" cy="91%" r="40%">
      <stop offset="0%" stop-color="#DFD2F7" stop-opacity="0.82"/>
      <stop offset="56%" stop-color="#EDE3FD" stop-opacity="0.38"/>
      <stop offset="100%" stop-color="#F7F4FD" stop-opacity="0"/>
    </radialGradient>
    <radialGradient id="sgBotLL" cx="14%" cy="86%" r="30%">
      <stop offset="0%" stop-color="#E6D8FA" stop-opacity="0.54"/>
      <stop offset="100%" stop-color="#F7F4FD" stop-opacity="0"/>
    </radialGradient>
    <linearGradient id="swTopL" x1="35%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#EFE7FE" stop-opacity="0.48"/>
      <stop offset="60%" stop-color="#E6D8FA" stop-opacity="0.78"/>
      <stop offset="100%" stop-color="#D9C5FA" stop-opacity="0.72"/>
    </linearGradient>
    <linearGradient id="swRibbonL" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#DFD2F7" stop-opacity="0"/>
      <stop offset="50%" stop-color="#B996FB" stop-opacity="0.34"/>
      <stop offset="100%" stop-color="#9560E8" stop-opacity="0.24"/>
    </linearGradient>
    <linearGradient id="swBotL" x1="25%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#F1EAFF" stop-opacity="0.36"/>
      <stop offset="58%" stop-color="#E6D8FA" stop-opacity="0.76"/>
      <stop offset="100%" stop-color="#D7C3FC" stop-opacity="0.74"/>
    </linearGradient>
  </defs>
  <rect width="1600" height="1200" fill="url(#sgTopL)"/>
  <rect width="1600" height="1200" fill="url(#sgMidL)"/>
  <rect width="1600" height="1200" fill="url(#sgBotRL)"/>
  <rect width="1600" height="1200" fill="url(#sgBotLL)"/>
  <path d="M 880 0 C 1055 78, 1215 162, 1390 158 C 1495 156, 1555 118, 1600 84 L 1600 0 Z" fill="url(#swTopL)" opacity="0.78"/>
  <path d="M 865 0 C 1045 84, 1210 172, 1390 168 C 1495 166, 1555 126, 1600 92" fill="none" stroke="url(#swRibbonL)" stroke-width="2"/>
  <path d="M 1080 390 C 1275 450, 1445 505, 1600 470 L 1600 680 C 1425 655, 1245 565, 1080 390 Z" fill="#E6D8FA" opacity="0.46"/>
  <path d="M 520 1200 C 745 1110, 960 1005, 1215 960 C 1385 930, 1500 885, 1600 830 L 1600 1200 Z" fill="url(#swBotL)" opacity="0.80"/>
  <path d="M 790 1200 C 985 1142, 1185 1072, 1395 1020 C 1495 995, 1560 965, 1600 940 L 1600 1200 Z" fill="url(#swBotL)" opacity="0.62"/>
  <path d="M 510 1196 C 740 1106, 955 1002, 1215 958 C 1385 928, 1500 882, 1600 828" fill="none" stroke="url(#swRibbonL)" stroke-width="1.6"/>
</svg>"""

    light_theme_preview = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 360 104" preserveAspectRatio="none" aria-hidden="true">
  <rect width="360" height="104" rx="10" fill="#F7F4FD"/>
  <rect x="0" y="0" width="76" height="104" fill="#FFFFFF"/>
  <line x1="76" y1="0" x2="76" y2="104" stroke="#E6D8FA" stroke-width="1.2"/>
  <rect x="12" y="14" width="16" height="16" rx="5" fill="#7735E8"/>
  <rect x="33" y="17" width="32" height="5" rx="2.5" fill="#191331" opacity="0.78"/>
  <rect x="33" y="25" width="22" height="4" rx="2" fill="#746B88" opacity="0.55"/>
  <rect x="12" y="42" width="52" height="12" rx="4" fill="#EEE5FC"/>
  <rect x="18" y="46.5" width="28" height="3" rx="1.5" fill="#7735E8"/>
  <rect x="12" y="60" width="44" height="6" rx="3" fill="#DFD2F7" opacity="0.75"/>
  <rect x="12" y="72" width="40" height="6" rx="3" fill="#DFD2F7" opacity="0.60"/>
  <rect x="92" y="14" width="252" height="22" rx="7" fill="#FFFFFF" stroke="#DFD2F7" stroke-width="1"/>
  <rect x="102" y="22" width="66" height="6" rx="3" fill="#191331" opacity="0.82"/>
  <rect x="302" y="20" width="32" height="10" rx="5" fill="#7735E8"/>
  <rect x="92" y="44" width="121" height="46" rx="8" fill="#FFFFFF" stroke="#DFD2F7" stroke-width="1"/>
  <rect x="102" y="54" width="48" height="5" rx="2.5" fill="#7735E8" opacity="0.85"/>
  <rect x="102" y="65" width="90" height="4" rx="2" fill="#DFD2F7"/>
  <rect x="102" y="74" width="72" height="4" rx="2" fill="#E9DFF9"/>
  <rect x="223" y="44" width="121" height="46" rx="8" fill="#FFFFFF" stroke="#DFD2F7" stroke-width="1"/>
  <rect x="233" y="54" width="56" height="5" rx="2.5" fill="#191331" opacity="0.72"/>
  <rect x="233" y="65" width="84" height="4" rx="2" fill="#DFD2F7"/>
  <rect x="233" y="74" width="64" height="4" rx="2" fill="#E9DFF9"/>
</svg>"""

    dark_theme_preview = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 360 104" preserveAspectRatio="none" aria-hidden="true">
  <rect width="360" height="104" rx="10" fill="#181425"/>
  <rect x="0" y="0" width="76" height="104" fill="#13111D"/>
  <line x1="76" y1="0" x2="76" y2="104" stroke="#39225D" stroke-width="1.2"/>
  <rect x="12" y="14" width="16" height="16" rx="5" fill="#9560E8"/>
  <rect x="33" y="17" width="32" height="5" rx="2.5" fill="#F5F0FF" opacity="0.88"/>
  <rect x="33" y="25" width="22" height="4" rx="2" fill="#A99DBD" opacity="0.60"/>
  <rect x="12" y="42" width="52" height="12" rx="4" fill="#39225D"/>
  <rect x="18" y="46.5" width="28" height="3" rx="1.5" fill="#DFC7FE"/>
  <rect x="12" y="60" width="44" height="6" rx="3" fill="#2D2344"/>
  <rect x="12" y="72" width="40" height="6" rx="3" fill="#271E3B"/>
  <rect x="92" y="14" width="252" height="22" rx="7" fill="#1B1628" stroke="#443258" stroke-width="1"/>
  <rect x="102" y="22" width="66" height="6" rx="3" fill="#F5F0FF" opacity="0.88"/>
  <rect x="302" y="20" width="32" height="10" rx="5" fill="#9560E8"/>
  <rect x="92" y="44" width="121" height="46" rx="8" fill="#1B1628" stroke="#443258" stroke-width="1"/>
  <rect x="102" y="54" width="48" height="5" rx="2.5" fill="#B18AF4"/>
  <rect x="102" y="65" width="90" height="4" rx="2" fill="#39284F"/>
  <rect x="102" y="74" width="72" height="4" rx="2" fill="#2B1F40"/>
  <rect x="223" y="44" width="121" height="46" rx="8" fill="#1B1628" stroke="#443258" stroke-width="1"/>
  <rect x="233" y="54" width="56" height="5" rx="2.5" fill="#F5F0FF" opacity="0.78"/>
  <rect x="233" y="65" width="84" height="4" rx="2" fill="#39284F"/>
  <rect x="233" y="74" width="64" height="4" rx="2" fill="#2B1F40"/>
</svg>"""

    return {
        "waves_dark": _svg_bytes_to_data_uri(dark_waves),
        "waves_light": _svg_bytes_to_data_uri(light_waves),
        "preview_light": _svg_bytes_to_data_uri(light_theme_preview),
        "preview_dark": _svg_bytes_to_data_uri(dark_theme_preview),
    }


def _status_tone(status_text: str) -> str:
    low = (status_text or "").strip().lower()
    if low == "ready":
        return "ready"
    if low == "not tested":
        return "neutral"
    return "warn"


def build_settings_hero_html(
    *,
    current_theme: str,
    keep_history: bool,
    overall_status: str,
) -> str:
    """Build compact top banner matching About AI hero visual proportions."""
    tone = _status_tone(overall_status)
    history_label = "Session History: On" if keep_history else "Session History: Off"
    hero_art = """<svg width="162" height="101" style="width:min(100%,162px);max-width:162px;height:auto;display:block;flex-shrink:0;" viewBox="0 0 180 112" fill="none" xmlns="http://www.w3.org/2000/svg" class="settings-hero-svg" aria-hidden="true">
  <defs>
    <linearGradient id="shCard" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#9560E8" stop-opacity="0.22"/>
      <stop offset="100%" stop-color="#39225D" stop-opacity="0.45"/>
    </linearGradient>
    <linearGradient id="shAccent" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#A87CF0"/>
      <stop offset="100%" stop-color="#7735E8"/>
    </linearGradient>
  </defs>
  <rect x="14" y="10" width="152" height="92" rx="16" fill="url(#shCard)" stroke="#7735E8" stroke-opacity="0.38" stroke-width="1.5"/>
  <rect x="28" y="26" width="66" height="8" rx="4" fill="#B18AF4" fill-opacity="0.38"/>
  <circle cx="80" cy="30" r="6" fill="url(#shAccent)"/>
  <rect x="28" y="48" width="66" height="8" rx="4" fill="#B18AF4" fill-opacity="0.24"/>
  <circle cx="48" cy="52" r="6" fill="url(#shAccent)"/>
  <rect x="28" y="70" width="66" height="8" rx="4" fill="#B18AF4" fill-opacity="0.24"/>
  <circle cx="72" cy="74" r="6" fill="url(#shAccent)"/>
  <rect x="112" y="28" width="40" height="52" rx="12" fill="#7735E8" fill-opacity="0.18" stroke="#9560E8" stroke-opacity="0.45" stroke-width="1.4"/>
  <path d="M132 40 L144 45 V53 C144 61 138.8 67.2 132 70 C125.2 67.2 120 61 120 53 V45 L132 40 Z" fill="url(#shAccent)" fill-opacity="0.88"/>
  <path d="M127.5 54 L130.8 57.3 L137.2 50.8" stroke="#FFFFFF" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
</svg>"""
    return (
        '<div class="settings-hero-banner">'
        '<span class="av-settings-page-anchor" hidden></span>'
        '<div class="settings-hero-copy">'
        '<h1 class="settings-title">Settings</h1>'
        '<p class="settings-subtitle">Your theme stays active while you move between pages.</p>'
        '<div class="settings-hero-pills">'
        f'<span class="settings-hero-pill">Theme: {html.escape(current_theme)}</span>'
        f'<span class="settings-hero-pill">{html.escape(history_label)}</span>'
        f'<span class="settings-hero-pill settings-hero-pill--{tone}">Runtime: {html.escape(overall_status)}</span>'
        '</div>'
        '</div>'
        f'<div class="settings-hero-art" aria-hidden="true">{hero_art}</div>'
        '</div>'
    )


def build_settings_section_header_html(anchor_id: str, title: str, subtitle: str) -> str:
    """Build About-AI-aligned vertical accent bar section header."""
    return (
        f'<div id="{html.escape(anchor_id, quote=True)}" class="section-anchor settings-anchor" tabindex="-1"></div>'
        '<div class="settings-sec-head">'
        '<div class="settings-sec-title-row">'
        '<span class="settings-accent-bar" aria-hidden="true"></span>'
        f'<h2 class="settings-sec-title">{html.escape(title)}</h2>'
        '</div>'
        f'<p class="settings-sec-subtitle">{html.escape(subtitle)}</p>'
        '</div>'
    )


def build_privacy_row_html(icon_name: str, title: str, desc: str) -> str:
    """Build structured Privacy preference row label with semantic purple icon tile."""
    icon_svg = _SETTINGS_ICONS.get(icon_name, _SETTINGS_ICONS["shield"])
    return (
        '<div class="settings-privacy-item">'
        f'<div class="settings-icon-tile" aria-hidden="true">{icon_svg}</div>'
        '<div class="settings-row-text">'
        f'<div class="settings-row-title">{html.escape(title)}</div>'
        f'<div class="settings-row-desc">{html.escape(desc)}</div>'
        '</div>'
        '</div>'
    )


def build_model_runtime_summary_html(
    *,
    project_root: Path,
    model_name: str,
    model_version: str,
    input_range: str,
    overall_status: str,
    models_map: dict[str, Any],
) -> str:
    """Build right-column dynamic Active Runtime card modeled after About AI's Model preview card."""
    face_uri = _file_svg_data_uri(Path(project_root) / "assets" / "agevision_about_model_face.svg")
    face_markup = (
        f'<img class="settings-runtime-face-img" width="70" height="70" style="width:min(100%,70px);height:min(100%,70px);max-width:70px;max-height:70px;object-fit:contain;display:block;" src="{face_uri}" alt="" aria-hidden="true">'
        if face_uri
        else f'<div class="settings-icon-tile" aria-hidden="true">{_SETTINGS_ICONS["cpu"]}</div>'
    )

    tone = _status_tone(overall_status)
    total_modules = len(models_map)
    ready_modules = sum(1 for row in models_map.values() if row.get("status") == "Ready")
    modules_label = f"{ready_modules}/{total_modules} loaded" if total_modules else "No modules"

    if overall_status == "Ready":
        runtime_note = "Core local inference runtimes are loaded and verified ready in memory."
    elif overall_status == "Not tested":
        runtime_note = "Weights present on disk. Click Run Model Diagnostics to verify forward execution."
    else:
        runtime_note = f"Runtime requires attention ({overall_status}). Inspect Developer Diagnostics for details."

    ver_pill = (
        f'<span class="settings-version-pill">{html.escape(model_version)}</span>'
        if model_version
        else ""
    )

    return (
        '<div class="settings-runtime-card">'
        '<div class="settings-runtime-top">'
        f'<div class="settings-runtime-face-wrap">{face_markup}</div>'
        '<div class="settings-runtime-meta">'
        '<div class="settings-runtime-eyebrow">ACTIVE RUNTIME</div>'
        '<div class="settings-runtime-title-row">'
        f'<span class="settings-runtime-name">{html.escape(model_name)}</span>'
        f'{ver_pill}'
        '</div>'
        f'<span class="settings-status-pill settings-status-pill--{tone}">'
        '<span class="settings-status-dot" aria-hidden="true"></span>'
        f'{html.escape(overall_status)}'
        '</span>'
        '</div>'
        '</div>'
        '<div class="settings-runtime-stats">'
        '<div class="settings-runtime-stat">'
        '<span class="settings-runtime-stat-label">Execution Scope</span>'
        '<span class="settings-runtime-stat-val">On-device · In memory</span>'
        '</div>'
        '<div class="settings-runtime-stat">'
        '<span class="settings-runtime-stat-label">Input Normalization</span>'
        f'<span class="settings-runtime-stat-val">{html.escape(input_range)}</span>'
        '</div>'
        '<div class="settings-runtime-stat">'
        '<span class="settings-runtime-stat-label">Runtime Cache</span>'
        f'<span class="settings-runtime-stat-val">{html.escape(modules_label)}</span>'
        '</div>'
        '</div>'
        f'<p class="settings-runtime-note">{html.escape(runtime_note)}</p>'
        '</div>'
    )
