"""Face selection, annotation, and UI components for multi-face emotion detection."""

from __future__ import annotations

import base64
import html
import io
import math
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

LOW_CONFIDENCE_THRESHOLD: float = 50.0

# Violet theme colors
COLOR_SELECTED_BOX = (139, 92, 246)       # #8B5CF6
COLOR_SELECTED_BADGE = (139, 92, 246)     # #8B5CF6
COLOR_SELECTED_OUTLINE = (255, 255, 255)  # white outline for selected badge
COLOR_MUTED_BOX = (156, 151, 184)         # #9C97B8
COLOR_MUTED_BADGE = (156, 151, 184)       # #9C97B8
COLOR_WHITE = (255, 255, 255)


def sort_faces_left_to_right(faces: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Sort detected faces left-to-right across the photo (Face 1 is leftmost).

    Re-assigns face_id sequentially 1..N.
    """
    if not faces:
        return []
    # Sort by x coordinate, then y coordinate
    sorted_faces = sorted(faces, key=lambda f: (float(f["bbox"][0]), float(f["bbox"][1])))
    # Re-index face_id
    reindexed = []
    for idx, face in enumerate(sorted_faces, start=1):
        face_copy = dict(face)
        face_copy["face_id"] = idx
        reindexed.append(face_copy)
    return reindexed


def _get_font(font_size: int) -> ImageFont.ImageFont:
    """Load Arial or Segoe UI font on Windows with fallback to default font."""
    font_names = ["arial.ttf", "segoeui.ttf", "segoeuib.ttf", "calibri.ttf"]
    win_dir = os.environ.get("WINDIR", "C:\\Windows")
    fonts_dir = os.path.join(win_dir, "Fonts")

    for fname in font_names:
        fpath = os.path.join(fonts_dir, fname)
        if os.path.exists(fpath):
            try:
                return ImageFont.truetype(fpath, size=font_size)
            except Exception:
                continue

    return ImageFont.load_default()


def annotate_faces_image(
    image: Image.Image,
    faces: List[Dict[str, Any]],
    selected_idx: int = 0,
) -> Image.Image:
    """Draw crisp bounding boxes and numbered circular badges on the full-resolution image.

    - Numbers match faces left-to-right.
    - Selected face is highlighted in bright violet (#8B5CF6).
    - Unselected faces are drawn in muted slate grey (#9C97B8).
    - Badges are clamped inside image bounds so they never clip off edges.
    - Stroke width and badge radius scale smoothly with image resolution.
    """
    if not isinstance(image, Image.Image):
        image = Image.fromarray(np.asarray(image))
    annotated = image.copy() if image.mode == "RGB" else image.convert("RGB")
    img_w, img_h = annotated.size

    if not faces or img_w <= 0 or img_h <= 0:
        return annotated

    draw = ImageDraw.Draw(annotated)

    # Resolution-aware scaling
    diag = math.sqrt(img_w * img_h)
    scale = max(1.0, diag / 750.0)
    line_width = max(2, int(round(3.0 * scale)))
    radius = max(14, int(round(16.0 * scale)))
    font_size = max(13, int(round(radius * 1.25)))
    font = _get_font(font_size)

    # Draw inactive faces first so active face box/badge draws on top if overlapping
    indices = list(range(len(faces)))
    if 0 <= selected_idx < len(faces):
        indices.remove(selected_idx)
        indices.append(selected_idx)

    for i in indices:
        face = faces[i]
        is_selected = (i == selected_idx)
        box = face["bbox"]
        bx, by, bw, bh = [int(round(float(v))) for v in box]

        x1 = max(0, bx)
        y1 = max(0, by)
        x2 = min(img_w - 1, bx + bw)
        y2 = min(img_h - 1, by + bh)

        box_color = COLOR_SELECTED_BOX if is_selected else COLOR_MUTED_BOX
        badge_color = COLOR_SELECTED_BADGE if is_selected else COLOR_MUTED_BADGE

        # Draw crisp bounding rectangle
        draw.rectangle([x1, y1, x2, y2], outline=box_color, width=line_width)

        # Draw clear numbered label pill ("Face 1", "Face 2", ...) clamped inside image
        face_num = face.get("face_id", i + 1)
        label = f"Face {face_num}"
        pill_font_size = max(12, int(round(radius * 0.95)))
        pill_font = _get_font(pill_font_size)
        try:
            tb = draw.textbbox((0, 0), label, font=pill_font)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
        except Exception:
            tw, th = len(label) * 7, pill_font_size

        pad_x = max(7, int(round(pill_font_size * 0.55)))
        pad_y = max(3, int(round(pill_font_size * 0.25)))
        pw = min(img_w - 8, tw + pad_x * 2)
        ph = th + pad_y * 2

        px1 = max(4, min(x1 + max(0, (x2 - x1 - pw) // 2), img_w - pw - 4))
        if y1 - ph - 4 >= 4:
            py1 = y1 - ph - 4
        elif y1 + 4 + ph <= img_h - 4:
            py1 = y1 + 4
        else:
            py1 = max(4, min(y1, img_h - ph - 4))

        draw.rounded_rectangle(
            [px1, py1, px1 + pw, py1 + ph],
            radius=max(6, ph // 2),
            fill=badge_color,
            outline=COLOR_SELECTED_OUTLINE if is_selected else COLOR_MUTED_BOX,
            width=max(1, int(round(1.5 * scale))),
        )
        draw.text((px1 + pad_x, py1 + pad_y - 1), label, fill=COLOR_WHITE, font=pill_font)

    return annotated


def annotate_emotion_snapshot_image(
    image: Image.Image,
    faces: List[Dict[str, Any]],
) -> Image.Image:
    """Draw emotion-labelled face boxes for the camera snapshot preview only."""
    if not isinstance(image, Image.Image):
        image = Image.fromarray(np.asarray(image))
    annotated = image.copy() if image.mode == "RGB" else image.convert("RGB")
    img_w, img_h = annotated.size
    if not faces or img_w <= 0 or img_h <= 0:
        return annotated

    draw = ImageDraw.Draw(annotated)
    scale = max(1.0, math.sqrt(img_w * img_h) / 750.0)
    line_width = max(2, int(round(3 * scale)))
    font = _get_font(max(12, int(round(14 * scale))))
    pad_x = max(7, int(round(8 * scale)))
    pad_y = max(4, int(round(4 * scale)))
    accent = COLOR_SELECTED_BOX

    for idx, face in enumerate(faces, start=1):
        try:
            x, y, width, height = (int(round(float(value))) for value in face["bbox"])
        except (KeyError, TypeError, ValueError):
            continue
        x1 = max(0, min(img_w - 1, x))
        y1 = max(0, min(img_h - 1, y))
        x2 = max(x1, min(img_w - 1, x + width))
        y2 = max(y1, min(img_h - 1, y + height))
        draw.rectangle((x1, y1, x2, y2), outline=accent, width=line_width)

        emotion = str(face.get("emotion", "Unknown")).strip().capitalize() or "Unknown"
        try:
            confidence = float(face.get("confidence", 0.0))
            if confidence <= 1.0:
                confidence *= 100.0
        except (TypeError, ValueError):
            confidence = 0.0
        label = f"{idx} · {emotion} · {confidence:.0f}%"
        try:
            bounds = draw.textbbox((0, 0), label, font=font)
            text_w, text_h = bounds[2] - bounds[0], bounds[3] - bounds[1]
        except Exception:
            text_w, text_h = len(label) * 8, 14
        pill_w = min(img_w - 8, text_w + pad_x * 2)
        pill_h = text_h + pad_y * 2
        pill_x = max(4, min(x1, img_w - pill_w - 4))
        if y1 - pill_h - 4 >= 4:
            pill_y = y1 - pill_h - 4
        elif y1 + pill_h + 4 <= img_h - 4:
            pill_y = y1 + 4
        else:
            pill_y = max(4, min(y1, img_h - pill_h - 4))
        draw.rounded_rectangle(
            (pill_x, pill_y, pill_x + pill_w, pill_y + pill_h),
            radius=max(6, pill_h // 2),
            fill=accent,
        )
        draw.text((pill_x + pad_x, pill_y + pad_y - 1), label, fill=COLOR_WHITE, font=font)

    return annotated


def generate_face_crop(
    image: Image.Image,
    bbox: Tuple[int, int, int, int],
    size: int = 120,
    circular: bool = True,
) -> Image.Image:
    """Generate a clean, padded circular face crop as a PIL Image."""
    if not isinstance(image, Image.Image):
        image = Image.fromarray(np.asarray(image))
    img_w, img_h = image.size

    x, y, w, h = [int(round(float(v))) for v in bbox]
    # Add ~18% padding around the bounding box
    pad_x = int(w * 0.18)
    pad_y = int(h * 0.18)

    cx = x + w / 2.0
    cy = y + h / 2.0
    half_side = max(w + 2 * pad_x, h + 2 * pad_y) / 2.0

    x1 = max(0, int(round(cx - half_side)))
    y1 = max(0, int(round(cy - half_side)))
    x2 = min(img_w, int(round(cx + half_side)))
    y2 = min(img_h, int(round(cy + half_side)))

    if x2 <= x1 or y2 <= y1:
        # Fallback empty crop
        return Image.new("RGBA", (size, size), (40, 35, 55, 255))

    cropped = image.crop((x1, y1, x2, y2))
    if cropped.mode != "RGB":
        cropped = cropped.convert("RGB")
    resized = cropped.resize((size, size), Image.Resampling.LANCZOS)

    if not circular:
        return resized

    # Circular mask
    rgba = resized.convert("RGBA")
    mask = Image.new("L", (size, size), 0)
    mask_draw = ImageDraw.Draw(mask)
    mask_draw.ellipse([0, 0, size, size], fill=255)
    rgba.putalpha(mask)
    return rgba


def image_to_base64_data_uri(image: Image.Image, format: str = "PNG") -> str:
    """Convert PIL Image to a base64 Data URI."""
    buf = io.BytesIO()
    if format.upper() == "PNG":
        image.save(buf, format="PNG")
        mime = "image/png"
    else:
        image.convert("RGB").save(buf, format="JPEG", quality=90)
        mime = "image/jpeg"
    b64_str = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:{mime};base64,{b64_str}"


def clean_html_string(html_str: str) -> str:
    """Dedents, strips each line, removes blank lines, and joins with no newlines.

    Prevents Markdown from interpreting 4+ spaces of indentation as a code block.
    """
    lines = [line.strip() for line in html_str.splitlines() if line.strip()]
    return "".join(lines)


def render_html_block(html_content: str) -> None:
    """Safely render HTML without markdown code-block parsing artifacts or SVG stripping."""
    import streamlit as st

    compact_html = clean_html_string(html_content)
    # Streamlit's st.html runs DOMPurify which can strip inline SVG elements.
    # When SVG markup is present, use st.markdown(unsafe_allow_html=True).
    if "<svg" in compact_html:
        st.markdown(compact_html, unsafe_allow_html=True)
    elif hasattr(st, "html"):
        st.html(compact_html)
    else:
        st.markdown(compact_html, unsafe_allow_html=True)


def render_svg_icon(
    name: str,
    size: int = 20,
    color: str = "#A78BFA",
    extra_class: str = "",
) -> str:
    """Generate inline SVG markup for standard icons with explicit size and safety attributes.

    Prevents unbounded flex/block SVG expansion across all viewports and browsers.
    """
    icon_map = {
        "video": '<polygon points="23 7 16 12 23 17 23 7"></polygon><rect x="1" y="5" width="15" height="14" rx="2" ry="2"></rect>',
        "sliders": '<line x1="4" y1="21" x2="4" y2="14"></line><line x1="4" y1="10" x2="4" y2="3"></line><line x1="12" y1="21" x2="12" y2="12"></line><line x1="12" y1="8" x2="12" y2="3"></line><line x1="20" y1="21" x2="20" y2="16"></line><line x1="20" y1="12" x2="20" y2="3"></line><line x1="1" y1="14" x2="7" y2="14"></line><line x1="9" y1="8" x2="15" y2="8"></line><line x1="17" y1="16" x2="23" y2="16"></line>',
        "camera": '<path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"></path><circle cx="12" cy="13" r="4"></circle>',
        "preview-camera": '<path d="M23 7l-7 5 7 5V7z"></path><rect x="1" y="5" width="15" height="14" rx="2" ry="2"></rect>',
        "shield": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"></path>',
        "alert": '<path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"></path><line x1="12" y1="9" x2="12" y2="13"></line><line x1="12" y1="17" x2="12.01" y2="17"></line>',
        "device": '<rect x="2" y="3" width="20" height="14" rx="2" ry="2"></rect><line x1="8" y1="21" x2="16" y2="21"></line><line x1="12" y1="17" x2="12" y2="21"></line>',
        "chart": '<line x1="18" y1="20" x2="18" y2="10"></line><line x1="12" y1="20" x2="12" y2="4"></line><line x1="6" y1="20" x2="6" y2="14"></line>',
        "info": '<circle cx="12" cy="12" r="10"></circle><line x1="12" y1="16" x2="12" y2="12"></line><line x1="12" y1="8" x2="12.01" y2="8"></line>',
        "image": '<rect width="18" height="18" x="3" y="3" rx="2" ry="2"></rect><circle cx="8.5" cy="8.5" r="1.5"></circle><polyline points="21 15 16 10 5 21"></polyline>',
        "search": '<circle cx="11" cy="11" r="8"></circle><line x1="21" y1="21" x2="16.65" y2="16.65"></line>',
        "smile": '<circle cx="12" cy="12" r="10"></circle><path d="M8 14s1.5 2 4 2 4-2 4-2"></path><line x1="9" y1="9" x2="9.01" y2="9"></line><line x1="15" y1="9" x2="15.01" y2="9"></line>',
        "scan_face": '<path d="M3 7V5a2 2 0 0 1 2-2h2"></path><path d="M17 3h2a2 2 0 0 1 2 2v2"></path><path d="M21 17v2a2 2 0 0 1-2 2h-2"></path><path d="M7 21H5a2 2 0 0 1-2-2v-2"></path><circle cx="12" cy="12" r="4"></circle>',
        "scan-face": '<path d="M3 7V5a2 2 0 0 1 2-2h2"></path><path d="M17 3h2a2 2 0 0 1 2 2v2"></path><path d="M21 17v2a2 2 0 0 1-2 2h-2"></path><path d="M7 21H5a2 2 0 0 1-2-2v-2"></path><circle cx="12" cy="12" r="4"></circle>',
        "crop": '<path d="M6 2v14a2 2 0 0 0 2 2h14"></path><path d="M18 22V8a2 2 0 0 0-2-2H2"></path>',
        "sparkle": '<path d="m12 3-1.912 5.813a2 2 0 0 1-1.275 1.275L3 12l5.813 1.912a2 2 0 0 1 1.275 1.275L12 21l1.912-5.813a2 2 0 0 1 1.275-1.275L21 12l-5.813-1.912a2 2 0 0 1-1.275-1.275L12 3Z"></path>',
        "sparkles": '<path d="m12 3-1.912 5.813a2 2 0 0 1-1.275 1.275L3 12l5.813 1.912a2 2 0 0 1 1.275 1.275L12 21l1.912-5.813a2 2 0 0 1 1.275-1.275L21 12l-5.813-1.912a2 2 0 0 1-1.275-1.275L12 3Z"></path>',
    }
    body = icon_map.get(name, icon_map.get("camera", ""))
    cls_str = f"app-icon {extra_class}".strip()
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
        f'stroke="{color}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" '
        f'aria-hidden="true" class="{cls_str}" '
        f'style="width:{size}px;height:{size}px;min-width:{size}px;min-height:{size}px;'
        f'max-width:{size}px;max-height:{size}px;flex:0 0 {size}px;display:inline-block;vertical-align:middle;">'
        f'{body}</svg>'
    )


def render_camera_snapshot_card(
    title: str = "Take a camera snapshot",
    key: str = "camera_snapshot",
    container_key: str = "live-camera-snapshot-card",
) -> Any:
    """Render the standard framed camera snapshot card with header icon and camera input.

    Shared between Live Camera (> Snapshot fallback) and Facial Emotion Detection (> Camera Snapshot).
    """
    import streamlit as st

    icon_svg = render_svg_icon("camera", size=20, color="#A78BFA", extra_class="camera-card-svg")
    with st.container(key=container_key):
        st.markdown(
            f"""
            <div class="live-camera-card-header">
                {icon_svg}
                <span class="live-camera-card-title">{title}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return st.camera_input("Camera Preview", key=key, label_visibility="collapsed")


def render_emotion_preview_card(preview_uri: str, card_title: str) -> None:
    """Render the detected/captured faces preview card."""
    icon_svg = render_svg_icon("image", size=20, color="#A78BFA", extra_class="emotion-card-icon")
    card_html = f"""
    <div class="emotion-preview-card">
        <div class="emotion-card-header">
            {icon_svg}
            <span class="emotion-card-title">{card_title}</span>
        </div>
        <div class="emotion-preview-frame">
            <img src="{preview_uri}" alt="{card_title}" />
        </div>
    </div>
    """
    render_html_block(card_html)


def render_emotion_empty_preview_card(message: str = "Upload an image to see preview") -> None:
    """Render an empty placeholder preview card."""
    hdr_icon = render_svg_icon("image", size=20, color="#A78BFA", extra_class="emotion-card-icon")
    empty_icon = render_svg_icon("image", size=40, color="#A78BFA", extra_class="emotion-empty-icon")
    card_html = f"""
    <div class="emotion-preview-card">
        <div class="emotion-card-header">
            {hdr_icon}
            <span class="emotion-card-title">Uploaded Image</span>
        </div>
        <div class="emotion-preview-frame">
            <div class="emotion-preview-empty">
                {empty_icon}
                <span>{message}</span>
            </div>
        </div>
    </div>
    """
    render_html_block(card_html)


def render_emotion_results_view(cached: Optional[Dict[str, Any]], chart_renderer: Any) -> None:
    """Render the full emotion results section: multi-face selector, result summary card,

    probabilities chart, and details table.
    """
    import streamlit as st

    if not cached:
        return

    if cached.get("error"):
        st.error(cached["error"])
        return

    if not cached.get("results"):
        st.warning("No face was detected. Try a clear, front-facing image with a larger face.")
        return

    emotion_results = cached["results"]
    crops_map = cached["crops_map"]
    detected_count = len(emotion_results)
    selected_idx = st.session_state.get("emotion_face_idx", 0)
    if selected_idx >= detected_count:
        selected_idx = 0
        st.session_state["emotion_face_idx"] = 0

    # 1. Multi-Face Selector Row (if > 1 face detected)
    if detected_count > 1:
        render_html_block(
            '<div class="emotion-face-select-title">Select a face to view its emotion:</div>'
        )

        cols = st.columns(detected_count, gap="medium")
        for face_idx, face in enumerate(emotion_results):
            is_selected = (face_idx == selected_idx)
            face_id = face["face_id"]
            emotion_name = str(face["emotion"]).capitalize()
            conf = float(face["confidence"])
            is_low_conf = (conf < LOW_CONFIDENCE_THRESHOLD)

            # Get crop thumbnail (PIL image)
            crop_entry = crops_map.get(face_id)
            crop_img = crop_entry["img"] if isinstance(crop_entry, dict) else generate_face_crop(cached["original_image"], face["bbox"], size=120, circular=True)

            with cols[face_idx]:
                st.image(crop_img, width=72)
                btn_label = f"Face {face_id} · {emotion_name} · {conf:.1f}%"
                if st.button(
                    btn_label,
                    key=f"emotion_face_btn_{face_id}",
                    type="primary" if is_selected else "secondary",
                ):
                    st.session_state["emotion_face_idx"] = face_idx
                    st.rerun()

                if is_low_conf:
                    render_html_block('<div class="emotion-low-conf-tag">⚠️ Low confidence</div>')

        st.caption("ℹ️ Numbers match the badges on the photo. Face 1 is always the leftmost person.")

    # 2. Result Summary Card
    selected_result = emotion_results[selected_idx]
    selected_face_id = selected_result["face_id"]
    predicted_emotion = str(selected_result["emotion"]).capitalize()
    confidence_pct = float(selected_result["confidence"])
    probabilities = selected_result["probabilities"]
    inference_time_ms = float(
        selected_result.get("inference_latency_ms", selected_result.get("total_latency_ms", 1334))
    )

    crop_entry = crops_map.get(selected_face_id)
    selected_crop_b64 = crop_entry["uri"] if isinstance(crop_entry, dict) else crop_entry

    if detected_count == 1:
        face_sub_text = "Analyzed 1 detected face."
    else:
        face_sub_text = f"Analyzed {detected_count} detected faces. Viewing Face {selected_face_id} of {detected_count}."

    if selected_crop_b64:
        thumb_html = f'''<div class="emotion-result-crop-frame"><img src="{selected_crop_b64}" class="emotion-result-thumb" alt="Face {selected_face_id}" /></div>'''
    else:
        thumb_html = '''<div class="emotion-result-badge"><svg viewBox="0 0 24 24" fill="none" stroke="#6425D9" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="width: 24px; height: 24px;"><circle cx="12" cy="12" r="10"></circle><path d="M8 14s1.5 2 4 2 4-2 4-2"></path><line x1="9" y1="9" x2="9.01" y2="9"></line><line x1="15" y1="9" x2="15.01" y2="9"></line></svg></div>'''

    result_card_html = f"""
    <div class="emotion-summary-card">
        <div class="emotion-summary-section emotion-section-result">
            {thumb_html}
            <div>
                <div class="emotion-section-title">Result</div>
                <div class="emotion-section-subtitle">{face_sub_text}</div>
            </div>
        </div>
        <div class="emotion-summary-divider"></div>
        <div class="emotion-summary-section emotion-section-predicted">
            <div class="emotion-stat-label">Predicted Emotion</div>
            <div class="emotion-predicted-pill">{predicted_emotion}</div>
        </div>
        <div class="emotion-summary-divider"></div>
        <div class="emotion-summary-section emotion-section-confidence">
            <div class="emotion-stat-label">Confidence</div>
            <div class="emotion-confidence-value">{confidence_pct:.1f}%</div>
        </div>
    </div>
    """
    render_html_block(result_card_html)

    # 3. Bottom Row: Emotion Probabilities Chart Card + Details Card
    col_chart, col_details = st.columns([1.65, 1], gap="medium")

    chart_title = (
        f"Emotion Probabilities · Face {selected_face_id}"
        if detected_count > 1
        else "Emotion Probabilities"
    )
    details_title = f"Details · Face {selected_face_id}" if detected_count > 1 else "Details"

    with col_chart:
        chart_content_html = chart_renderer(probabilities)
        chart_icon = render_svg_icon("chart", size=20, color="#A78BFA", extra_class="emotion-card-icon")
        chart_card_html = f"""
        <div class="emotion-chart-card">
            <div class="emotion-card-header">
                {chart_icon}
                <span class="emotion-card-title">{chart_title}</span>
            </div>
            {chart_content_html}
        </div>
        """
        render_html_block(chart_card_html)

    with col_details:
        selected_row_html = (
            f"""
            <div class="emotion-detail-row">
                <span class="emotion-detail-key">Selected Face</span>
                <span class="emotion-detail-val">Face {selected_face_id}</span>
            </div>
            """
            if detected_count > 1
            else ""
        )

        details_icon = render_svg_icon("info", size=20, color="#A78BFA", extra_class="emotion-card-icon")
        details_card_html = f"""
        <div class="emotion-details-card">
            <div class="emotion-card-header">
                {details_icon}
                <span class="emotion-card-title">{details_title}</span>
            </div>
            <div class="emotion-details-table">
                <div class="emotion-detail-row">
                    <span class="emotion-detail-key">Face Detected</span>
                    <span class="emotion-detail-val">{detected_count}</span>
                </div>
                {selected_row_html}
                <div class="emotion-detail-row">
                    <span class="emotion-detail-key">Predicted Emotion</span>
                    <span class="emotion-detail-val">{predicted_emotion}</span>
                </div>
                <div class="emotion-detail-row">
                    <span class="emotion-detail-key">Emotion Confidence</span>
                    <span class="emotion-detail-val">{confidence_pct:.1f}%</span>
                </div>
                <div class="emotion-detail-row">
                    <span class="emotion-detail-key">Mode</span>
                    <span class="emotion-detail-val">High-accuracy</span>
                </div>
                <div class="emotion-detail-row">
                    <span class="emotion-detail-key">Inference Time</span>
                    <span class="emotion-detail-val">{int(inference_time_ms)} ms</span>
                </div>
            </div>
        </div>
        """
        render_html_block(details_card_html)


def render_live_status_pill(status: str = "Not Started") -> str:
    """Generate HTML for the live stream status pill.

    States:
      - 'Live': green dot (#10B981)
      - 'Processing': purple dot (#8B5CF6)
      - 'Initializing': amber dot (#F59E0B)
      - 'Waiting for Permission': amber dot (#F59E0B)
      - 'Error': red dot (#EF4444)
      - 'Stopped': grey dot (#94A3B8)
      - 'Not Started': grey dot (#94A3B8)
    """
    status_lower = status.lower()
    if "live" in status_lower:
        status_class = "live"
        dot_color = "#10B981"
        pill_text = "Live"
    elif "process" in status_lower:
        status_class = "processing"
        dot_color = "#8B5CF6"
        pill_text = "Processing"
    elif "permission" in status_lower or "waiting" in status_lower:
        status_class = "waiting"
        dot_color = "#F59E0B"
        pill_text = "Waiting for Permission"
    elif "init" in status_lower or "connect" in status_lower:
        status_class = "initializing"
        dot_color = "#F59E0B"
        pill_text = "Initializing"
    elif "error" in status_lower or "fail" in status_lower or "denied" in status_lower:
        status_class = "error"
        dot_color = "#EF4444"
        pill_text = "Error"
    elif "stop" in status_lower:
        status_class = "stopped"
        dot_color = "#94A3B8"
        pill_text = "Stopped"
    else:
        status_class = "not-started"
        dot_color = "#94A3B8"
        pill_text = "Not Started"

    return clean_html_string(f"""
    <div class="live-status-pill status-{status_class}">
        <span class="status-dot" style="background-color: {dot_color};"></span>
        <span class="status-text">{pill_text}</span>
    </div>
    """)


def render_live_metrics_bar(
    camera_fps: float | None = None,
    processed_fps: float | None = None,
    latency_ms: float | None = None,
    faces_count: int | None = None,
    status_msg: str | None = None,
) -> str:
    """Generate HTML for the 4-cell live camera stats strip matching Step 4."""
    cam_fps_str = f"{camera_fps:.1f}" if camera_fps is not None and camera_fps > 0 else "—"
    proc_fps_str = f"{processed_fps:.1f}" if processed_fps is not None and processed_fps > 0 else "—"
    latency_str = f"{latency_ms:.0f} ms" if latency_ms is not None and latency_ms > 0 else "—"
    faces_num = max(0, int(faces_count)) if faces_count is not None else 0
    faces_str = f"{faces_num}"
    faces_lbl = "Face" if faces_num == 1 else "Faces"

    return clean_html_string(f"""
    <div class="live-stats-strip" id="camera-metrics-container">
        <div class="stat-cell">
            <div class="stat-val" id="metric-camera-fps">{cam_fps_str}</div>
            <div class="stat-lbl">Camera FPS</div>
        </div>
        <div class="stat-cell">
            <div class="stat-val" id="metric-processed-fps">{proc_fps_str}</div>
            <div class="stat-lbl">Displayed FPS</div>
        </div>
        <div class="stat-cell">
            <div class="stat-val" id="metric-latency">{latency_str}</div>
            <div class="stat-lbl">Latency (E2E)</div>
        </div>
        <div class="stat-cell">
            <div class="stat-val" id="metric-faces">{faces_str}</div>
            <div class="stat-lbl" id="metric-faces-label">{faces_lbl}</div>
        </div>
    </div>
    """)


def render_live_preview_tile(
    title: str = "Camera Preview",
    hint_html: str = "Click <strong>Start</strong> to begin live analysis",
) -> str:
    """Generate HTML for the framed camera preview tile with corner brackets and centered icon."""
    preview_icon = render_svg_icon("preview-camera", size=28, color="#A78BFA", extra_class="preview-tile-icon")
    return clean_html_string(f"""
    <div class="live-preview-tile">
        <div class="corner-bracket corner-bracket-tl"></div>
        <div class="corner-bracket corner-bracket-tr"></div>
        <div class="corner-bracket corner-bracket-bl"></div>
        <div class="corner-bracket corner-bracket-br"></div>
        <div class="preview-tile-center">
            {preview_icon}
            <div class="preview-tile-title">{title}</div>
            <div class="preview-tile-hint">{hint_html}</div>
        </div>
    </div>
    """)


def render_live_controls_header() -> str:
    """Generate HTML for the Controls card header."""
    controls_icon = render_svg_icon("sliders", size=20, color="#A78BFA", extra_class="camera-card-svg")
    return clean_html_string(f"""
    <div class="live-card-header">
        {controls_icon}
        <span class="live-card-title">Controls</span>
    </div>
    """)


def render_live_stream_header(status: str = "Not Started") -> str:
    """Generate HTML for the Real-time Video Stream card header with title and status pill."""
    pill_html = render_live_status_pill(status)
    video_icon = render_svg_icon("video", size=20, color="#A78BFA", extra_class="camera-card-svg")
    return clean_html_string(f"""
    <div class="live-card-header live-stream-header-row">
        <div class="live-stream-header-left">
            {video_icon}
            <span class="live-card-title">Real-time Video Stream</span>
        </div>
        <div class="live-stream-header-right">
            {pill_html}
        </div>
    </div>
    """)


def render_camera_unavailable_warning(
    message: str = "Camera is off or unavailable. Allow camera access and select a device; if permission is blocked or no camera is connected, use Snapshot fallback.",
) -> str:
    """Generate HTML for the amber camera-unavailable warning banner."""
    warn_icon = render_svg_icon("alert", size=20, color="#F59E0B", extra_class="alert-warn-svg")
    return clean_html_string(f"""
    <div class="camera-unavailable-alert" id="live-camera-alert-box">
        {warn_icon}
        <span id="live-camera-alert-text">{message}</span>
    </div>
    """)


def render_device_selector_widget() -> str:
    """Generate clean HTML for camera device selection driven by the camera coordinator."""
    return clean_html_string("""
    <div class="device-select-container" id="live-camera-device-container">
        <div class="device-select-header-row">
            <label class="device-select-label" for="live-camera-device-select" style="margin-bottom:0;">Select Camera Device</label>
            <button type="button" id="live-camera-refresh-devices" class="device-select-refresh-btn">Refresh</button>
        </div>
        <select id="live-camera-device-select" class="device-select-dropdown" aria-label="Select Camera Device">
            <option value="">Allow camera access to detect devices…</option>
        </select>
        <div class="device-select-help" id="live-camera-device-help">Choose your camera device. Live stream will use this device when started.</div>
    </div>
    """)







def render_step_card_content(
    step_num: int,
    icon_name: str,
    title: str,
    description: str,
) -> str:
    """Return compact HTML string for an About/workflow step card."""
    icon_svg = render_svg_icon(icon_name, size=24, color="#A78BFA", extra_class="step-card-svg")
    return (
        f'<div class="step-card-content">'
        f'<div class="step-card-top">'
        f'<div class="step-card-icon">{icon_svg}</div>'
        f'<span class="step-card-step-label">STEP {step_num}</span>'
        f'</div>'
        f'<div class="step-card-title">{title}</div>'
        f'<div class="step-card-desc">{description}</div>'
        f'</div>'
    )


def render_step_card(
    col: Any,
    step_num: int,
    icon_name: str,
    title: str,
    description: str,
    key: str = "",
) -> None:
    """Render a step card into a Streamlit column or container."""
    import streamlit as st

    card_key = key or f"step_card_{step_num}"
    with col:
        with st.container(key=card_key, border=True):
            content_html = render_step_card_content(step_num, icon_name, title, description)
            render_html_block(content_html)


def render_notice_strip(
    message: str,
    icon_name: str = "info",
    key: str = "about-notice-strip",
) -> None:
    """Render a full-width notice strip with an icon and message."""
    import streamlit as st

    icon_svg = render_svg_icon(icon_name, size=20, color="#A78BFA", extra_class="notice-strip-svg")
    html = (
        f'<div class="about-notice-strip">'
        f'<div class="about-notice-icon">{icon_svg}</div>'
        f'<div class="about-notice-text">{message}</div>'
        f'</div>'
    )
    with st.container(key=key):
        render_html_block(html)


def render_feature_chips(
    features: List[str],
    active_model_line: str = "",
    heading: str = "Available application features",
    key: str = "about-features-container",
) -> None:
    """Render a heading, pill chips row, and active model caption line."""
    import streamlit as st

    chips_html = "".join([f'<span class="feature-chip">{f}</span>' for f in features])
    model_line_html = f'<p class="about-active-model">{active_model_line}</p>' if active_model_line else ""
    html = (
        f'<div class="about-features-block">'
        f'<h2 class="about-features-heading">{heading}</h2>'
        f'<div class="about-chips-wrap">{chips_html}</div>'
        f'{model_line_html}'
        f'</div>'
    )
    with st.container(key=key):
        render_html_block(html)


def load_evaluation_metrics_data(
    acc_path: str = "experiments/evaluation/acc_eval_20261108_104640/metrics.json",
    grp_path: str = "experiments/evaluation/group_eval_20261108_124335/metrics.json",
) -> List[Dict[str, str]]:
    """Safely parse evaluation metrics from verified summary output files with graceful fallback."""
    import json
    from pathlib import Path

    rows: List[Dict[str, str]] = []

    # 1. Parse acc_eval summary
    try:
        p_acc = Path(acc_path)
        if p_acc.is_file():
            with open(p_acc, "r", encoding="utf-8") as f:
                acc = json.load(f)
            eval_id = acc.get("metadata", {}).get("evaluation_id", "acc_eval")
            timestamp = acc.get("metadata", {}).get("timestamp", "")
            eval_tag = f"{eval_id} ({timestamp[:10]})" if timestamp else eval_id

            p1 = acc.get("phase1_offline_validation", {})
            clean = p1.get("clean_validation_excluding_all_cross_leakage_N3457", {})
            if clean:
                n = str(clean.get("sample_count", 3457))
                g_acc = clean.get("gender", {}).get("accuracy_pct")
                if g_acc is not None:
                    rows.append({
                        "Evaluation ID / Date": eval_tag,
                        "Dataset / Benchmark": "UTKFace Validation",
                        "Split / Mode": "Clean Validation (no leak)",
                        "Samples (N)": n,
                        "Metric": "Gender Accuracy",
                        "Value": f"{g_acc:.2f}%",
                    })
                age_mae = clean.get("age", {}).get("mae")
                if age_mae is not None:
                    rows.append({
                        "Evaluation ID / Date": eval_tag,
                        "Dataset / Benchmark": "UTKFace Validation",
                        "Split / Mode": "Clean Validation (no leak)",
                        "Samples (N)": n,
                        "Metric": "Age MAE",
                        "Value": f"{age_mae:.3f} years",
                    })
                age_cs5 = clean.get("age", {}).get("cs_5yr_pct")
                if age_cs5 is not None:
                    rows.append({
                        "Evaluation ID / Date": eval_tag,
                        "Dataset / Benchmark": "UTKFace Validation",
                        "Split / Mode": "Clean Validation (no leak)",
                        "Samples (N)": n,
                        "Metric": "Age Within 5 Years (CS)",
                        "Value": f"{age_cs5:.2f}%",
                    })

            full = p1.get("full_validation_N3556", {})
            if full:
                n = str(full.get("sample_count", 3556))
                g_acc = full.get("gender", {}).get("accuracy_pct")
                if g_acc is not None:
                    rows.append({
                        "Evaluation ID / Date": eval_tag,
                        "Dataset / Benchmark": "UTKFace Validation",
                        "Split / Mode": "Full Validation",
                        "Samples (N)": n,
                        "Metric": "Gender Accuracy",
                        "Value": f"{g_acc:.2f}%",
                    })
                age_mae = full.get("age", {}).get("mae")
                if age_mae is not None:
                    rows.append({
                        "Evaluation ID / Date": eval_tag,
                        "Dataset / Benchmark": "UTKFace Validation",
                        "Split / Mode": "Full Validation",
                        "Samples (N)": n,
                        "Metric": "Age MAE",
                        "Value": f"{age_mae:.3f} years",
                    })

            p2 = acc.get("phase2_real_app_paths", {})
            st_pipe = p2.get("streamlit_pipeline", {})
            if st_pipe:
                rows.append({
                    "Evaluation ID / Date": eval_tag,
                    "Dataset / Benchmark": "UTKFace Validation",
                    "Split / Mode": "Streamlit App Pipeline",
                    "Samples (N)": "3,556",
                    "Metric": "Age MAE / Gender Acc",
                    "Value": f"{st_pipe.get('age_mae', 0):.3f} yr / {st_pipe.get('gender_accuracy_pct', 0):.2f}%",
                })

            em = acc.get("emotion_validation_N2872", {})
            if em:
                rows.append({
                    "Evaluation ID / Date": eval_tag,
                    "Dataset / Benchmark": "FER-2013 canonical",
                    "Split / Mode": "Validation Set",
                    "Samples (N)": "2,872",
                    "Metric": "Emotion Top-1 Accuracy",
                    "Value": f"{em.get('accuracy_pct', 0):.2f}% (Macro F1: {em.get('macro_f1_pct', 0):.2f}%)",
                })

            det = p2.get("detector_comparison", {})
            if det:
                rows.append({
                    "Evaluation ID / Date": eval_tag,
                    "Dataset / Benchmark": "UTKFace Validation",
                    "Split / Mode": "Face Detection",
                    "Samples (N)": str(det.get("sample_count", 3556)),
                    "Metric": "YuNet Detection Rate",
                    "Value": f"{det.get('yunet_detection_rate_pct', 0):.2f}% (Haar: {det.get('haar_detection_rate_pct', 0):.2f}%)",
                })
    except Exception:
        pass

    # 2. Parse grp_eval summary
    try:
        p_grp = Path(grp_path)
        if p_grp.is_file():
            with open(p_grp, "r", encoding="utf-8") as f:
                grp = json.load(f)
            eval_id = grp.get("metadata", {}).get("evaluation_id", "group_eval")
            timestamp = grp.get("metadata", {}).get("timestamp", "")
            eval_tag = f"{eval_id} ({timestamp[:10]})" if timestamp else eval_id

            ov = grp.get("phase1_synthetic_group_benchmark", {}).get("streamlit_pipeline", {}).get("overall", {})
            if ov:
                matched_faces = ov.get("total_matched_faces", 8817)
                rows.append({
                    "Evaluation ID / Date": eval_tag,
                    "Dataset / Benchmark": "Synthetic Group Benchmark (K=2..10)",
                    "Split / Mode": "Group Streamlit Pipeline",
                    "Samples (N)": f"{matched_faces:,} matched faces",
                    "Metric": "Multi-Face Detection F1",
                    "Value": f"{ov.get('detection_f1', 0):.4f} (Prec: {ov.get('detection_precision', 0)*100:.1f}%, Rec: {ov.get('detection_recall', 0)*100:.1f}%)",
                })
                rows.append({
                    "Evaluation ID / Date": eval_tag,
                    "Dataset / Benchmark": "Synthetic Group Benchmark (K=2..10)",
                    "Split / Mode": "Group Streamlit Pipeline",
                    "Samples (N)": f"{matched_faces:,} matched faces",
                    "Metric": "Group Age MAE",
                    "Value": f"{ov.get('age_mae', 0):.3f} years",
                })
                rows.append({
                    "Evaluation ID / Date": eval_tag,
                    "Dataset / Benchmark": "Synthetic Group Benchmark (K=2..10)",
                    "Split / Mode": "Group Streamlit Pipeline",
                    "Samples (N)": f"{matched_faces:,} matched faces",
                    "Metric": "Group Gender Accuracy",
                    "Value": f"{ov.get('gender_accuracy_pct', 0):.2f}%",
                })
    except Exception:
        pass

    if not rows:
        rows.append({
            "Evaluation ID / Date": "—",
            "Dataset / Benchmark": "—",
            "Split / Mode": "—",
            "Samples (N)": "—",
            "Metric": "Evaluation Status",
            "Value": "Evaluation results not available",
        })

    return rows


def render_evaluation_table(rows: List[Dict[str, str]]) -> str:
    """Format evaluation benchmark metrics into a responsive HTML table with tokens styling."""
    headers = ["Evaluation ID / Date", "Dataset / Benchmark", "Split / Mode", "Samples (N)", "Metric", "Value"]
    th_html = "".join([f'<th class="eval-th">{h}</th>' for h in headers])
    tr_html = []
    for r in rows:
        tds = "".join([
            f'<td class="eval-td eval-td-id">{r.get("Evaluation ID / Date", "")}</td>',
            f'<td class="eval-td">{r.get("Dataset / Benchmark", "")}</td>',
            f'<td class="eval-td">{r.get("Split / Mode", "")}</td>',
            f'<td class="eval-td eval-td-num">{r.get("Samples (N)", "")}</td>',
            f'<td class="eval-td eval-td-metric">{r.get("Metric", "")}</td>',
            f'<td class="eval-td eval-td-val">{r.get("Value", "")}</td>',
        ])
        tr_html.append(f'<tr class="eval-tr">{tds}</tr>')
    tbody = "".join(tr_html)
    return f'<div class="eval-table-wrap"><table class="about-eval-table"><thead><tr>{th_html}</tr></thead><tbody>{tbody}</tbody></table></div>'


def render_horizontal_emotion_bars_html(probabilities: Dict[str, float]) -> str:
    """Render 7 horizontal rows matching Step 5 specification:
    7 horizontal rows (Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise),
    each with 76px label, 10px rounded bar (track #1E1E32, top class #8B7CF6, others #3A3A5C), right-aligned percentage.
    """
    classes = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]
    normalized: Dict[str, float] = {}
    for k, v in probabilities.items():
        try:
            val = float(v)
            if val > 1.0:
                val /= 100.0
            normalized[str(k).capitalize()] = val
        except Exception:
            continue

    top_class = max(normalized.items(), key=lambda x: x[1])[0] if normalized else "Neutral"

    rows = []
    for cls in classes:
        prob = normalized.get(cls, 0.0)
        pct_val = prob * 100.0
        is_top = (cls == top_class)
        row_cls = "emotion-bar-row is-top" if is_top else "emotion-bar-row"
        escaped_cls = html.escape(cls)

        rows.append(f"""
        <div class="{row_cls}">
            <span class="emotion-bar-label">{escaped_cls}</span>
            <div class="emotion-bar-track">
                <div class="emotion-bar-fill" style="width: {min(100.0, max(2.5, pct_val)):.1f}%;"></div>
            </div>
            <span class="emotion-bar-pct">{pct_val:.1f}%</span>
        </div>
        """)
    return clean_html_string("".join(rows))


def render_emotion_result_card_html(
    face_idx: int,
    pred: Dict[str, Any],
    total_faces: int = 1,
) -> str:
    """Render the Right Result card for Facial Emotion Detection matching Step 5."""
    emotion_name = str(pred.get("emotion", "neutral")).capitalize()
    probabilities = pred.get("probabilities", {})
    raw_conf = pred.get("confidence")
    conf_note_html = ""
    if raw_conf is not None:
        try:
            cv = float(raw_conf)
            if cv <= 1.0:
                cv *= 100.0
            cband = "High" if cv >= 85.0 else ("Medium" if cv >= 60.0 else "Low")
            ccap = min(98.0, max(0.0, cv))
            conf_note_html = (
                f'<div class="emotion-conf-subtext">'
                f'Model score: {cband} ({ccap:.0f}% · visual estimate, uncalibrated)</div>'
            )
        except Exception:
            conf_note_html = ""

    bars_html = render_horizontal_emotion_bars_html(probabilities)

    face_counter_html = (
        f'<span class="results-count-badge">Face {int(face_idx)} of {int(total_faces)}</span>'
        if int(total_faces) > 1
        else ""
    )

    escaped_emotion = html.escape(emotion_name)

    return clean_html_string(f"""
    <div class="emotion-result-card">
        <div class="emotion-result-header">
            <div>
                <div class="emotion-result-subtitle">Most likely expression</div>
                <div class="emotion-result-top-class">{escaped_emotion}</div>
                {conf_note_html}
            </div>
            {face_counter_html}
        </div>

        <div class="emotion-bars-container">
            {bars_html}
        </div>

        <div class="face-card-disclaimer">
            <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#8E8A9F" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class="disclaimer-svg">
                <circle cx="12" cy="12" r="10"></circle>
                <line x1="12" y1="16" x2="12" y2="12"></line>
                <line x1="12" y1="8" x2="12.01" y2="8"></line>
            </svg>
            <span>Emotion is a visual expression estimate, not a diagnosis. Frames stay in memory and are never saved.</span>
        </div>
    </div>
    """)


def render_emotion_snapshot_result_card_html(
    face_idx: int,
    pred: Dict[str, Any],
    crop_uri: Optional[str] = None,
) -> str:
    """Render one compact emotion result card for each camera snapshot face."""
    emotion_name = str(pred.get("emotion", "neutral")).capitalize()
    escaped_emotion = html.escape(emotion_name)
    probabilities = pred.get("probabilities", {})
    raw_confidence = pred.get("confidence")
    score_html = ""
    if raw_confidence is not None:
        try:
            confidence = float(raw_confidence)
            if confidence <= 1.0:
                confidence *= 100.0
            confidence = min(100.0, max(0.0, confidence))
            band = "High" if confidence >= 85.0 else ("Medium" if confidence >= 60.0 else "Low")
            score_html = (
                f'<div class="emotion-conf-subtext">Model score: {band} '
                f'({confidence:.0f}% · visual estimate, uncalibrated)</div>'
            )
        except (TypeError, ValueError):
            pass

    if crop_uri:
        image_html = (
            f'<img src="{html.escape(str(crop_uri), quote=True)}" '
            f'class="emotion-snapshot-face-thumb" alt="Face {int(face_idx)}" />'
        )
    else:
        image_html = '<span class="emotion-snapshot-face-thumb emotion-snapshot-face-fallback" aria-hidden="true">◉</span>'

    return clean_html_string(f"""
    <article class="emotion-result-card emotion-snapshot-result-card">
        <div class="emotion-snapshot-face-heading">
            {image_html}
            <strong class="emotion-snapshot-face-title">Face {int(face_idx)}</strong>
            <span class="emotion-snapshot-expression-pill">{escaped_emotion}</span>
        </div>
        <div class="emotion-result-header emotion-snapshot-expression-header">
            <div>
                <div class="emotion-result-subtitle">Most likely expression</div>
                <div class="emotion-result-top-class">{escaped_emotion}</div>
                {score_html}
            </div>
        </div>
        <div class="emotion-bars-container">
            {render_horizontal_emotion_bars_html(probabilities)}
        </div>
        <div class="face-card-disclaimer">
            <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#8E8A9F" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class="disclaimer-svg" aria-hidden="true">
                <circle cx="12" cy="12" r="10"></circle>
                <line x1="12" y1="16" x2="12" y2="12"></line>
                <line x1="12" y1="8" x2="12.01" y2="8"></line>
            </svg>
            <span>Emotion is a visual expression estimate, not a diagnosis. Frames stay in memory and are never saved.</span>
        </div>
    </article>
    """)

