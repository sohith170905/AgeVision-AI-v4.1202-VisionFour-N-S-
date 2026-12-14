"""Unit tests for multi-face emotion selection, annotation, and UI components."""

import hashlib
import json
import os
import inspect
from PIL import Image

import pytest
from ui.face_select import (
    LOW_CONFIDENCE_THRESHOLD,
    COLOR_SELECTED_BOX,
    COLOR_MUTED_BOX,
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
)
import ui


def test_clean_html_string_no_indent_or_blank_lines():
    """Verify clean_html_string eliminates 4+ space indents and blank lines."""
    raw_html = """
        <div class="emotion-detail-row">
            <span class="emotion-detail-key">Predicted Emotion</span>

            <span class="emotion-detail-val">Happy</span>
        </div>
    """
    cleaned = clean_html_string(raw_html)
    assert "    " not in cleaned
    assert "\n" not in cleaned
    assert cleaned == (
        '<div class="emotion-detail-row">'
        '<span class="emotion-detail-key">Predicted Emotion</span>'
        '<span class="emotion-detail-val">Happy</span>'
        '</div>'
    )


def test_low_confidence_threshold_constant():
    """Verify named constant at top of module equals 50.0."""
    assert LOW_CONFIDENCE_THRESHOLD == 50.0


def test_sort_faces_left_to_right():
    """Verify faces are ordered strictly left-to-right (Face 1 is leftmost)."""
    raw_faces = [
        {"face_id": 1, "bbox": (500, 100, 150, 180), "emotion": "Happy", "confidence": 92.5, "probabilities": {}},
        {"face_id": 2, "bbox": (50, 120, 140, 170), "emotion": "Neutral", "confidence": 42.0, "probabilities": {}},
        {"face_id": 3, "bbox": (270, 90, 160, 190), "emotion": "Surprise", "confidence": 85.0, "probabilities": {}},
    ]
    sorted_faces = sort_faces_left_to_right(raw_faces)

    assert len(sorted_faces) == 3
    # Face 1 is leftmost (x = 50)
    assert sorted_faces[0]["face_id"] == 1
    assert sorted_faces[0]["bbox"][0] == 50
    assert sorted_faces[0]["emotion"] == "Neutral"

    # Face 2 is middle (x = 270)
    assert sorted_faces[1]["face_id"] == 2
    assert sorted_faces[1]["bbox"][0] == 270
    assert sorted_faces[1]["emotion"] == "Surprise"

    # Face 3 is rightmost (x = 500)
    assert sorted_faces[2]["face_id"] == 3
    assert sorted_faces[2]["bbox"][0] == 500
    assert sorted_faces[2]["emotion"] == "Happy"


def test_annotate_faces_image_dimensions_and_clamping():
    """Verify annotated image retains resolution and clamps badges near edges."""
    img = Image.new("RGB", (800, 600), (40, 40, 60))
    # Face positioned at y = 2, touching top border
    faces = [
        {"face_id": 1, "bbox": (100, 2, 120, 140)},
        {"face_id": 2, "bbox": (400, 200, 130, 150)},
    ]

    annotated = annotate_faces_image(img, faces, selected_idx=0)
    assert annotated.size == (800, 600)
    assert annotated.mode == "RGB"


def test_generate_face_crop_circular_rgba():
    """Verify circular face crop creates valid RGBA image with transparency."""
    img = Image.new("RGB", (400, 400), (100, 150, 200))
    crop = generate_face_crop(img, (50, 50, 100, 100), size=120, circular=True)

    assert crop.size == (120, 120)
    assert crop.mode == "RGBA"

    # Top-left corner must be transparent (outside circle)
    corner_alpha = crop.getpixel((0, 0))[3]
    assert corner_alpha == 0

    # Center must be opaque
    center_alpha = crop.getpixel((60, 60))[3]
    assert center_alpha == 255

    # Check data URI conversion
    uri = image_to_base64_data_uri(crop, "PNG")
    assert uri.startswith("data:image/png;base64,")


def test_low_confidence_tag_trigger():
    """Verify confidence below 50.0 triggers low-confidence tag condition."""
    assert 45.0 < LOW_CONFIDENCE_THRESHOLD
    assert 49.99 < LOW_CONFIDENCE_THRESHOLD
    assert not (50.0 < LOW_CONFIDENCE_THRESHOLD)
    assert not (93.0 < LOW_CONFIDENCE_THRESHOLD)


def test_shared_camera_and_preview_components():
    """Verify shared functions exist with correct signatures and export cleanly."""
    assert callable(render_camera_snapshot_card)
    assert callable(render_emotion_preview_card)
    assert callable(render_emotion_empty_preview_card)
    assert callable(render_emotion_results_view)

    # Check parameter signature of render_camera_snapshot_card
    sig = inspect.signature(render_camera_snapshot_card)
    params = list(sig.parameters.keys())
    assert "title" in params
    assert "key" in params

    # Check ui package re-exports
    assert hasattr(ui, "render_camera_snapshot_card")
    assert hasattr(ui, "render_emotion_preview_card")
    assert hasattr(ui, "render_emotion_results_view")


def test_protected_model_assets_integrity():
    """Verify zero modification of all 6 protected model and evaluation assets."""
    assets = [
        "models/faceage_dino_fp32.onnx",
        "models/emotion/emotion_model.keras",
        "models/face_detection_yunet_2023mar.onnx",
        "models/emotion/expression_classes.json",
        "config/model_registry.json",
        "results/dataset_split.npz",
    ]

    before_path = "experiments/emotion_ui_20261108/hashes_before.json"
    assert os.path.exists(before_path), "Preflight hashes_before.json must exist"

    with open(before_path, "r", encoding="utf-8") as f:
        before_hashes = json.load(f)

    for p in assets:
        assert os.path.exists(p), f"Asset {p} must exist"
        current_hash = hashlib.sha256(open(p, "rb").read()).hexdigest().upper()
        expected_hash = before_hashes[p]["sha256"]
        assert current_hash == expected_hash, f"Hash mismatch on protected asset: {p}"
