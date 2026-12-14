"""UI styling and component helpers."""

from ui.face_select import (
    LOW_CONFIDENCE_THRESHOLD,
    annotate_faces_image,
    clean_html_string,
    generate_face_crop,
    image_to_base64_data_uri,
    render_camera_snapshot_card,
    render_emotion_empty_preview_card,
    render_emotion_preview_card,
    render_emotion_results_view,
    render_horizontal_emotion_bars_html,
    render_emotion_result_card_html,
    render_html_block,
    sort_faces_left_to_right,
)

__all__ = [
    "LOW_CONFIDENCE_THRESHOLD",
    "annotate_faces_image",
    "clean_html_string",
    "generate_face_crop",
    "image_to_base64_data_uri",
    "render_camera_snapshot_card",
    "render_emotion_empty_preview_card",
    "render_emotion_preview_card",
    "render_emotion_results_view",
    "render_horizontal_emotion_bars_html",
    "render_emotion_result_card_html",
    "render_html_block",
    "sort_faces_left_to_right",
]
