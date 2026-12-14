from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import pandas as pd
from streamlit.testing.v1 import AppTest

from ui.history_ui import (
    compute_history_stats,
    format_age_group_en_dash,
    render_history_empty_card_html,
    render_history_error_card_html,
    render_history_loading_skeleton_html,
    render_history_records_table_html,
)

APP_PATH = str(Path(__file__).parent.parent / "app.py")


def _sample_guest_rows(count: int = 3):
    now = datetime.now(timezone.utc)
    pred_rows = []
    emo_rows = []
    modes = ["Single Person", "Group Analysis", "Group Analysis"]
    genders = ["Male", "Female", "Female"]
    ages = [23, 17, 20]
    age_groups = ["20-29", "10-19", "20-29"]
    emotions = ["Neutral", None, "Happy"]
    for i in range(count):
        aid = f"ana-{i // 2:03d}" if i % 3 != 0 else f"ana-{i:03d}"
        ts = (now - timedelta(minutes=i)).isoformat()
        mode = modes[i % len(modes)]
        face_idx = 1 if mode == "Single Person" else ((i % 2) + 1)
        pred_rows.append({
            "Analysis ID": f"row-{i:03d}-{aid}",
            "Timestamp": ts,
            "Mode": mode,
            "Face": face_idx,
            "Gender": genders[i % len(genders)],
            "Gender Confidence": "97.5%",
            "Estimated Age": ages[i % len(ages)] + (i % 7),
            "Age Group": age_groups[i % len(age_groups)],
            "Age Confidence": "±3.2 yrs",
            "Model": "AG-44B Hybrid",
            "Model Version": "v2.0",
            "Uncertain": "No",
        })
        emo = emotions[i % len(emotions)]
        if emo:
            emo_rows.append({
                "Analysis ID": f"row-{i:03d}-{aid}",
                "Timestamp": ts,
                "Face": face_idx,
                "Emotion": emo,
                "Confidence (%)": 88.4,
                "Inference": "5-crop TTA",
                "Model": "Emotion CNN",
            })
    return pred_rows, emo_rows


def test_history_pure_helpers_escape_and_format():
    df = pd.DataFrame([
        {
            "Time": "28 Nov 2026, 10:08 PM",
            "Mode": "Single Person",
            "Face": 1,
            "Gender": "Male",
            "Estimated Age": 23,
            "Age Group": "20-29",
            "Emotion": "<script>alert(1)</script>",
        },
        {
            "Time": "28 Nov 2026, 10:09 PM",
            "Mode": "Group Analysis",
            "Face": 2,
            "Gender": "Female",
            "Estimated Age": 17,
            "Age Group": "10-19",
            "Emotion": "Not analyzed",
        },
    ])
    total, single, group = compute_history_stats(df)
    assert (total, single, group) == (2, 1, 1)
    assert format_age_group_en_dash("20-29") == "20\u201329"

    html_out = render_history_records_table_html(df)
    assert "<script>" not in html_out
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_out
    assert "20\u201329" in html_out
    assert "hist-pill-muted" in html_out
    assert "is-male" in html_out and "is-female" in html_out

    assert "hist-empty-card" in render_history_empty_card_html()
    assert "hist-skel-wrap" in render_history_loading_skeleton_html()
    assert "hist-error-card" in render_history_error_card_html()


def _open_guest_history(theme: str = "Light", rows=None, emo_rows=None) -> AppTest:
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    if at.button(key="auth_continue_guest"):
        at.button(key="auth_continue_guest").click().run()
    at.session_state["theme_preference"] = theme
    at.session_state["guest_prediction_history"] = rows if rows is not None else []
    at.session_state["guest_emotion_history"] = emo_rows if emo_rows is not None else []
    at.sidebar.radio(key="navigation_page").set_value("🕘 History").run()
    return at


def test_history_empty_3rows_pagination_staged_filters_and_deletions():
    # 1. 0 rows state (Light)
    at = _open_guest_history("Light", [], [])
    assert len(at.exception) == 0
    assert at.button(key="history_page_prev").disabled
    assert at.button(key="history_page_next").disabled
    assert not any(b.key == "delete_history_all" for b in at.button)

    # 2. 3 rows + staged filter Apply / Reset + Clear filters (Dark & Light)
    rows3, emo3 = _sample_guest_rows(3)
    at = _open_guest_history("Dark", rows3, emo3)
    assert len(at.exception) == 0
    assert any("20\u201329" in m.value for m in at.markdown)
    assert any("Single Person" in m.value for m in at.markdown)

    # Staging a search query must NOT change the displayed count until Apply is pressed
    at.text_input(key="history_search_text").set_value("Female").run()
    assert any(">3<" in m.value.replace(" ", "") or "3</div>" in m.value for m in at.markdown)

    # Click Apply -> filters to 2 Female records
    at.button(key="history_btn_apply").click().run()
    assert len(at.exception) == 0
    assert any("2</div>" in m.value for m in at.markdown)

    # Filter matching 0 rows -> shows Clear filters button -> clicking Clear filters restores 3
    at.text_input(key="history_search_text").set_value("nomatch_xyz").run()
    at.button(key="history_btn_apply").click().run()
    assert any(b.key == "history_btn_clear_filters" for b in at.button)
    at.button(key="history_btn_clear_filters").click().run()
    assert any("3</div>" in m.value for m in at.markdown)

    # 3. 28 rows -> pagination (< Previous / [1] / Next >)
    rows28, emo28 = _sample_guest_rows(28)
    at = _open_guest_history("Light", rows28, emo28)
    assert len(at.exception) == 0
    assert any("Page 1 of 2" in m.value for m in at.markdown)
    assert at.button(key="history_page_prev").disabled
    assert not at.button(key="history_page_next").disabled

    at.button(key="history_page_next").click().run()
    assert any("Page 2 of 2" in m.value for m in at.markdown)
    assert not at.button(key="history_page_prev").disabled
    assert at.button(key="history_page_next").disabled

    at.button(key="history_page_prev").click().run()
    assert any("Page 1 of 2" in m.value for m in at.markdown)

    # Reset restores page 1 cleanly
    at.button(key="history_page_next").click().run()
    at.button(key="history_btn_reset").click().run()
    assert any("Page 1 of 2" in m.value for m in at.markdown)

    # 4. Remove Selected Record two-step confirmation + cancel + delete
    at = _open_guest_history("Light", rows3, emo3)
    at.button(key="delete_history_row").click().run()
    assert len(at.session_state["guest_prediction_history"]) == 3
    assert any(b.key == "history_btn_confirm_delete_row" for b in at.button)

    at.button(key="history_btn_cancel_delete_row").click().run()
    assert len(at.session_state["guest_prediction_history"]) == 3

    at.button(key="delete_history_row").click().run()
    at.button(key="history_btn_confirm_delete_row").click().run()
    assert len(at.session_state["guest_prediction_history"]) == 2

    # 5. Danger Zone Delete All requires confirmation checkbox
    assert at.button(key="delete_history_all").disabled
    at.checkbox(key="delete_history_all_confirm").check().run()
    assert not at.button(key="delete_history_all").disabled
    at.button(key="delete_history_all").click().run()
    assert at.session_state["guest_prediction_history"] == []
    assert at.session_state["guest_emotion_history"] == []
