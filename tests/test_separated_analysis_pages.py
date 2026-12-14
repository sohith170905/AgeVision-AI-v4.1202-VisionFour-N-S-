from pathlib import Path
import pytest
from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).parent.parent / "app.py")


def test_separated_analyze_hub_and_subpage_flows():
    """Verify independent workflows, state isolation, and back navigation between

    Analyze Hub, Single Person Analysis, and Group Analysis.
    """
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()

    # Enter Guest mode
    if at.button(key="auth_continue_guest"):
        at.button(key="auth_continue_guest").click().run()

    assert len(at.exception) == 0, f"Exception on startup: {at.exception}"

    # 1. Direct navigation to Analyze in sidebar -> opens Hub
    at.sidebar.radio(key="navigation_page").set_value("🔍 Analyze").run()
    assert len(at.exception) == 0
    assert at.session_state.get("analyze_subpage", "hub") == "hub"

    # Hub should display the two card buttons
    hub_button_keys = [b.key for b in at.button]
    assert "btn_hub_open_single" in hub_button_keys, "Hub must display btn_hub_open_single"
    assert "btn_hub_open_group" in hub_button_keys, "Hub must display btn_hub_open_group"

    # 2. Click Open Single Analysis -> opens Single Person Analysis page
    at.button(key="btn_hub_open_single").click().run()
    assert len(at.exception) == 0
    assert at.session_state.get("analyze_subpage") == "single"
    assert at.session_state.get("analysis_mode") == "Single Person"

    single_button_keys = [b.key for b in at.button]
    assert "single_back_btn" in single_button_keys, "Single page must have single_back_btn"
    assert "btn_run_single_analysis" in single_button_keys, "Single page must have btn_run_single_analysis"
    assert "btn_run_group_analysis" not in single_button_keys, "Single page must NOT have btn_run_group_analysis"

    # 3. Click Back to Analyze on Single page -> returns to Hub
    at.button(key="single_back_btn").click().run()
    assert len(at.exception) == 0
    assert at.session_state.get("analyze_subpage") == "hub"
    hub_button_keys_after_single_back = [b.key for b in at.button]
    assert "btn_hub_open_single" in hub_button_keys_after_single_back
    assert "btn_hub_open_group" in hub_button_keys_after_single_back

    # 4. Click Open Group Analysis -> opens Group Analysis page
    at.button(key="btn_hub_open_group").click().run()
    assert len(at.exception) == 0
    assert at.session_state.get("analyze_subpage") == "group"
    assert at.session_state.get("analysis_mode") == "Group Analysis"

    group_button_keys = [b.key for b in at.button]
    assert "group_back_btn" in group_button_keys, "Group page must have group_back_btn"
    assert "btn_run_group_analysis" in group_button_keys, "Group page must have btn_run_group_analysis"
    assert "btn_run_single_analysis" not in group_button_keys, "Group page must NOT have btn_run_single_analysis"

    # 5. Click Back to Analyze on Group page -> returns to Hub
    at.button(key="group_back_btn").click().run()
    assert len(at.exception) == 0
    assert at.session_state.get("analyze_subpage") == "hub"
    hub_button_keys_after_group_back = [b.key for b in at.button]
    assert "btn_hub_open_single" in hub_button_keys_after_group_back
    assert "btn_hub_open_group" in hub_button_keys_after_group_back

    # 6. From Home page, clicking Feature Card Single -> opens Single Person Analysis directly
    at.sidebar.radio(key="navigation_page").set_value("🏠 Home").run()
    assert len(at.exception) == 0
    at.button(key="btn_fc_single").click().run()
    assert len(at.exception) == 0
    assert at.session_state.get("navigation_page") == "🔍 Analyze"
    assert at.session_state.get("analyze_subpage") == "single"
    assert at.session_state.get("analysis_mode") == "Single Person"

    # 7. From Home page, clicking Feature Card Group -> opens Group Analysis directly
    at.sidebar.radio(key="navigation_page").set_value("🏠 Home").run()
    assert len(at.exception) == 0
    at.button(key="btn_fc_group").click().run()
    assert len(at.exception) == 0
    assert at.session_state.get("navigation_page") == "🔍 Analyze"
    assert at.session_state.get("analyze_subpage") == "group"
    assert at.session_state.get("analysis_mode") == "Group Analysis"
