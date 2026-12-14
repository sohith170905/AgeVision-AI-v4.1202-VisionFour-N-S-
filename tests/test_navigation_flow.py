from pathlib import Path
import pytest
from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).parent.parent / "app.py")


def test_auth_navigation_keeps_only_the_current_form_and_guest_entry():
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()

    def assert_auth_view(mode, fields, buttons):
        assert not at.exception
        assert [field.key for field in at.text_input] == fields
        assert {button.key for button in at.button if button.key} >= set(buttons)
        markers = [str(element.proto.body) for element in at.get("html")]
        assert sum(f'data-auth-ready="{mode}"' in marker for marker in markers) == 1

    signin_fields = ["auth_signin_email_input", "auth_signin_password_input"]
    register_fields = [
        "auth_register_name_input",
        "auth_register_email_input",
        "auth_register_password_input",
        "auth_register_confirm_password_input",
    ]
    signin_buttons = {"auth_continue_guest", "auth_signin_to_register"}
    register_buttons = {"auth_register_back_home", "auth_register_to_signin"}
    assert_auth_view("signin", signin_fields, signin_buttons)
    for return_button in register_buttons:
        at.button(key="auth_signin_to_register").click().run()
        assert_auth_view("register", register_fields, register_buttons)
        assert signin_buttons.isdisjoint(button.key for button in at.button)
        at.button(key=return_button).click().run()
        assert_auth_view("signin", signin_fields, signin_buttons)
        assert register_buttons.isdisjoint(button.key for button in at.button)

    at.button(key="auth_continue_guest").click().run()
    assert not at.exception
    assert at.session_state["guest_mode"]
    assert (signin_buttons | register_buttons).isdisjoint(button.key for button in at.button)


def test_full_navigation_sequence_and_card_buttons():
    """Verify all navigation routes, sub-navigation, and dashboard card buttons.
    
    Guarantees no StreamlitWidgetAlreadyInstantiatedError or duplicate key exceptions.
    """
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()

    # Enter Guest mode if welcome screen is active
    if at.button(key="auth_continue_guest"):
        at.button(key="auth_continue_guest").click().run()

    assert len(at.exception) == 0, f"Exception on startup: {at.exception}"

    # Required sequence: Home -> Analyze -> Home -> Emotion -> Camera -> History -> Settings -> About AI -> Home
    sequence = [
        "🏠 Home",
        "🔍 Analyze",
        "🏠 Home",
        "🎭 Facial Emotion Detection",
        "📷 Live Camera",
        "🕘 History",
        "⚙️ Settings",
        "ℹ️ About AI",
        "🏠 Home",
    ]

    for target in sequence:
        at.sidebar.radio(key="navigation_page").set_value(target).run()
        assert len(at.exception) == 0, f"Exception navigating to {target}: {at.exception}"
        assert at.sidebar.radio(key="navigation_page").value == target

    # --- Test Dashboard Feature Card Buttons ---
    # 1. Analyze Single
    at.sidebar.radio(key="navigation_page").set_value("🏠 Home").run()
    assert len(at.exception) == 0
    at.button(key="btn_fc_single").click().run()
    assert len(at.exception) == 0, f"Exception on btn_fc_single: {at.exception}"
    assert at.sidebar.radio(key="navigation_page").value == "🔍 Analyze"
    assert at.sidebar.radio(key="analysis_mode").value == "Single Person"

    # 2. Analyze Group
    at.sidebar.radio(key="navigation_page").set_value("🏠 Home").run()
    assert len(at.exception) == 0
    at.button(key="btn_fc_group").click().run()
    assert len(at.exception) == 0, f"Exception on btn_fc_group: {at.exception}"
    assert at.sidebar.radio(key="navigation_page").value == "🔍 Analyze"
    assert at.sidebar.radio(key="analysis_mode").value == "Group Analysis"

    # 3. Detect Emotions
    at.sidebar.radio(key="navigation_page").set_value("🏠 Home").run()
    assert len(at.exception) == 0
    at.button(key="btn_fc_emotion").click().run()
    assert len(at.exception) == 0, f"Exception on btn_fc_emotion: {at.exception}"
    assert at.sidebar.radio(key="navigation_page").value == "🎭 Facial Emotion Detection"

    # 4. Open Camera
    at.sidebar.radio(key="navigation_page").set_value("🏠 Home").run()
    assert len(at.exception) == 0
    at.button(key="btn_fc_camera").click().run()
    assert len(at.exception) == 0, f"Exception on btn_fc_camera: {at.exception}"
    assert at.sidebar.radio(key="navigation_page").value == "📷 Live Camera"

    # Verify the 2 standalone hero buttons are completely removed
    at.sidebar.radio(key="navigation_page").set_value("🏠 Home").run()
    assert len(at.exception) == 0
    active_button_keys = [b.key for b in at.button]
    assert "home_hero_analyze_btn" not in active_button_keys, "home_hero_analyze_btn must be removed"
    assert "home_hero_camera_btn" not in active_button_keys, "home_hero_camera_btn must be removed"


def test_repeated_navigation_cycles():
    """Verify stability over repeated navigation cycles without state leakage or loops."""
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    if at.button(key="auth_continue_guest"):
        at.button(key="auth_continue_guest").click().run()

    for cycle in range(3):
        # Home -> Analyze Single -> Analyze Group -> Emotion -> Camera -> Home
        at.sidebar.radio(key="navigation_page").set_value("🏠 Home").run()
        assert len(at.exception) == 0

        at.button(key="btn_fc_single").click().run()
        assert len(at.exception) == 0
        assert at.sidebar.radio(key="navigation_page").value == "🔍 Analyze"
        assert at.sidebar.radio(key="analysis_mode").value == "Single Person"

        at.sidebar.radio(key="analysis_mode").set_value("Group Analysis").run()
        assert len(at.exception) == 0
        assert at.sidebar.radio(key="analysis_mode").value == "Group Analysis"

        at.sidebar.radio(key="navigation_page").set_value("🎭 Facial Emotion Detection").run()
        assert len(at.exception) == 0

        at.sidebar.radio(key="navigation_page").set_value("📷 Live Camera").run()
        assert len(at.exception) == 0

        at.sidebar.radio(key="navigation_page").set_value("🏠 Home").run()
        assert len(at.exception) == 0
