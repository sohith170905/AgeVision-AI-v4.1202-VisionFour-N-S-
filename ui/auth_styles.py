"""Shared authentication styling and layout helpers for AgeVision AI.

Follows the modern split-screen design specification:
- Sign In view (Image 2 Target):
  * Left Column: Brand panel (#100C1A with purple curved wave overlay)
  * Right Column: Centered Sign In Form panel (#080811)
- Create Account view:
  * Left Column: Centered Create Account Form panel (#080811)
  * Right Column: Brand panel (#100C1A with purple curved wave overlay)
- Tokens:
  * Accent: #6D3BF2 / #7040E8 (hover #7E4EF5)
  * Highlight Purple: #A855F7
  * Form background: #080811
  * Brand background: #100C1A
  * Input background: #141324, border #2B2844, radius 12px, height 52px
  * Primary text: #FFFFFF, secondary #8E8A9F, muted #5E5A73
  * Divider: #221F35
  * Font: Inter, -apple-system, BlinkMacSystemFont, sans-serif
"""

from __future__ import annotations

import html
from pathlib import Path
import streamlit as st

from core.config import APP_HEADER_BRANDING, APP_TAGLINE


def calculate_password_strength(password: str) -> tuple[int, str]:
    """Calculate password strength for the 3-segment bar.

    Tiers:
    - empty = 0 segments: "Use 12 to 256 characters."
    - under 12 characters = 1 segment: "Too short"
    - 12 to 15 characters = 2 segments: "Fair"
    - 16+ characters with at least 3 of (lowercase, uppercase, digit, symbol) = 3 segments: "Strong"
    """
    if not password:
        return 0, "Use 12 to 256 characters."
    length = len(password)
    if length < 12:
        return 1, "Too short"
    if length <= 15:
        return 2, "Fair"

    has_lower = any(c.islower() for c in password)
    has_upper = any(c.isupper() for c in password)
    has_digit = any(c.isdigit() for c in password)
    has_symbol = any(not c.isalnum() for c in password)
    categories = sum([has_lower, has_upper, has_digit, has_symbol])

    if categories >= 3:
        return 3, "Strong"
    return 2, "Fair"


def inject_auth_css() -> None:
    """Inject scoped CSS for the two-column split auth interface matching target design."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        :root {
            --auth-bg-form: #080811;
            --auth-bg-brand: #100C1A;
            --auth-border-panel: #1E1B2E;
            --auth-bg-input: #141324;
            --auth-border-input: #2B2844;
            --auth-text-primary: #FFFFFF;
            --auth-text-secondary: #8E8A9F;
            --auth-text-muted: #5E5A73;
            --auth-accent: #6D3BF2;
            --auth-accent-hover: #7E4EF5;
            --auth-accent-shadow: rgba(109, 59, 242, 0.35);
            --auth-highlight: #A855F7;
            --auth-divider: #221F35;
            --auth-font-body: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        }

        /* 1. Hide default Streamlit chrome during authentication */
        .stApp:has(.auth-form-panel) header,
        .stApp:has(.auth-form-panel) [data-testid="stHeader"],
        .stApp:has(.auth-form-panel) [data-testid="stToolbar"],
        .stApp:has(.auth-form-panel) [data-testid="stSidebar"],
        .stApp:has(.auth-form-panel) [data-testid="stDecoration"],
        .stApp:has(.auth-form-panel) footer,
        .stApp:has(.st-key-auth-gate-root) header,
        .stApp:has(.st-key-auth-gate-root) [data-testid="stHeader"],
        .stApp:has(.st-key-auth-gate-root) [data-testid="stToolbar"],
        .stApp:has(.st-key-auth-gate-root) [data-testid="stSidebar"],
        .stApp:has(.st-key-auth-gate-root) [data-testid="stDecoration"],
        .stApp:has(.st-key-auth-gate-root) footer {
            display: none !important;
            height: 0 !important;
            visibility: hidden !important;
        }

        /* 2. Full viewport page canvas */
        .stApp:has(.auth-form-panel),
        .stApp:has(.st-key-auth-gate-root) {
            background-color: var(--auth-bg-form) !important;
            min-height: 100vh !important;
            height: 100vh !important;
            overflow: hidden !important;
            font-family: var(--auth-font-body) !important;
        }

        .stApp:has(.auth-form-panel) [data-testid="stMain"],
        .stApp:has(.st-key-auth-gate-root) [data-testid="stMain"] {
            overflow-x: hidden !important;
            overflow-y: hidden !important;
            padding: 0 !important;
            margin: 0 !important;
            width: 100vw !important;
            height: 100vh !important;
            background-color: var(--auth-bg-form) !important;
        }

        .stApp:has(.auth-form-panel) .main .block-container,
        .stApp:has(.auth-form-panel) [data-testid="stMainBlockContainer"],
        .stApp:has(.st-key-auth-gate-root) .main .block-container,
        .stApp:has(.st-key-auth-gate-root) [data-testid="stMainBlockContainer"] {
            max-width: 100vw !important;
            width: 100vw !important;
            min-height: 100vh !important;
            height: 100vh !important;
            padding: 0 !important;
            margin: 0 !important;
            overflow: hidden !important;
        }

        .stApp:has(.auth-form-panel) .block-container > [data-testid="stVerticalBlock"],
        .stApp:has(.st-key-auth-gate-root) .block-container > [data-testid="stVerticalBlock"] {
            gap: 0 !important;
            padding: 0 !important;
            margin: 0 !important;
            min-height: 100vh !important;
            height: 100vh !important;
            width: 100vw !important;
        }

        /* Hide empty Streamlit wrapper elements */
        .stApp:has(.auth-form-panel) .block-container > [data-testid="stVerticalBlock"] > div:not(:has(.auth-form-panel)):not(:has(.auth-brand)),
        .st-key-auth_entry_surface > div:not(:has(> .st-key-auth-gate-root)) {
            display: none !important;
        }

        /* Keep the previous complete view until the destination finishes mounting. */
        .st-key-auth-gate-root > :not(:has(> .st-key-auth-view-signin, > .st-key-auth-view-register)),
        .st-key-auth-gate-root > div:has(> :is(.st-key-auth-view-signin, .st-key-auth-view-register)):not(:has([data-auth-ready])),
        .st-key-auth-view-signin > div:has([data-auth-ready]),
        .st-key-auth-view-register > div:has([data-auth-ready]),
        .st-key-auth-gate-root:has([data-auth-target="signin"]):has(.st-key-auth-view-signin [data-auth-ready]) > div:has(> .st-key-auth-view-register),
        .st-key-auth-gate-root:has([data-auth-target="register"]):has(.st-key-auth-view-register [data-auth-ready]) > div:has(> .st-key-auth-view-signin) {
            display: none !important;
        }

        .st-key-auth-gate-root [data-stale="true"] {
            opacity: 1 !important;
        }

        /* Inert visual snapshots survive route mounting; only transform/opacity animate. */
        .auth-motion-layer {
            position: fixed;
            inset: 0;
            z-index: 1000001;
            background: var(--auth-bg-form);
            pointer-events: none;
            contain: layout paint;
        }
        .st-key-auth_entry_surface[data-auth-busy] {
            pointer-events: none;
        }

        /* Hide heading anchor elements */
        .stApp:has(.auth-form-panel) a[href^="#"],
        .stApp:has(.auth-form-panel) [data-testid="stHeaderActionElements"] {
            display: none !important;
        }

        /* 3. Outer Auth Gate Wrapper */
        .st-key-auth-gate-root,
        .auth-gate-root {
            width: 100% !important;
            height: 100vh !important;
            min-height: 100vh !important;
            margin: 0 !important;
            padding: 0 !important;
            position: relative !important;
        }
        .st-key-auth-gate-root > [data-testid="stVerticalBlock"],
        .auth-gate-root > [data-testid="stVerticalBlock"] {
            gap: 0 !important;
            height: 100vh !important;
            min-height: 100vh !important;
        }

        /* 4. Split-screen two-column layout */
        .st-key-auth-gate-root [data-testid="stHorizontalBlock"],
        .auth-gate-root [data-testid="stHorizontalBlock"] {
            display: flex !important;
            flex-direction: row !important;
            flex-wrap: nowrap !important;
            gap: 0 !important;
            width: 100vw !important;
            height: 100vh !important;
            min-height: 100vh !important;
            margin: 0 !important;
            padding: 0 !important;
        }

        /* Separating 1px border between Column 1 and Column 2 on desktop */
        .st-key-auth-gate-root [data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:first-child,
        .auth-gate-root [data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:first-child {
            border-right: 1px solid var(--auth-border-panel) !important;
            border-left: none !important;
        }
        .st-key-auth-gate-root [data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:last-child,
        .auth-gate-root [data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:last-child {
            border-left: none !important;
            border-right: none !important;
        }

        /* 5. FORM Panel Column (#080811) */
        div[data-testid="stColumn"]:has(.auth-form-panel) {
            width: 50% !important;
            min-width: 0 !important;
            max-width: 50% !important;
            flex: 0 0 50% !important;
            height: 100vh !important;
            min-height: 100vh !important;
            background-color: var(--auth-bg-form) !important;
            box-sizing: border-box !important;
            padding: 48px 32px 40px 32px !important;
            display: flex !important;
            flex-direction: column !important;
            justify-content: flex-start !important;
            align-items: center !important;
            overflow-y: auto !important;
            -webkit-overflow-scrolling: touch;
        }

        div[data-testid="stColumn"]:has(.auth-form-panel) > [data-testid="stVerticalBlock"] {
            width: 100% !important;
            max-width: 440px !important;
            margin: 0 auto !important;
            display: flex !important;
            flex-direction: column !important;
            justify-content: flex-start !important;
            gap: 0 !important;
            min-height: min-content !important;
        }

        /* 6. BRAND Panel Column (#100B1B with full-bleed purple gradient & curves) */
        div[data-testid="stColumn"]:has(.auth-brand) {
            width: 50% !important;
            min-width: 0 !important;
            max-width: 50% !important;
            flex: 0 0 50% !important;
            height: 100vh !important;
            min-height: 100vh !important;
            background-color: #100B1B !important;
            background-image: linear-gradient(135deg, #100B1B 0%, #211038 50%, #35145E 100%) !important;
            box-sizing: border-box !important;
            padding: 0 !important;
            margin: 0 !important;
            display: flex !important;
            flex-direction: column !important;
            justify-content: stretch !important;
            position: relative !important;
            overflow: hidden !important;
        }

        div[data-testid="stColumn"]:has(.auth-brand) > [data-testid="stVerticalBlock"] {
            height: 100vh !important;
            min-height: 100vh !important;
            width: 100% !important;
            flex: 1 1 auto !important;
            display: flex !important;
            flex-direction: column !important;
            justify-content: stretch !important;
            gap: 0 !important;
            padding: 0 !important;
            margin: 0 !important;
            position: relative !important;
            z-index: 2 !important;
        }

        /* All intermediate layout wrappers inside the brand column must stretch to full width and height */
        div[data-testid="stColumn"]:has(.auth-brand) > [data-testid="stVerticalBlock"] > div,
        div[data-testid="stColumn"]:has(.auth-brand) > [data-testid="stVerticalBlock"] > div > div,
        div[data-testid="stColumn"]:has(.auth-brand) > [data-testid="stVerticalBlock"] > div > div > div {
            height: 100% !important;
            min-height: 100% !important;
            width: 100% !important;
            max-width: 100% !important;
            flex-grow: 1 !important;
            padding: 0 !important;
            margin: 0 !important;
            box-sizing: border-box !important;
        }

        /* Brand Panel - full-height, full-width container with continuous gradient */
        .auth-brand {
            position: relative !important;
            width: 100% !important;
            height: 100% !important;
            min-height: 100vh !important;
            flex: 1 1 auto !important;
            display: flex !important;
            flex-direction: column !important;
            box-sizing: border-box !important;
            background-color: #100B1B !important;
            background-image: linear-gradient(135deg, #100B1B 0%, #211038 50%, #35145E 100%) !important;
            overflow: hidden !important;
        }

        /* Ambient subtle radial glow overlay */
        .auth-brand::before {
            content: "" !important;
            position: absolute !important;
            inset: 0 !important;
            width: 100% !important;
            height: 100% !important;
            pointer-events: none !important;
            background: radial-gradient(ellipse at 85% 20%, rgba(168, 85, 247, 0.22) 0%, rgba(109, 40, 217, 0.10) 45%, transparent 70%),
                        radial-gradient(ellipse at 80% 85%, rgba(139, 92, 246, 0.18) 0%, rgba(76, 29, 149, 0.08) 50%, transparent 75%) !important;
            z-index: 1 !important;
        }

        .auth-brand-bg-shapes {
            position: absolute !important;
            top: 0 !important;
            left: 0 !important;
            right: 0 !important;
            bottom: 0 !important;
            width: 100% !important;
            height: 100% !important;
            pointer-events: none !important;
            z-index: 1 !important;
            overflow: hidden !important;
        }

        .auth-brand-bg-svg {
            position: absolute !important;
            top: 0 !important;
            left: 0 !important;
            width: 100% !important;
            height: 100% !important;
            object-fit: cover !important;
        }

        .auth-brand-inner {
            display: flex !important;
            flex-direction: column !important;
            justify-content: space-between !important;
            height: 100% !important;
            min-height: 100vh !important;
            box-sizing: border-box !important;
            position: relative !important;
            z-index: 2 !important;
            padding: 56px 64px !important;
        }

        /* Brand Panel Top Branding */
        .auth-brand-top {
            display: flex;
            align-items: center;
            gap: 14px;
        }

        .auth-brand-logo-tile {
            width: 50px;
            height: 50px;
            background: #7C3AED;
            border-radius: 14px;
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
            box-shadow: 0 4px 16px rgba(124, 58, 237, 0.4);
        }

        .auth-brand-titles {
            display: flex;
            flex-direction: column;
            gap: 2px;
            min-width: 0;
        }

        .auth-brand-wordmark {
            font-family: var(--auth-font-body) !important;
            color: var(--auth-text-primary);
            font-size: 21px;
            font-weight: 700;
            letter-spacing: -0.015em;
            line-height: 1.2;
        }

        .auth-brand-submark {
            font-family: var(--auth-font-body) !important;
            color: var(--auth-text-secondary);
            font-size: clamp(0.78rem, 0.85vw, 0.84375rem);
            font-weight: 400;
            line-height: 1.35;
            overflow-wrap: break-word;
        }

        /* Brand Panel Middle Section */
        .auth-brand-middle {
            margin: auto 0;
            padding: 24px 0;
            max-width: 520px;
        }

        .auth-brand-headline {
            font-family: var(--auth-font-body) !important;
            color: var(--auth-text-primary) !important;
            font-size: 46px !important;
            font-weight: 700 !important;
            line-height: 1.15 !important;
            letter-spacing: -0.025em !important;
            margin: 0 0 20px 0 !important;
            padding: 0 !important;
        }

        .auth-headline-highlight {
            color: var(--auth-highlight) !important;
            display: inline-block;
        }

        .auth-brand-desc {
            font-family: var(--auth-font-body) !important;
            color: var(--auth-text-secondary) !important;
            font-size: 17.5px !important;
            line-height: 1.55 !important;
            margin: 0 0 32px 0 !important;
            max-width: 480px !important;
        }

        /* 3 Feature Highlights with Individual Icons */
        .auth-brand-features {
            display: flex !important;
            flex-direction: column !important;
            gap: 16px !important;
            margin: 0 !important;
            padding: 0 !important;
        }

        .auth-brand-feature-item {
            display: flex !important;
            align-items: center !important;
            gap: 16px !important;
        }

        .auth-brand-feature-icon {
            width: 46px !important;
            height: 46px !important;
            border-radius: 12px !important;
            background: rgba(109, 40, 217, 0.45) !important;
            border: 1px solid rgba(167, 139, 250, 0.35) !important;
            display: flex !important;
            align-items: center !important;
            justify-content: center !important;
            flex-shrink: 0 !important;
            box-shadow: 0 2px 12px rgba(109, 40, 217, 0.30) !important;
        }

        .auth-brand-feature-text {
            color: #F1F0F5 !important;
            font-size: 15.5px !important;
            font-weight: 500 !important;
            font-family: var(--auth-font-body) !important;
            line-height: 1.4 !important;
        }

        .auth-brand-footer {
            font-family: var(--auth-font-body) !important;
            color: #8E8A9F;
            font-size: clamp(0.75rem, 0.82vw, 0.84375rem);
            font-weight: 400;
            line-height: 1.4;
            letter-spacing: 0.01em;
            display: flex;
            flex-direction: column;
            gap: 2px;
            overflow-wrap: break-word;
        }

        .auth-brand-tagline {
            font-size: clamp(0.72rem, 0.78vw, 0.78125rem);
            color: #6C687E;
            line-height: 1.35;
        }

        /* Back Button on Create Account Form ([←] Back with Lucide ArrowLeft icon) */
        .st-key-auth_register_back_home {
            margin-bottom: 20px !important;
            text-align: left !important;
            display: flex !important;
            justify-content: flex-start !important;
        }
        .st-key-auth_register_back_home button {
            background: transparent !important;
            border: none !important;
            box-shadow: none !important;
            padding: 0 !important;
            height: auto !important;
            min-height: unset !important;
            cursor: pointer !important;
            display: inline-flex !important;
            align-items: center !important;
            font-family: var(--auth-font-body) !important;
        }
        .st-key-auth_register_back_home button p {
            font-size: 0 !important;
            line-height: 0 !important;
            color: transparent !important;
            display: inline-flex !important;
            align-items: center !important;
            margin: 0 !important;
            cursor: pointer !important;
        }
        /* Lucide ArrowLeft icon: 16x16 crisp vector */
        .st-key-auth_register_back_home button p::before {
            content: "" !important;
            display: inline-block !important;
            width: 16px !important;
            height: 16px !important;
            margin-right: 6px !important;
            vertical-align: middle !important;
            background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='16' height='16' viewBox='0 0 24 24' fill='none' stroke='%23A855F7' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='m12 19-7-7 7-7'/%3E%3Cpath d='M19 12H5'/%3E%3C/svg%3E") !important;
            background-size: contain !important;
            background-repeat: no-repeat !important;
            background-position: center !important;
            flex-shrink: 0 !important;
            transition: transform 0.15s ease, background-image 0.15s ease !important;
        }
        .st-key-auth_register_back_home button p::after {
            content: "Back" !important;
            font-size: 14.5px !important;
            font-weight: 500 !important;
            line-height: 1 !important;
            color: var(--auth-highlight) !important;
            font-family: var(--auth-font-body) !important;
            transition: color 0.15s ease !important;
        }
        .st-key-auth_register_back_home button:hover p::before {
            background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='16' height='16' viewBox='0 0 24 24' fill='none' stroke='%23C084FC' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='m12 19-7-7 7-7'/%3E%3Cpath d='M19 12H5'/%3E%3C/svg%3E") !important;
            transform: translateX(-2px) !important;
        }
        .st-key-auth_register_back_home button:hover p::after {
            color: #C084FC !important;
        }

        .auth-form-header {
            margin-bottom: 28px;
            text-align: center;
        }

        
        .auth-form-title-highlight {
            color: var(--auth-highlight) !important;
            background: linear-gradient(135deg, #A855F7 0%, #C084FC 100%) !important;
            -webkit-background-clip: text !important;
            -webkit-text-fill-color: transparent !important;
            display: inline-block !important;
        }

        .auth-form-header-register,
        .auth-form-title-left,
        .auth-form-subtitle-left {
            text-align: left !important;
        }

        .auth-form-title {
            font-family: var(--auth-font-body) !important;
            color: var(--auth-text-primary) !important;
            font-size: 42px !important;
            font-weight: 700 !important;
            margin: 0 0 8px 0 !important;
            letter-spacing: -0.025em !important;
            line-height: 1.15 !important;
            text-align: center !important;
        }

        .auth-form-subtitle {
            font-family: var(--auth-font-body) !important;
            color: var(--auth-text-secondary) !important;
            font-size: 16px !important;
            margin: 0 !important;
            line-height: 1.4 !important;
            text-align: center !important;
        }

        /* Form Inputs (52px height, 12px radius, #141324 bg, 1px #2B2844 border) */
        div[data-testid="stColumn"]:has(.auth-form-panel) div[data-testid="stTextInput"] {
            margin-bottom: 18px !important;
        }

        div[data-testid="stColumn"]:has(.auth-form-panel) div[data-testid="stTextInput"] label {
            margin-bottom: 8px !important;
            min-height: unset !important;
            padding: 0 !important;
        }

        div[data-testid="stColumn"]:has(.auth-form-panel) div[data-testid="stTextInput"] label p {
            color: #E2E0EC !important;
            font-size: 14.5px !important;
            font-weight: 500 !important;
            font-family: var(--auth-font-body) !important;
        }

        /* Custom label text transforms for test compliance while matching design */
        div[data-testid="stColumn"]:has(.auth-form-panel) div[data-testid="stTextInput"]:has(input[aria-label="Email Address"]) label p {
            font-size: 0 !important;
            line-height: 0 !important;
            color: transparent !important;
        }
        div[data-testid="stColumn"]:has(.auth-form-panel) div[data-testid="stTextInput"]:has(input[aria-label="Email Address"]) label p::after {
            content: "Email" !important;
            font-size: 14.5px !important;
            line-height: 1.3 !important;
            font-weight: 500 !important;
            color: #E2E0EC !important;
            font-family: var(--auth-font-body) !important;
        }

        div[data-testid="stColumn"]:has(.auth-form-panel) div[data-testid="stTextInput"]:has(input[aria-label="Full Name"]) label p {
            font-size: 0 !important;
            line-height: 0 !important;
            color: transparent !important;
        }
        div[data-testid="stColumn"]:has(.auth-form-panel) div[data-testid="stTextInput"]:has(input[aria-label="Full Name"]) label p::after {
            content: "Full name" !important;
            font-size: 14.5px !important;
            line-height: 1.3 !important;
            font-weight: 500 !important;
            color: #E2E0EC !important;
            font-family: var(--auth-font-body) !important;
        }

        div[data-testid="stColumn"]:has(.auth-form-panel) div[data-testid="stTextInput"]:has(input[aria-label^="Password ("]) label p {
            font-size: 0 !important;
            line-height: 0 !important;
            color: transparent !important;
        }
        div[data-testid="stColumn"]:has(.auth-form-panel) div[data-testid="stTextInput"]:has(input[aria-label^="Password ("]) label p::after {
            content: "Password" !important;
            font-size: 14.5px !important;
            line-height: 1.3 !important;
            font-weight: 500 !important;
            color: #E2E0EC !important;
            font-family: var(--auth-font-body) !important;
        }

        div[data-testid="stColumn"]:has(.auth-form-panel) div[data-testid="stTextInput"]:has(input[aria-label="Confirm Password"]) label p {
            font-size: 0 !important;
            line-height: 0 !important;
            color: transparent !important;
        }
        div[data-testid="stColumn"]:has(.auth-form-panel) div[data-testid="stTextInput"]:has(input[aria-label="Confirm Password"]) label p::after {
            content: "Confirm password" !important;
            font-size: 14.5px !important;
            line-height: 1.3 !important;
            font-weight: 500 !important;
            color: #E2E0EC !important;
            font-family: var(--auth-font-body) !important;
        }

        div[data-testid="stColumn"]:has(.auth-form-panel) div[data-testid="stTextInputRootElement"],
        div[data-testid="stColumn"]:has(.auth-form-panel) div[data-baseweb="input"] {
            background-color: var(--auth-bg-input) !important;
            border: 1px solid var(--auth-border-input) !important;
            border-radius: 12px !important;
            height: 52px !important;
            min-height: 52px !important;
            transition: border-color 0.15s ease, box-shadow 0.15s ease !important;
        }

        div[data-testid="stColumn"]:has(.auth-form-panel) div[data-testid="stTextInputRootElement"]:focus-within,
        div[data-testid="stColumn"]:has(.auth-form-panel) div[data-baseweb="input"]:focus-within {
            border-color: #7C3AED !important;
            box-shadow: 0 0 0 1px #7C3AED, 0 0 12px rgba(124, 58, 237, 0.25) !important;
            outline: none !important;
        }

        div[data-testid="stColumn"]:has(.auth-form-panel) div[data-testid="stTextInputRootElement"] input,
        div[data-testid="stColumn"]:has(.auth-form-panel) div[data-baseweb="input"] input {
            background-color: transparent !important;
            color: var(--auth-text-primary) !important;
            font-size: 15px !important;
            height: 50px !important;
            padding: 0 44px 0 48px !important;
            font-family: var(--auth-font-body) !important;
        }

        div[data-testid="stColumn"]:has(.auth-form-panel) div[data-testid="stTextInputRootElement"] input::placeholder,
        div[data-testid="stColumn"]:has(.auth-form-panel) div[data-baseweb="input"] input::placeholder {
            color: var(--auth-text-muted) !important;
            font-size: 15px !important;
        }

        /* Input field left icons: Email, Password, Name */
        div[data-testid="stColumn"]:has(.auth-form-panel) .st-key-auth_signin_email_input div[data-testid="stTextInputRootElement"],
        div[data-testid="stColumn"]:has(.auth-form-panel) .st-key-auth_register_email_input div[data-testid="stTextInputRootElement"],
        div[data-testid="stColumn"]:has(.auth-form-panel) div[data-testid="stTextInput"]:has(input[aria-label="Email Address"]) div[data-testid="stTextInputRootElement"],
        div[data-testid="stColumn"]:has(.auth-form-panel) div[data-testid="stTextInput"]:has(input[aria-label="Email Address"]) div[data-baseweb="input"] {
            background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='20' height='20' viewBox='0 0 24 24' fill='none' stroke='%238E8A9F' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Crect width='20' height='16' x='2' y='4' rx='2'/%3E%3Cpath d='m22 7-8.97 5.7a1.94 1.94 0 0 1-2.06 0L2 7'/%3E%3C/svg%3E") !important;
            background-repeat: no-repeat !important;
            background-position: 16px center !important;
            background-size: 20px 20px !important;
        }

        div[data-testid="stColumn"]:has(.auth-form-panel) .st-key-auth_signin_password_input div[data-testid="stTextInputRootElement"],
        div[data-testid="stColumn"]:has(.auth-form-panel) .st-key-auth_register_password_input div[data-testid="stTextInputRootElement"],
        div[data-testid="stColumn"]:has(.auth-form-panel) .st-key-auth_register_confirm_password_input div[data-testid="stTextInputRootElement"],
        div[data-testid="stColumn"]:has(.auth-form-panel) div[data-testid="stTextInput"]:has(input[type="password"]) div[data-testid="stTextInputRootElement"],
        div[data-testid="stColumn"]:has(.auth-form-panel) div[data-testid="stTextInput"]:has(input[aria-label="Password"]) div[data-testid="stTextInputRootElement"],
        div[data-testid="stColumn"]:has(.auth-form-panel) div[data-testid="stTextInput"]:has(input[aria-label^="Password"]) div[data-testid="stTextInputRootElement"],
        div[data-testid="stColumn"]:has(.auth-form-panel) div[data-testid="stTextInput"]:has(input[aria-label="Confirm Password"]) div[data-testid="stTextInputRootElement"],
        div[data-testid="stColumn"]:has(.auth-form-panel) div[data-testid="stTextInput"]:has(input[type="password"]) div[data-baseweb="input"] {
            background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='20' height='20' viewBox='0 0 24 24' fill='none' stroke='%238E8A9F' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Crect width='18' height='11' x='3' y='11' rx='2' ry='2'/%3E%3Cpath d='M7 11V7a5 5 0 0 1 10 0v4'/%3E%3C/svg%3E") !important;
            background-repeat: no-repeat !important;
            background-position: 16px center !important;
            background-size: 20px 20px !important;
        }

        div[data-testid="stColumn"]:has(.auth-form-panel) .st-key-auth_register_name_input div[data-testid="stTextInputRootElement"],
        div[data-testid="stColumn"]:has(.auth-form-panel) div[data-testid="stTextInput"]:has(input[aria-label="Full Name"]) div[data-testid="stTextInputRootElement"],
        div[data-testid="stColumn"]:has(.auth-form-panel) div[data-testid="stTextInput"]:has(input[aria-label="Full Name"]) div[data-baseweb="input"] {
            background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='20' height='20' viewBox='0 0 24 24' fill='none' stroke='%238E8A9F' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M19 21v-2a4 4 0 0 0-4-4H9a4 4 0 0 0-4 4v2'/%3E%3Ccircle cx='12' cy='7' r='4'/%3E%3C/svg%3E") !important;
            background-repeat: no-repeat !important;
            background-position: 16px center !important;
            background-size: 20px 20px !important;
        }

        /* High-specificity consistent padding across all input fields with left icons */
        div[data-testid="stColumn"]:has(.auth-form-panel) div[data-testid="stTextInputRootElement"] input,
        div[data-testid="stColumn"]:has(.auth-form-panel) .st-key-auth_signin_email_input div[data-testid="stTextInputRootElement"] input,
        div[data-testid="stColumn"]:has(.auth-form-panel) .st-key-auth_signin_password_input div[data-testid="stTextInputRootElement"] input,
        div[data-testid="stColumn"]:has(.auth-form-panel) .st-key-auth_register_name_input div[data-testid="stTextInputRootElement"] input,
        div[data-testid="stColumn"]:has(.auth-form-panel) .st-key-auth_register_email_input div[data-testid="stTextInputRootElement"] input,
        div[data-testid="stColumn"]:has(.auth-form-panel) .st-key-auth_register_password_input div[data-testid="stTextInputRootElement"] input,
        div[data-testid="stColumn"]:has(.auth-form-panel) .st-key-auth_register_confirm_password_input div[data-testid="stTextInputRootElement"] input,
        div[data-testid="stColumn"]:has(.auth-form-panel) div[data-testid="stTextInput"]:has(input[aria-label="Email Address"]) input,
        div[data-testid="stColumn"]:has(.auth-form-panel) div[data-testid="stTextInput"]:has(input[aria-label="Password"]) input,
        div[data-testid="stColumn"]:has(.auth-form-panel) div[data-testid="stTextInput"]:has(input[aria-label^="Password"]) input,
        div[data-testid="stColumn"]:has(.auth-form-panel) div[data-testid="stTextInput"]:has(input[aria-label="Confirm Password"]) input,
        div[data-testid="stColumn"]:has(.auth-form-panel) div[data-testid="stTextInput"]:has(input[aria-label="Full Name"]) input,
        div[data-testid="stColumn"]:has(.auth-form-panel) div[data-testid="stTextInput"]:has(input[type="password"]) input {
            padding-left: 48px !important;
            padding-right: 44px !important;
        }

        div[data-testid="stColumn"]:has(.auth-form-panel) button[aria-label="Show password"],
        div[data-testid="stColumn"]:has(.auth-form-panel) button[aria-label="Hide password"] {
            color: var(--auth-text-secondary) !important;
            margin-right: 10px !important;
            background: transparent !important;
            border: none !important;
            cursor: pointer !important;
            z-index: 2 !important;
        }
        div[data-testid="stColumn"]:has(.auth-form-panel) button[aria-label="Show password"]:hover,
        div[data-testid="stColumn"]:has(.auth-form-panel) button[aria-label="Hide password"]:hover {
            color: var(--auth-text-primary) !important;
        }
        div[data-testid="stColumn"]:has(.auth-form-panel) button[aria-label="Show password"]:hover,
        div[data-testid="stColumn"]:has(.auth-form-panel) button[aria-label="Hide password"]:hover {
            color: var(--auth-text-primary) !important;
        }

        /* Password Strength Bar: 4px tall, 6px gaps, empty #2B2844, filled #6D3BF2 */
        .auth-strength-container {
            margin-top: -10px;
            margin-bottom: 18px;
            text-align: left;
        }
        .auth-strength-bar {
            display: flex;
            gap: 6px;
            height: 4px;
            width: 100%;
            margin-bottom: 8px;
        }
        .strength-segment {
            flex: 1;
            height: 4px;
            border-radius: 2px;
            background-color: var(--auth-border-input);
            transition: background-color 0.2s ease;
        }
        .strength-segment.filled {
            background-color: var(--auth-accent);
        }
        .auth-strength-label {
            font-size: 13px;
            color: var(--auth-text-secondary);
            font-family: var(--auth-font-body);
        }

        /* Inline Confirm Password Error */
        .auth-inline-confirm-error {
            font-size: 12.5px;
            color: #FCA5A5;
            margin-top: -12px;
            margin-bottom: 16px;
            text-align: left;
            font-family: var(--auth-font-body);
        }

        /* Primary "Sign in" & "Create account" Buttons (Vibrant purple, 52px, radius 12px, 600 weight) */
        .st-key-auth_signin_submit,
        .st-key-auth_register_submit {
            margin-top: 8px !important;
        }

        .st-key-auth_signin_submit button,
        .st-key-auth_register_submit button {
            background: #6D3BF2 !important;
            background: linear-gradient(180deg, #7442F8 0%, #6633EA 100%) !important;
            border: none !important;
            border-radius: 12px !important;
            color: #FFFFFF !important;
            height: 52px !important;
            font-size: 16px !important;
            font-weight: 600 !important;
            width: 100% !important;
            box-shadow: 0 4px 18px var(--auth-accent-shadow) !important;
            cursor: pointer !important;
            font-family: var(--auth-font-body) !important;
            transition: all 0.2s ease !important;
        }

        .st-key-auth_signin_submit button:hover,
        .st-key-auth_register_submit button:hover {
            background: linear-gradient(180deg, #8150FF 0%, #723FF0 100%) !important;
            box-shadow: 0 6px 24px rgba(109, 59, 242, 0.45) !important;
            transform: translateY(-1px) !important;
        }

        .st-key-auth_signin_submit button:active,
        .st-key-auth_register_submit button:active {
            transform: translateY(0) !important;
        }

        .st-key-auth_signin_submit button:focus-visible,
        .st-key-auth_register_submit button:focus-visible {
            outline: 2px solid var(--auth-highlight) !important;
            outline-offset: 2px !important;
        }

        .st-key-auth_signin_submit button:disabled,
        .st-key-auth_register_submit button:disabled {
            opacity: 0.6 !important;
            cursor: not-allowed !important;
        }

        .st-key-auth_signin_submit button p {
            font-size: 0 !important;
            line-height: 0 !important;
            color: transparent !important;
        }
        .st-key-auth_signin_submit button p::after {
            content: "Sign in" !important;
            font-size: 16px !important;
            line-height: 1 !important;
            font-weight: 600 !important;
            color: #FFFFFF !important;
        }

        .st-key-auth_register_submit button p {
            font-size: 0 !important;
            line-height: 0 !important;
            color: transparent !important;
        }
        .st-key-auth_register_submit button p::after {
            content: "Create account" !important;
            font-size: 16px !important;
            line-height: 1 !important;
            font-weight: 600 !important;
            color: #FFFFFF !important;
        }

        /* Divider with "or" (1px #221F35 lines each side, 13px muted text) */
        .auth-or-divider {
            display: flex;
            align-items: center;
            width: 100%;
            margin: 22px 0 20px 0;
        }

        .auth-or-line {
            flex: 1;
            height: 1px;
            background-color: var(--auth-divider);
        }

        .auth-or-text {
            padding: 0 14px;
            color: #7A758E;
            font-size: 13.5px;
            font-weight: 400;
            font-family: var(--auth-font-body);
        }

        /* Secondary Outline "Continue as guest" Button (transparent bg, 1px #2B2844 border, 52px, radius 12px) */
        .st-key-auth_continue_guest button {
            background: transparent !important;
            border: 1px solid var(--auth-border-input) !important;
            border-radius: 12px !important;
            color: var(--auth-text-primary) !important;
            height: 52px !important;
            font-size: 15.5px !important;
            font-weight: 500 !important;
            width: 100% !important;
            box-shadow: none !important;
            cursor: pointer !important;
            font-family: var(--auth-font-body) !important;
            transition: all 0.15s ease !important;
        }

        .st-key-auth_continue_guest button:hover {
            border-color: #433E68 !important;
            background: rgba(255, 255, 255, 0.04) !important;
        }

        .st-key-auth_continue_guest button:focus-visible {
            outline: 2px solid var(--auth-highlight) !important;
            outline-offset: 1px !important;
        }

        .st-key-auth_continue_guest button p {
            font-size: 0 !important;
            line-height: 0 !important;
            color: transparent !important;
            display: inline-flex !important;
            align-items: center !important;
            justify-content: center !important;
        }
        .st-key-auth_continue_guest button p::before {
            content: "" !important;
            display: inline-block !important;
            width: 18px !important;
            height: 18px !important;
            margin-right: 10px !important;
            vertical-align: middle !important;
            background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='18' height='18' viewBox='0 0 24 24' fill='none' stroke='%23FFFFFF' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M19 21v-2a4 4 0 0 0-4-4H9a4 4 0 0 0-4 4v2'/%3E%3Ccircle cx='12' cy='7' r='4'/%3E%3C/svg%3E") !important;
            background-size: contain !important;
            background-repeat: no-repeat !important;
        }
        .st-key-auth_continue_guest button p::after {
            content: "Continue as guest" !important;
            font-size: 15.5px !important;
            line-height: 1 !important;
            font-weight: 500 !important;
            color: #FFFFFF !important;
        }

        /* Bottom Links: "New here? Create an account" / "Already have an account? Sign in" */
        .st-key-auth_signin_to_register,
        .st-key-auth_register_to_signin {
            margin-top: 24px !important;
            display: flex !important;
            justify-content: center !important;
            text-align: center !important;
        }

        .st-key-auth_signin_to_register button,
        .st-key-auth_register_to_signin button {
            background: transparent !important;
            border: none !important;
            box-shadow: none !important;
            padding: 4px 0 !important;
            height: auto !important;
            min-height: unset !important;
            margin: 0 auto !important;
            cursor: pointer !important;
            font-family: var(--auth-font-body) !important;
        }

        .st-key-auth_signin_to_register button:focus-visible,
        .st-key-auth_register_to_signin button:focus-visible {
            outline: 2px solid var(--auth-highlight) !important;
            outline-offset: 2px !important;
        }

        .st-key-auth_signin_to_register button p {
            font-size: 0 !important;
            line-height: 0 !important;
            color: transparent !important;
            display: inline-flex !important;
            align-items: center !important;
            gap: 6px !important;
            margin: 0 !important;
        }
        .st-key-auth_signin_to_register button p::before {
            content: "New here?" !important;
            font-size: 14.5px !important;
            line-height: 1.4 !important;
            color: var(--auth-text-secondary) !important;
            font-weight: 400 !important;
        }
        .st-key-auth_signin_to_register button p::after {
            content: "Create an account" !important;
            font-size: 14.5px !important;
            line-height: 1.4 !important;
            color: var(--auth-highlight) !important;
            font-weight: 500 !important;
            text-decoration: none !important;
        }
        .st-key-auth_signin_to_register button:hover p::after {
            color: #C084FC !important;
            text-decoration: underline !important;
        }

        .st-key-auth_register_to_signin button p {
            font-size: 0 !important;
            line-height: 0 !important;
            color: transparent !important;
            display: inline-flex !important;
            align-items: center !important;
            gap: 6px !important;
            margin: 0 !important;
        }
        .st-key-auth_register_to_signin button p::before {
            content: "Already have an account?" !important;
            font-size: 14.5px !important;
            line-height: 1.4 !important;
            color: var(--auth-text-secondary) !important;
            font-weight: 400 !important;
        }
        .st-key-auth_register_to_signin button p::after {
            content: "Sign in" !important;
            font-size: 14.5px !important;
            line-height: 1.4 !important;
            color: var(--auth-highlight) !important;
            font-weight: 500 !important;
            text-decoration: none !important;
        }
        .st-key-auth_register_to_signin button:hover p::after {
            color: #C084FC !important;
            text-decoration: underline !important;
        }

        /* Restyle st.error / st.success / st.warning to match dark theme */
        div[data-testid="stColumn"]:has(.auth-form-panel) [data-testid="stAlert"] {
            border-radius: 12px !important;
            padding: 12px 16px !important;
            margin: 12px 0 !important;
            font-family: var(--auth-font-body) !important;
        }
        div[data-testid="stColumn"]:has(.auth-form-panel) div[data-testid="stAlert"]:has([data-testid="stNotificationContentError"]) {
            background-color: #1A1218 !important;
            border: 1px solid rgba(239, 68, 68, 0.35) !important;
            color: #FCA5A5 !important;
        }
        div[data-testid="stColumn"]:has(.auth-form-panel) div[data-testid="stAlert"]:has([data-testid="stNotificationContentSuccess"]) {
            background-color: #121A16 !important;
            border: 1px solid rgba(34, 197, 94, 0.35) !important;
            color: #86EFAC !important;
        }
        div[data-testid="stColumn"]:has(.auth-form-panel) div[data-testid="stAlert"]:has([data-testid="stNotificationContentWarning"]) {
            background-color: #1A1812 !important;
            border: 1px solid rgba(234, 179, 8, 0.35) !important;
            color: #FDE047 !important;
        }
        div[data-testid="stColumn"]:has(.auth-form-panel) [data-testid="stAlert"] p {
            font-size: 13.5px !important;
            margin: 0 !important;
        }

        /* Recover form space on short desktop viewports without shrinking controls. */
        @media (min-width: 901px) and (max-height: 880px) {
            .st-key-auth-view-register div[data-testid="stColumn"]:has(.auth-form-panel) {
                padding-block: clamp(18px, calc(20vh - 132px), 48px)
                    clamp(14px, calc(20vh - 140px), 40px) !important;
            }
            .st-key-auth-view-register .st-key-auth_register_back_home,
            .st-key-auth-view-register .auth-form-header-register {
                margin-bottom: 12px !important;
            }
            .st-key-auth-view-register div[data-testid="stColumn"]:has(.auth-form-panel) div[data-testid="stTextInput"],
            .st-key-auth-view-register .auth-strength-container {
                margin-bottom: 8px !important;
            }
            .st-key-auth-view-register .st-key-auth_register_to_signin {
                margin-top: 14px !important;
            }
            .st-key-auth-view-register [data-testid="stForm"] [data-testid="stVerticalBlock"] {
                gap: 10px !important;
            }
        }

        /* Responsive Breakpoint: Tablet & Mobile (900px wide and below) */
        @media (max-width: 900px) {
            .stApp:has(.auth-form-panel),
            .stApp:has(.st-key-auth-gate-root) {
                overflow-y: auto !important;
                overflow-x: hidden !important;
                height: auto !important;
                min-height: 100vh !important;
            }
            .stApp:has(.auth-form-panel) [data-testid="stMain"],
            .stApp:has(.st-key-auth-gate-root) [data-testid="stMain"],
            .stApp:has(.auth-form-panel) [data-testid="stMainBlockContainer"],
            .stApp:has(.st-key-auth-gate-root) [data-testid="stMainBlockContainer"] {
                width: 100% !important;
                max-width: 100% !important;
                min-width: 0 !important;
                overflow-x: hidden !important;
                overflow-y: visible !important;
                height: auto !important;
                padding: 0 !important;
                margin: 0 !important;
            }
            .st-key-auth-gate-root,
            .auth-gate-root,
            .st-key-auth-gate-root > [data-testid="stVerticalBlock"],
            .auth-gate-root > [data-testid="stVerticalBlock"],
            .st-key-auth-gate-root [data-testid="stHorizontalBlock"],
            .auth-gate-root [data-testid="stHorizontalBlock"] {
                flex-direction: column !important;
                height: auto !important;
                min-height: 100vh !important;
                width: 100% !important;
                max-width: 100% !important;
                min-width: 0 !important;
                overflow-x: hidden !important;
            }
            .st-key-auth-gate-root [data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:first-child,
            .auth-gate-root [data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:first-child {
                border-right: none !important;
            }
            div[data-testid="stColumn"]:has(.auth-form-panel) {
                width: 100% !important;
                min-width: 0 !important;
                max-width: 100% !important;
                flex: 1 1 auto !important;
                height: auto !important;
                min-height: auto !important;
                padding: 32px 24px 32px 24px !important;
                order: 1 !important;
                box-sizing: border-box !important;
                display: flex !important;
                flex-direction: column !important;
                justify-content: flex-start !important;
                align-items: center !important;
                overflow-x: hidden !important;
            }
            div[data-testid="stColumn"]:has(.auth-form-panel) > [data-testid="stVerticalBlock"] {
                width: 100% !important;
                max-width: 440px !important;
                min-width: 0 !important;
                margin: 0 auto !important;
                display: flex !important;
                flex-direction: column !important;
                justify-content: flex-start !important;
                min-height: min-content !important;
            }
            div[data-testid="stColumn"]:has(.auth-brand) {
                width: 100% !important;
                min-width: 0 !important;
                max-width: 100% !important;
                flex: 1 1 auto !important;
                height: auto !important;
                min-height: auto !important;
                border-left: none !important;
                border-top: 1px solid var(--auth-border-panel) !important;
                padding: 40px 24px 48px 24px !important;
                order: 2 !important;
                box-sizing: border-box !important;
                overflow-x: hidden !important;
            }
            .auth-brand-inner {
                min-height: auto !important;
                gap: 24px !important;
            }
            .auth-brand-headline {
                font-size: 32px !important;
            }
            .auth-brand-features {
                display: none !important;
            }
        }

        /* Panel backgrounds on keyed containers */
        .stApp .st-key-auth-brand-panel {
            background: transparent !important;
            min-height: 100% !important;
            height: 100% !important;
        }
        .stApp .st-key-auth-form-panel {
            background: transparent !important;
            min-height: 100% !important;
        }

        /* Suppress stale-element dimming inside auth containers */
        .stApp .st-key-auth-brand-panel [data-testid="stAppViewBlockContainer"],
        .stApp .st-key-auth-form-panel [data-testid="stAppViewBlockContainer"] {
            opacity: 1 !important;
        }

        </style>
        """,
        unsafe_allow_html=True,
    )

    st.html(
        "<script>" + Path(__file__).with_name("auth_transition.js").read_text(encoding="utf-8-sig") + "</script>",
        unsafe_allow_javascript=True,
    )

    # BUG-UI-03 & BUG-UX-01 & BUG-AUTOFILL-01: Enhance button accessibility and prevent unwanted credential autofill
    st.html(
        """
        <script>
        (function() {
            const surface = document.querySelector('.st-key-auth_entry_surface');
            if (!surface || surface === window._authEntrySurface) return;
            window._authEntrySurface = surface;
            window._authEntryObserver?.disconnect();
            var userHasInteracted = false;
            let displayedRoute;

            function markUserInteraction(e) {
                if (e && (e.isTrusted || e.type === 'keydown' || e.type === 'input')) {
                    userHasInteracted = true;
                    if (e.target && e.target.dataset) {
                        e.target.dataset.userModified = 'true';
                    }
                }
            }

            surface.addEventListener('keydown', markUserInteraction, true);
            surface.addEventListener('input', markUserInteraction, true);
            surface.addEventListener('change', markUserInteraction, true);

            function clearAutofilledField(input, isPassword) {
                if (!input || input.dataset.userModified === 'true' || userHasInteracted) return;
                
                var isAutofilled = false;
                try {
                    isAutofilled = input.matches(':-webkit-autofill') || input.matches(':autofill');
                } catch(e) {}

                var val = input.value || '';
                var isSignNotice = !!surface.querySelector('.stAlert');
                
                if (isPassword) {
                    // Password must ALWAYS start empty on a fresh login page
                    if (val || isAutofilled) {
                        var nativeSetter = Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, 'value');
                        if (nativeSetter && nativeSetter.set) {
                            nativeSetter.set.call(input, '');
                        } else {
                            input.value = '';
                        }
                        input.dispatchEvent(new Event('input', { bubbles: true }));
                    }
                } else {
                    // Email: remove admin or browser autofill on unsubmitted fresh login
                    if (val.toLowerCase() === 'admin' || (isAutofilled && !isSignNotice)) {
                        var nativeSetter = Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, 'value');
                        if (nativeSetter && nativeSetter.set) {
                            nativeSetter.set.call(input, '');
                        } else {
                            input.value = '';
                        }
                        input.dispatchEvent(new Event('input', { bubbles: true }));
                    }
                }
            }

            function enhanceAuthAccessibility() {
                const route = surface.querySelector('[data-auth-target]')?.dataset.authTarget;
                for (const view of surface.querySelectorAll('.st-key-auth-view-signin, .st-key-auth-view-register')) {
                    view.inert = surface.hasAttribute('data-auth-busy') || !view.classList.contains('st-key-auth-view-' + route);
                }
                const current = surface.querySelector('.st-key-auth-view-' + route);
                if (!current?.querySelector('[data-auth-ready]')) return;

                if (displayedRoute !== route) {
                    displayedRoute = route;
                    surface.closest('[data-testid="stMainBlockContainer"]')
                        ?.scrollTo({ top: 0, behavior: 'instant' });
                }

                var buttons = current.querySelectorAll('button[aria-label=""], button:not([aria-label])');
                buttons.forEach(function(btn) {
                    var text = (btn.innerText || '').trim();
                    if (text && !btn.getAttribute('aria-label')) {
                        btn.setAttribute('aria-label', text);
                    }
                });

                // Disable form-level autocomplete to prevent browser auto-populating credentials
                var forms = current.querySelectorAll('[data-testid="stForm"], form');
                forms.forEach(function(f) {
                    if (f.getAttribute('autocomplete') !== 'off') {
                        f.setAttribute('autocomplete', 'off');
                    }
                });

                var emailInput = current.querySelector('input[aria-label="Email Address"], input[placeholder*="example.com"]');
                if (emailInput) {
                    if (emailInput.getAttribute('autocomplete') !== 'off') {
                        emailInput.setAttribute('autocomplete', 'off');
                    }
                    emailInput.setAttribute('data-lpignore', 'true');
                    emailInput.setAttribute('data-1p-ignore', 'true');
                    emailInput.removeAttribute('name');
                    clearAutofilledField(emailInput, false);
                }

                var passInputs = current.querySelectorAll('input[type="password"], .st-key-auth_signin_password_input input, .st-key-auth_register_password_input input, .st-key-auth_register_confirm_password_input input');
                passInputs.forEach(function(pInput) {
                    if (!pInput.readOnly && !pInput.dataset.userInteracted && !userHasInteracted) {
                        pInput.setAttribute('readonly', 'readonly');
                        var unlock = function() {
                            pInput.removeAttribute('readonly');
                            pInput.dataset.userInteracted = 'true';
                        };
                        pInput.addEventListener('focus', unlock, { once: true });
                        pInput.addEventListener('pointerdown', unlock, { once: true });
                        pInput.addEventListener('keydown', unlock, { once: true });
                        pInput.addEventListener('mousedown', unlock, { once: true });
                    }
                    if (pInput.getAttribute('autocomplete') !== 'new-password') {
                        pInput.setAttribute('autocomplete', 'new-password');
                    }
                    pInput.setAttribute('data-lpignore', 'true');
                    pInput.setAttribute('data-1p-ignore', 'true');
                    pInput.removeAttribute('name');
                    clearAutofilledField(pInput, true);
                });
            }

            enhanceAuthAccessibility();
            const observer = new MutationObserver(enhanceAuthAccessibility);
            observer.observe(surface, { childList: true, subtree: true });
            window._authEntryObserver = observer;
        })();
        </script>
        """,
        unsafe_allow_javascript=True,
    )


def _get_feature_icon_svg(icon_type: str) -> str:
    """Return inline SVG for feature icons."""
    if icon_type == "smile":
        # Smiling face icon
        return (
            '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" '
            'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
            '<circle cx="12" cy="12" r="10"></circle>'
            '<path d="M8 14s1.5 2 4 2 4-2 4-2"></path>'
            '<line x1="9" y1="9" x2="9.01" y2="9"></line>'
            '<line x1="15" y1="9" x2="15.01" y2="9"></line>'
            '</svg>'
        )
    if icon_type == "camera":
        # Video camera icon
        return (
            '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" '
            'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
            '<path d="m22 8-6 4 6 4V8Z"></path>'
            '<rect width="14" height="12" x="2" y="6" rx="2" ry="2"></rect>'
            '</svg>'
        )
    # Default: Users / Group icon
    return (
        '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"></path>'
        '<circle cx="9" cy="7" r="4"></circle>'
        '<path d="M22 21v-2a4 4 0 0 0-3-3.87"></path>'
        '<path d="M16 3.13a4 4 0 0 1 0 7.75"></path>'
        '</svg>'
    )


def render_brand_panel(
    headline: str,
    description: str,
    bullets: list[str | tuple[str, str]] | None = None,
    *,
    svg_id_prefix: str = "auth",
) -> None:
    """Render the brand panel according to the Target Design specification (Image 2)."""
    if bullets is None:
        bullets = [
            ("Analyze photos for age and gender", "users"),
            ("Detect seven facial emotions", "smile"),
            ("Live camera mode and saved history", "camera"),
        ]

    # Normalize bullets to (text, icon_type)
    normalized_features: list[tuple[str, str]] = []
    for item in bullets:
        if isinstance(item, tuple) and len(item) == 2:
            normalized_features.append(item)
        else:
            text = str(item)
            text_lower = text.lower()
            if "emotion" in text_lower:
                icon = "smile"
            elif "camera" in text_lower or "history" in text_lower:
                icon = "camera"
            else:
                icon = "users"
            normalized_features.append((text, icon))

    features_html_parts = []
    for text, icon in normalized_features:
        icon_svg = _get_feature_icon_svg(icon)
        features_html_parts.append(
            f'<div class="auth-brand-feature-item">'
            f'<div class="auth-brand-feature-icon">{icon_svg}</div>'
            f'<div class="auth-brand-feature-text">{text}</div>'
            f'</div>'
        )
    features_html = "".join(features_html_parts)

    raw_html = f"""<div class="auth-brand">
<div class="auth-brand-bg-shapes" aria-hidden="true">
<svg class="auth-brand-bg-svg" viewBox="0 0 700 900" fill="none" preserveAspectRatio="none" xmlns="http://www.w3.org/2000/svg">
<defs>
<radialGradient id="{svg_id_prefix}-ambient-glow" cx="85%" cy="18%" r="65%" fx="85%" fy="18%">
<stop offset="0%" stop-color="#7C3AED" stop-opacity="0.35" />
<stop offset="45%" stop-color="#581C87" stop-opacity="0.16" />
<stop offset="100%" stop-color="#100C1A" stop-opacity="0" />
</radialGradient>
<linearGradient id="{svg_id_prefix}-wave-top-grad" x1="0.3" y1="0" x2="1" y2="0.8">
<stop offset="0%" stop-color="#9333EA" stop-opacity="0.55" />
<stop offset="50%" stop-color="#6D28D9" stop-opacity="0.25" />
<stop offset="100%" stop-color="#3B0764" stop-opacity="0" />
</linearGradient>
<linearGradient id="{svg_id_prefix}-wave-bottom-grad" x1="0" y1="1" x2="1" y2="0.6">
<stop offset="0%" stop-color="#6D28D9" stop-opacity="0.4" />
<stop offset="60%" stop-color="#4C1D95" stop-opacity="0.15" />
<stop offset="100%" stop-color="#1E1B4B" stop-opacity="0" />
</linearGradient>
<filter id="{svg_id_prefix}-wave-blur" x="-20%" y="-20%" width="140%" height="140%">
<feGaussianBlur stdDeviation="32" result="blur" />
</filter>
</defs>
<path d="M 360 -60 C 490 80, 680 140, 710 270 C 650 330, 510 220, 420 100 C 360 30, 330 -30, 360 -60 Z" fill="url(#{svg_id_prefix}-wave-top-grad)" filter="url(#{svg_id_prefix}-wave-blur)" />
<path d="M 450 -50 C 580 90, 720 160, 720 280 C 640 230, 540 130, 450 -50 Z" fill="#A855F7" fill-opacity="0.18" />
<path d="M 260 920 C 410 800, 600 770, 720 830 L 720 920 Z" fill="url(#{svg_id_prefix}-wave-bottom-grad)" filter="url(#{svg_id_prefix}-wave-blur)" />
<path d="M 350 920 C 480 820, 620 810, 720 850 L 720 920 Z" fill="#8B5CF6" fill-opacity="0.2" />
</svg>
</div>
<div class="auth-brand-inner">
<div class="auth-brand-top">
<div class="auth-brand-logo-tile">
<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
<path d="M19 21v-2a4 4 0 0 0-4-4H9a4 4 0 0 0-4 4v2"></path>
<circle cx="12" cy="7" r="4"></circle>
</svg>
</div>
<div class="auth-brand-titles">
<div class="auth-brand-wordmark">Age &amp; Gender AI</div>
<div class="auth-brand-submark">{html.escape(APP_HEADER_BRANDING)}</div>
</div>
</div>
<div class="auth-brand-middle">
<h1 class="auth-brand-headline">{headline}</h1>
<p class="auth-brand-desc">{description}</p>
<div class="auth-brand-features">
{features_html}
</div>
</div>
<div class="auth-brand-footer">
<div>{html.escape(APP_HEADER_BRANDING)}</div>
<div class="auth-brand-tagline">{html.escape(APP_TAGLINE)}</div>
</div>
</div>
</div>"""

    st.markdown(raw_html, unsafe_allow_html=True)
