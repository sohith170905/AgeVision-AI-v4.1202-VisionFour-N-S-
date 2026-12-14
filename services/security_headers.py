"""Production-aligned HTTP security header helpers and ASGI middleware for Streamlit and FastAPI."""
from __future__ import annotations

import os
from typing import Any

UI_CSP_DIRECTIVES: tuple[str, ...] = (
    "default-src 'self'",
    "script-src 'self' 'unsafe-inline' 'unsafe-eval' blob:",
    "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com",
    "font-src 'self' data: https://fonts.gstatic.com",
    "img-src 'self' data: blob: https:",
    "media-src 'self' blob: mediastream:",
    "connect-src 'self' ws: wss: https: data: blob:",
    "object-src 'none'",
    "base-uri 'self'",
    "form-action 'self' https://accounts.google.com",
    "frame-src 'self' blob:",
    "frame-ancestors 'self'",
)

API_CSP_STRICT = "default-src 'none'; frame-ancestors 'none'"


def is_https_context(*, headers: dict[str, str] | None = None, scheme: str = "http") -> bool:
    """Return True only when served over HTTPS or behind an HTTPS-terminating proxy."""
    if os.getenv("AGE_GENDER_HTTPS", "").strip() == "1":
        return True
    if str(scheme or "").strip().lower() == "https":
        return True
    if headers:
        xf_proto = str(headers.get("x-forwarded-proto", "")).split(",")[0].strip().lower()
        if xf_proto == "https":
            return True
    return False


def build_ui_security_headers(*, is_https: bool = False) -> dict[str, str]:
    """Return Streamlit-compatible security headers preserving OAuth, WebSockets, and camera."""
    directives = list(UI_CSP_DIRECTIVES)
    if is_https:
        directives.append("upgrade-insecure-requests")
    headers = {
        "X-Content-Type-Options": "nosniff",
        "X-Frame-Options": "SAMEORIGIN",
        "Referrer-Policy": "strict-origin-when-cross-origin",
        "Permissions-Policy": "camera=(self), microphone=(), geolocation=(), payment=(), usb=()",
        "Content-Security-Policy": "; ".join(directives),
    }
    if is_https:
        headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    return headers


def build_api_security_headers(*, is_https: bool = False, path: str = "/") -> dict[str, str]:
    """Return strict API security headers for FastAPI routes."""
    headers = {
        "X-Content-Type-Options": "nosniff",
        "X-Frame-Options": "DENY",
        "Referrer-Policy": "no-referrer",
        "Permissions-Policy": "camera=(), microphone=(), geolocation=(), payment=(), usb=()",
    }
    if str(path).startswith("/api/"):
        headers["Cache-Control"] = "no-store"
    if not str(path).startswith(("/docs", "/redoc", "/openapi.json")):
        headers["Content-Security-Policy"] = API_CSP_STRICT
    if is_https:
        headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    return headers


def install_starlette_security_headers(target_app: Any) -> bool:
    """Wrap a Starlette ASGI middleware stack idempotently to attach HTTP security headers."""
    if target_app is None or getattr(target_app, "_av_security_headers_installed", False):
        return bool(getattr(target_app, "_av_security_headers_installed", False))

    stack = getattr(target_app, "middleware_stack", None)
    if stack is None and hasattr(target_app, "build_middleware_stack"):
        stack = target_app.build_middleware_stack()
    if stack is None:
        return False

    inner_app = stack

    async def _security_headers_asgi(scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await inner_app(scope, receive, send)
            return

        raw_headers = {
            k.decode("latin-1").lower(): v.decode("latin-1")
            for k, v in (scope.get("headers") or ())
        }
        https_active = is_https_context(headers=raw_headers, scheme=str(scope.get("scheme", "http")))
        sec_headers = build_ui_security_headers(is_https=https_active)

        async def _send_with_headers(message: dict[str, Any]) -> None:
            if message.get("type") == "http.response.start":
                orig_list = list(message.get("headers") or ())
                existing_names = {k.lower() for k, _ in orig_list}
                for name, value in sec_headers.items():
                    name_bytes = name.lower().encode("latin-1")
                    if name_bytes not in existing_names:
                        orig_list.append((name_bytes, value.encode("latin-1")))
                message["headers"] = orig_list
            await send(message)

        await inner_app(scope, receive, _send_with_headers)

    target_app.middleware_stack = _security_headers_asgi
    target_app._av_security_headers_installed = True
    return True
