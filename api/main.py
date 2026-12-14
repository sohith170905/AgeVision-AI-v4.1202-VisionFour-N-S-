"""Optional authenticated REST API. Streamlit remains independent of this service."""
from collections import defaultdict, deque
from hashlib import sha256
import hmac
import os
import threading
import time
from datetime import datetime, timezone

from fastapi import Depends, FastAPI, HTTPException, Request
from pydantic import BaseModel
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from starlette.exceptions import HTTPException as StarletteHTTPException
from email.parser import BytesParser
from email.policy import default as email_policy
from email.message import Message

from core.config import load_config
from core.model_registry import load_registry
from services.security_headers import build_api_security_headers, is_https_context
from inference.api_engine import analyze
from services.live_auth import namespace_client_id, session_timing_prefix, validate_client_id
from services.live_pipeline import (
    LIVE_REQUEST_TIMEOUT_MS,
    LIVE_RUNTIME_MAX_BODY_BYTES,
    get_live_coordinator,
    warmup_live_models,
)

_ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]
_CONFIG = load_config(_ROOT)
_REGISTRY = load_registry(_ROOT)
_MAX_BYTES = _CONFIG.max_upload_bytes
_RATE_LIMIT = _CONFIG.api_rate_limit_per_minute
_AUTH_FAIL_LIMIT = 15
_WINDOW = 60.0
_MAX_RATE_BUCKETS = 4096
_PRUNE_INTERVAL_S = 30.0
_REQUESTS: defaultdict[str, deque[float]] = defaultdict(deque)
_AUTH_FAILURES: defaultdict[str, deque[float]] = defaultdict(deque)
_LAST_RATE_PRUNE = 0.0
_LOCK = threading.Lock()


def _prune_rate_store_locked(
    store: defaultdict[str, deque[float]],
    *,
    now: float,
    active_limit: int,
) -> None:
    """Evict expired caller buckets and enforce bounded cardinality without dropping active locks."""
    cutoff = now - _WINDOW
    stale = [key for key, dq in store.items() if not dq or dq[-1] <= cutoff]
    for key in stale:
        store.pop(key, None)
    if len(store) > _MAX_RATE_BUCKETS:
        overflow = len(store) - _MAX_RATE_BUCKETS
        # Prefer evicting inactive/low-count entries first so throttled callers keep their block
        candidates = sorted(
            store.items(),
            key=lambda kv: (1 if len(kv[1]) >= active_limit else 0, kv[1][-1] if kv[1] else 0.0),
        )[:overflow]
        for key, _ in candidates:
            store.pop(key, None)


def _maybe_prune_rate_stores_locked(now: float) -> None:
    global _LAST_RATE_PRUNE
    if (
        len(_AUTH_FAILURES) > 256
        or len(_REQUESTS) > 256
        or (now - _LAST_RATE_PRUNE) >= _PRUNE_INTERVAL_S
    ):
        _prune_rate_store_locked(_AUTH_FAILURES, now=now, active_limit=_AUTH_FAIL_LIMIT)
        _prune_rate_store_locked(_REQUESTS, now=now, active_limit=_RATE_LIMIT)
        _LAST_RATE_PRUNE = now
_BEARER = HTTPBearer(auto_error=False)
_DOCS_ENABLED = os.getenv("AGEVISION_ENABLE_API_DOCS", "").strip().lower() in {"1", "true", "yes"}

app = FastAPI(
    title=_CONFIG.app_name + " API",
    version=_CONFIG.app_version,
    docs_url="/docs" if _DOCS_ENABLED else None,
    redoc_url="/redoc" if _DOCS_ENABLED else None,
    openapi_url="/openapi.json" if _DOCS_ENABLED else None,
)


@app.middleware("http")
async def _attach_api_security_headers(request: Request, call_next):
    response = await call_next(request)
    headers_map = {k.lower(): v for k, v in request.headers.items()}
    https_active = is_https_context(headers=headers_map, scheme=request.url.scheme)
    sec_headers = build_api_security_headers(is_https=https_active, path=request.url.path)
    for key, val in sec_headers.items():
        if key not in response.headers:
            response.headers[key] = val
    return response


class ErrorBody(BaseModel):
    code: str
    message: str


def error(code: str, message: str, status: int):
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}})


@app.exception_handler(StarletteHTTPException)
async def http_error_handler(_request: Request, exc: StarletteHTTPException):
    code = {401: "unauthorized", 403: "forbidden", 413: "image_too_large", 429: "rate_limited"}.get(exc.status_code, "request_error")
    return error(code, str(exc.detail), exc.status_code)


def _configured_api_tokens() -> list[str]:
    tokens: list[str] = []
    single = os.getenv("AGE_GENDER_API_KEY", "").strip()
    if single:
        tokens.append(single)
    multi = os.getenv("AGE_GENDER_API_TOKENS", "").strip()
    if multi:
        for item in multi.split(","):
            tok = item.strip()
            if tok and tok not in tokens:
                tokens.append(tok)
    return tokens


def _client_ip_hash(request: Request) -> str:
    ip = getattr(getattr(request, "client", None), "host", None) or "unknown"
    return sha256(ip.encode("utf-8")).hexdigest()[:24]


async def require_api_key(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(_BEARER),
):
    tokens = _configured_api_tokens()
    if not tokens:
        raise HTTPException(status_code=503, detail="API key authentication is not configured.")
    now = time.monotonic()
    ip_key = _client_ip_hash(request)
    with _LOCK:
        _maybe_prune_rate_stores_locked(now)
        fails = _AUTH_FAILURES[ip_key]
        while fails and now - fails[0] >= _WINDOW:
            fails.popleft()
        if len(fails) >= _AUTH_FAIL_LIMIT:
            raise HTTPException(status_code=429, detail="Too many failed authentication attempts. Try again shortly.")
    token_ok = (
        credentials is not None
        and credentials.scheme.lower() == "bearer"
        and any(hmac.compare_digest(credentials.credentials, expected) for expected in tokens)
    )
    if not token_ok:
        with _LOCK:
            _maybe_prune_rate_stores_locked(now)
            fails = _AUTH_FAILURES[ip_key]
            fails.append(now)
            if len(fails) > _AUTH_FAIL_LIMIT * 2:
                fails.popleft()
        raise HTTPException(status_code=401, detail="A valid bearer API key is required.")
    digest = sha256(credentials.credentials.encode("utf-8")).hexdigest()
    with _LOCK:
        _maybe_prune_rate_stores_locked(now)
        events = _REQUESTS[digest]
        while events and now - events[0] >= _WINDOW:
            events.popleft()
        if len(events) >= _RATE_LIMIT:
            raise HTTPException(status_code=429, detail="Request rate limit exceeded. Try again shortly.")
        events.append(now)
    return digest


@app.get("/health")
def health():
    return {"status": "ok", "service": _CONFIG.app_name, "version": _CONFIG.app_version}


@app.get("/api/v1/models")
def models(_key: str = Depends(require_api_key)):
    return {"models": [
        {"id": model_id, "name": value["display_name"], "version": value["version"], "task": value["task"], "input_size": value["input_size"]}
        for model_id, value in _REGISTRY["models"].items()
    ]}


def _get_analysis_status_payload():
    models = _REGISTRY.get("models", {})
    active_id = "agevision_onnx" if "agevision_onnx" in models else (list(models.keys())[0] if models else "unknown")
    active_info = models.get(active_id, {})
    return {
        "status": "operational",
        "service": _CONFIG.app_name,
        "version": _CONFIG.app_version,
        "engine": "synchronous_direct_inference",
        "active_model": {
            "id": active_id,
            "name": active_info.get("display_name", active_id),
            "version": active_info.get("version", _CONFIG.app_version),
            "ready": True,
        },
        "capabilities": {
            "face_detection": True,
            "age_estimation": True,
            "gender_classification": True,
            "emotion_detection": True,
        },
        "queue_depth": 0,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/api/v1/analysis/status")
@app.get("/api/analysis/status")
def analysis_status_get(_key: str = Depends(require_api_key)):
    try:
        return _get_analysis_status_payload()
    except Exception:
        return error("status_check_failed", "Service status could not be determined.", 503)


@app.post("/api/v1/analysis/status")
@app.post("/api/analysis/status")
async def analysis_status_post(request: Request, _key: str = Depends(require_api_key)):
    try:
        body = {}
        try:
            body = await request.json()
        except (ValueError, UnicodeDecodeError, TypeError):
            body = {}
        job_id = body.get("job_id", "synchronous-inline") if isinstance(body, dict) else "synchronous-inline"
        return {
            "status": "completed",
            "job_id": job_id,
            "engine": "synchronous_direct_inference",
            "message": "Direct in-memory synchronous pipeline. Processing is immediate upon request receipt.",
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    except Exception:
        return error("status_check_failed", "Service status could not be determined.", 503)


@app.post("/api/v1/analyze")
async def analyze_image(request: Request, include_emotion: bool = False, _key: str = Depends(require_api_key)):
    # Read the multipart request into memory ourselves: Starlette UploadFile uses
    # a spooled temporary file, which would violate the no-image-to-disk rule.
    content_length = request.headers.get("content-length")
    if content_length:
        try:
            if int(content_length) > _MAX_BYTES + 128_000:
                return error("image_too_large", "Image exceeds the configured upload limit.", 413)
        except ValueError:
            return error("invalid_request", "Invalid Content-Length header.", 400)
    chunks, total = [], 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > _MAX_BYTES + 128_000:
            return error("image_too_large", "Image exceeds the configured upload limit.", 413)
        chunks.append(chunk)
    body = b"".join(chunks)
    content_type = request.headers.get("content-type", "").lower()
    payload = b""
    if content_type.startswith("multipart/form-data"):
        header = Message()
        header["content-type"] = request.headers.get("content-type", "")
        boundary = header.get_param("boundary", header="content-type")
        if not boundary:
            return error("invalid_request", "Multipart boundary is missing.", 400)
        envelope = (f"Content-Type: {request.headers.get('content-type')}\r\nMIME-Version: 1.0\r\n\r\n").encode("ascii") + body
        try:
            parsed = BytesParser(policy=email_policy).parsebytes(envelope)
            for part in parsed.iter_parts():
                disposition = part.get_content_disposition()
                name = part.get_param("name", header="content-disposition")
                if disposition == "form-data" and name == "image":
                    payload = part.get_payload(decode=True) or b""
                elif disposition == "form-data" and name == "include_emotion":
                    include_value = part.get_payload(decode=True) or b""
                    include_emotion = include_value.decode("utf-8", "ignore").strip().lower() in {"true", "1", "yes"}
        except Exception:
            return error("invalid_request", "Could not parse the multipart image request.", 400)
    elif content_type in {"image/jpeg", "image/png", "image/webp", "application/octet-stream"}:
        payload = body
    else:
        return error("unsupported_media_type", "Send a multipart image field or a JPG, PNG, or WEBP request body.", 415)
    if not payload:
        return error("missing_image", "Include a non-empty image field.", 422)
    if len(payload) > _MAX_BYTES:
        return error("image_too_large", "Image exceeds the configured upload limit.", 413)
    try:
        result = analyze(payload, include_emotion=include_emotion)
    except ValueError as exc:
        return error("invalid_image", str(exc), 422)
    except RuntimeError:
        return error("model_unavailable", "The selected local model is not available.", 503)
    except Exception:
        return error("inference_failed", "Local inference failed. Check the server model configuration.", 500)
    return result


@app.post("/api/v1/live/frame")
async def analyze_live_frame(
    request: Request,
    client_id: str = "api_default",
    seq: int = 0,
    backend: str = "clientscan",
    include_emotion: bool = False,
    orig_w: int = 0,
    orig_h: int = 0,
    _key: str = Depends(require_api_key),
):
    """Latest-frame-only live endpoint keeping bounded queue size 1 off the event loop."""
    from starlette.concurrency import run_in_threadpool

    chunks, total = [], 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > LIVE_RUNTIME_MAX_BODY_BYTES:
            return error("image_too_large", "Live frame exceeds 4 MB limit.", 413)
        chunks.append(chunk)
    body = b"".join(chunks)
    if not body:
        return error("missing_image", "Empty live frame payload.", 422)

    try:
        raw_cid = validate_client_id(client_id)
    except ValueError:
        return error("invalid_request", "Invalid client_id parameter.", 400)
    identity_scope = f"api_{_key[:16]}"
    scoped_cid = namespace_client_id(identity_scope, raw_cid)
    norm_backend = backend if backend in ("clientscan", "gra_net") else "clientscan"
    svc = get_live_coordinator()
    res = await run_in_threadpool(
        svc.submit_and_wait,
        image_bytes=body,
        client_id=scoped_cid,
        seq=seq,
        backend=norm_backend,
        include_expression=bool(include_emotion),
        orig_w=orig_w,
        orig_h=orig_h,
        timing_prefix=session_timing_prefix(identity_scope),
        timeout_s=float(LIVE_REQUEST_TIMEOUT_MS) / 1000.0,
    )
    if not res.get("ok") and not res.get("superseded"):
        if res.get("error") == "invalid_image":
            return error("invalid_image", "Live frame is not a valid supported image.", 422)
        safe_err = {"ok": False, "error": str(res.get("error") or "live_unavailable"), "seq": res.get("seq", seq)}
        return JSONResponse(status_code=503, content=safe_err)
    res_out = dict(res)
    if "client_id" in res_out:
        res_out["client_id"] = raw_cid
    return res_out


@app.post("/api/v1/live/stop")
async def stop_live_stream(client_id: str = "api_default", _key: str = Depends(require_api_key)):
    """Release per-client live tracking slot immediately on Stop scoped by caller identity."""
    try:
        raw_cid = validate_client_id(client_id)
    except ValueError:
        return error("invalid_request", "Invalid client_id parameter.", 400)
    scoped_cid = namespace_client_id(f"api_{_key[:16]}", raw_cid)
    get_live_coordinator().stop_client(scoped_cid)
    return {"ok": True}
