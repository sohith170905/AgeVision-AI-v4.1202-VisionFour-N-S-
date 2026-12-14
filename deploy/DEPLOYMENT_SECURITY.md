# AgeVision AI — Secure Local & Free (`₹0`) Production Configuration Guide

## 1. Required Cryptographic Secrets (Never Hardcode or Commit)

Configure secrets via environment variables or `.env` (gitignored) / hosted platform secret managers:

- `AGEVISION_CLAIM_SECRET`: Required when issuing or verifying legacy account recovery tokens (`>= 32` random characters). Fails closed (`LegacyClaimConfigError`) when missing or weak.
  - Generate (`₹0`, local Python):
    ```powershell
    python -c "import secrets; print(secrets.token_urlsafe(48))"
    ```
- `AGEVISION_LIVE_SECRET`: Optional override for internal `/_agevision/*` HMAC session capability keys (recommended for multi-worker deployments; defaults to a cryptographically random 32-byte per-process key when unset).
- `AGE_GENDER_API_KEY` (or comma-separated `AGE_GENDER_API_TOKENS`): Required if enabling FastAPI (`api/main.py`); endpoints fail closed (`503`) if unset.
- `DATABASE_URL`: PostgreSQL URL (`postgresql+psycopg://...`) recommended for public multi-user deployments (free tiers: Neon / Supabase `₹0`).
- Safe Production Hardening Defaults (keep unset or `0` in production):
  - `AGEVISION_DEV_DIAGNOSTICS=0` (disables host/path Developer Diagnostics globally; even when `1`, access requires explicit server-side membership in `AGEVISION_ADMIN_EMAILS` or `AGEVISION_ADMIN_USER_IDS` — authentication alone never grants admin diagnostics)
  - `AGEVISION_TRUSTED_PROXIES` (comma-separated trusted proxy IPs/CIDRs, empty by default so client-supplied `X-Forwarded-For`/`X-Real-IP` headers are ignored unless a verified proxy forwards them)
  - `AGEVISION_ENABLE_API_DOCS=0` (disables public `/docs`, `/redoc`, `/openapi.json` on FastAPI)
  - `AGEVISION_WRITE_TIMING_CSV=0` (keeps telemetry strictly scoped in memory instead of persisting shared CSV files)
- **Multi-Worker Rate Limiting Note:** `AuthRateLimiter` and FastAPI rate limiters use bounded in-process memory stores; single-process deployments (`--workers 1` / standard Streamlit process) enforce global/account limits directly, whereas multi-worker/multi-replica deployments should front with reverse-proxy rate limiting or swap in a shared Redis/DB backend.

---

## 2. Free (`₹0`) Public HTTPS Deployment Options

Bind Streamlit (`127.0.0.1:8501`) and FastAPI (`127.0.0.1:8000`) to **loopback only**, and terminate TLS in front using one of three zero-cost options:

1. **Caddy v2 (Automatic Let's Encrypt HTTPS)**: Use `deploy/Caddyfile`. Zero cert renewal setup.
2. **Nginx + Certbot (Let's Encrypt)**: Use `deploy/nginx.conf` with `certbot --nginx`.
3. **Cloudflare Tunnel (`cloudflared`, no open inbound ports / free dynamic host)**:
   - Run `cloudflared tunnel --url http://127.0.0.1:8501` or configured named tunnel pointing ingress HTTP host to `http://127.0.0.1:8501` with HTTPS + HSTS enforced at Cloudflare Edge.

Keep `.streamlit/config.toml` protections enabled:
- `enableCORS = true`
- `enableXsrfProtection = true`

---

## 3. Locally Verified vs. Deployed HTTPS Protections

| Security Control | Localhost HTTP (`127.0.0.1:8501`) | Deployed HTTPS (Caddy / Nginx / Tunnel) |
|---|---|---|
| `X-Content-Type-Options: nosniff` | Active & verified locally | Enforced by both app & proxy |
| `X-Frame-Options: SAMEORIGIN` / `frame-ancestors 'self'` | Active & verified locally | Enforced by both app & proxy |
| `Referrer-Policy: strict-origin-when-cross-origin` | Active & verified locally | Enforced by both app & proxy |
| `Permissions-Policy: camera=(self), microphone=()...` | Active & verified locally | Enforced by both app & proxy |
| `Content-Security-Policy` (Streamlit + OAuth + Camera compatible) | Active & verified locally | Plus `upgrade-insecure-requests` |
| `Strict-Transport-Security` (HSTS) | Intentionally omitted on HTTP localhost so local HTTP keeps working | Emitted automatically over HTTPS (`AGE_GENDER_HTTPS=1` or `X-Forwarded-Proto: https`) |
| CA-trusted TLS handshake & remote browser `getUserMedia()` | Local self-signed via `run_https.py` (`localhost`) | Requires deployed HTTPS domain |
| External Google OAuth HTTPS callback | Requires HTTPS domain / verified redirect URI | Supported (`form-action https://accounts.google.com`) |
