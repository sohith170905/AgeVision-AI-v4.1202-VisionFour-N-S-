"""Lightweight in-memory live pipeline timing instrumentation and batched CSV logging."""
from __future__ import annotations

import atexit
from collections import deque
import csv
from datetime import datetime, timezone
import os
from pathlib import Path
import threading
import time
from typing import Any

STAGE_KEYS: tuple[str, ...] = (
    "capture_encode_ms",
    "network_ms",
    "decode_ms",
    "resize_ms",
    "detect_ms",
    "age_gender_ms",
    "emotion_ms",
    "serialize_ms",
    "response_ms",
    "render_ms",
    "end_to_end_ms",
)

STAGE_LABELS: dict[str, str] = {
    "capture_encode_ms": "Capture / Encode",
    "network_ms": "Network",
    "decode_ms": "Decode",
    "resize_ms": "Resize",
    "detect_ms": "Detect (YuNet)",
    "age_gender_ms": "Age / Gender",
    "emotion_ms": "Emotion",
    "serialize_ms": "Serialize",
    "response_ms": "Response",
    "render_ms": "Render",
    "end_to_end_ms": "End-to-End (Capture → Display)",
}

CSV_COLUMNS: tuple[str, ...] = (
    "timestamp_utc",
    "mode",
    "client_id",
    "seq",
    "faces_count",
    "queue_depth",
    "cache_hit",
    "display_fps",
    *STAGE_KEYS,
)

DEFAULT_TIMING_CSV = Path(__file__).resolve().parents[1] / "experiments" / "perf" / "live_timing.csv"


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(pos)
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


class LiveTimingTracker:
    """Thread-safe rolling stage timing store with non-blocking batched CSV output."""

    def __init__(
        self,
        csv_path: Path | None = None,
        maxlen: int = 2000,
        batch_size: int = 20,
        persist_csv: bool | None = None,
    ):
        self.csv_path = Path(csv_path) if csv_path is not None else DEFAULT_TIMING_CSV
        if persist_csv is None:
            env_opt_in = os.getenv("AGEVISION_WRITE_TIMING_CSV", "0").strip().lower() in {"1", "true", "yes"}
            self.persist_csv = (csv_path is not None) or env_opt_in
        else:
            self.persist_csv = bool(persist_csv)
        self.batch_size = max(1, int(batch_size))
        self._lock = threading.Lock()
        self._samples: deque[dict[str, Any]] = deque(maxlen=max(20, int(maxlen)))
        self._pending_csv: list[dict[str, Any]] = []
        self._last_flush_mono = time.monotonic()

    def record_sample(
        self,
        *,
        mode: str = "live",
        client_id: str = "default",
        seq: int = 0,
        faces_count: int = 0,
        queue_depth: int = 0,
        cache_hit: bool = False,
        capture_encode_ms: float = 0.0,
        network_ms: float = 0.0,
        decode_ms: float = 0.0,
        resize_ms: float = 0.0,
        detect_ms: float = 0.0,
        age_gender_ms: float = 0.0,
        emotion_ms: float = 0.0,
        serialize_ms: float = 0.0,
        response_ms: float = 0.0,
        render_ms: float = 0.0,
        end_to_end_ms: float | None = None,
        display_fps: float | None = None,
        now_mono: float | None = None,
    ) -> dict[str, Any]:
        """Record one completed result cycle in memory and queue a batched CSV row."""
        ts_mono = time.monotonic() if now_mono is None else float(now_mono)
        computed_total = (
            float(capture_encode_ms)
            + float(network_ms)
            + float(decode_ms)
            + float(resize_ms)
            + float(detect_ms)
            + float(age_gender_ms)
            + float(emotion_ms)
            + float(serialize_ms)
            + float(response_ms)
            + float(render_ms)
        )
        e2e = float(end_to_end_ms) if end_to_end_ms is not None else computed_total

        batch_to_write: list[dict[str, Any]] | None = None
        with self._lock:
            row: dict[str, Any] = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                "mode": str(mode),
                "client_id": str(client_id)[:80],
                "seq": int(seq),
                "faces_count": int(faces_count),
                "queue_depth": int(queue_depth),
                "cache_hit": int(bool(cache_hit)),
                "display_fps": round(display_fps, 2) if display_fps is not None else None,
                "capture_encode_ms": round(float(capture_encode_ms), 2),
                "network_ms": round(float(network_ms), 2),
                "decode_ms": round(float(decode_ms), 2),
                "resize_ms": round(float(resize_ms), 2),
                "detect_ms": round(float(detect_ms), 2),
                "age_gender_ms": round(float(age_gender_ms), 2),
                "emotion_ms": round(float(emotion_ms), 2),
                "serialize_ms": round(float(serialize_ms), 2),
                "response_ms": round(float(response_ms), 2),
                "render_ms": round(float(render_ms), 2),
                "end_to_end_ms": round(max(0.0, e2e), 2),
            }
            self._samples.append(row)
            self._pending_csv.append(row)
            if len(self._pending_csv) >= self.batch_size or (ts_mono - self._last_flush_mono) >= 2.0:
                batch_to_write = list(self._pending_csv)
                self._pending_csv.clear()
                self._last_flush_mono = ts_mono

        if batch_to_write:
            self._write_csv_batch(batch_to_write)
        return row

    def update_latest_client_timings(
        self,
        *,
        client_id: str,
        seq: int,
        capture_encode_ms: float | None = None,
        network_ms: float | None = None,
        response_ms: float | None = None,
        render_ms: float | None = None,
        end_to_end_ms: float | None = None,
        display_fps: float | None = None,
    ) -> bool:
        """Backfill a matching client sample in memory (and in the CSV batch if still buffered)."""
        with self._lock:
            for item in reversed(self._samples):
                if item.get("seq") == int(seq) and item.get("client_id") == str(client_id)[:80]:
                    if capture_encode_ms is not None:
                        item["capture_encode_ms"] = round(float(capture_encode_ms), 2)
                    if network_ms is not None:
                        item["network_ms"] = round(float(network_ms), 2)
                    if response_ms is not None:
                        item["response_ms"] = round(float(response_ms), 2)
                    if render_ms is not None:
                        item["render_ms"] = round(float(render_ms), 2)
                    if end_to_end_ms is not None:
                        item["end_to_end_ms"] = round(float(end_to_end_ms), 2)
                    if display_fps is not None:
                        item["display_fps"] = round(float(display_fps), 2)
                    return True
        return False

    def flush(self) -> int:
        """Flush buffered CSV timing rows synchronously."""
        with self._lock:
            if not self._pending_csv:
                return 0
            batch = list(self._pending_csv)
            self._pending_csv.clear()
            self._last_flush_mono = time.monotonic()
        self._write_csv_batch(batch)
        return len(batch)

    def _write_csv_batch(self, rows: list[dict[str, Any]]) -> None:
        if not rows or not self.persist_csv:
            return
        try:
            from services.exports import sanitize_csv_cell

            safe_rows = [{k: sanitize_csv_cell(v) for k, v in row.items()} for row in rows]
            self.csv_path.parent.mkdir(parents=True, exist_ok=True)
            write_header = not self.csv_path.exists() or self.csv_path.stat().st_size == 0
            with self.csv_path.open("a", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(CSV_COLUMNS))
                if write_header:
                    writer.writeheader()
                writer.writerows(safe_rows)
        except Exception:
            pass

    def clear_prefix(self, client_prefix: str | None) -> int:
        """Remove all buffered/in-memory timing samples belonging to a session prefix."""
        prefix = str(client_prefix or "").strip()
        if not prefix:
            return 0
        with self._lock:
            before = len(self._samples)
            self._samples = deque(
                (r for r in self._samples if not str(r.get("client_id", "")).startswith(prefix)),
                maxlen=self._samples.maxlen,
            )
            self._pending_csv = [
                r for r in self._pending_csv if not str(r.get("client_id", "")).startswith(prefix)
            ]
            return before - len(self._samples)

    def reset(self, *, clear_csv: bool = False) -> None:
        """Clear in-memory samples (and optionally remove the CSV log)."""
        with self._lock:
            self._samples.clear()
            self._pending_csv.clear()
            self._last_flush_mono = time.monotonic()
        if clear_csv and self.csv_path.exists():
            try:
                self.csv_path.unlink()
            except Exception:
                pass

    def get_summary(
        self,
        window: int = 120,
        client_prefix: str | None = None,
        *,
        allow_global: bool = False,
    ) -> dict[str, Any]:
        """Compute rolling p50/p95/mean strictly scoped to `client_prefix` (fail-closed otherwise)."""
        prefix = str(client_prefix or "").strip()
        if not prefix and not allow_global:
            recent: list[dict[str, Any]] = []
        else:
            with self._lock:
                samples = (
                    [r for r in self._samples if str(r.get("client_id", "")).startswith(prefix)]
                    if prefix
                    else list(self._samples)
                )
                recent = samples[-max(1, int(window)):]
        if not recent:
            return {
                "sample_count": 0,
                "display_fps": None,
                "last_end_to_end_ms": 0.0,
                "cache_hit_rate": 0.0,
                "stages": {k: {"p50": 0.0, "p95": 0.0, "mean": 0.0, "last": 0.0} for k in STAGE_KEYS},
            }

        stages: dict[str, dict[str, float]] = {}
        for key in STAGE_KEYS:
            vals = [float(r.get(key, 0.0)) for r in recent]
            s = sorted(vals)
            stages[key] = {
                "p50": round(_percentile(s, 50.0), 2),
                "p95": round(_percentile(s, 95.0), 2),
                "mean": round(sum(s) / float(len(s)), 2),
                "last": round(vals[-1], 2),
            }
        cache_hits = sum(int(r.get("cache_hit", 0)) for r in recent)
        display_fps = next((row["display_fps"] for row in reversed(recent) if row["display_fps"] is not None), None)
        return {
            "sample_count": len(recent),
            "display_fps": display_fps,
            "last_end_to_end_ms": round(float(recent[-1].get("end_to_end_ms", 0.0)), 2),
            "cache_hit_rate": round((cache_hits / float(len(recent))) * 100.0, 1),
            "mode": str(recent[-1].get("mode", "live")),
            "stages": stages,
        }


_GLOBAL_TIMING_LOCK = threading.Lock()
_GLOBAL_TRACKER: LiveTimingTracker | None = None


def get_live_timing_tracker() -> LiveTimingTracker:
    """Return process-wide LiveTimingTracker singleton."""
    global _GLOBAL_TRACKER
    with _GLOBAL_TIMING_LOCK:
        if _GLOBAL_TRACKER is None:
            _GLOBAL_TRACKER = LiveTimingTracker()
            atexit.register(_GLOBAL_TRACKER.flush)
        return _GLOBAL_TRACKER


def render_live_timing_debug_html(summary: dict[str, Any]) -> str:
    """Render compact rolling p50/p95 per-stage table for Developer timing mode."""
    count = int(summary.get("sample_count", 0))
    display_fps = summary.get("display_fps")
    disp_fps = f"{display_fps:.1f}" if display_fps is not None else "—"
    e2e = float(summary.get("last_end_to_end_ms", 0.0))
    cache_pct = float(summary.get("cache_hit_rate", 0.0))
    stages = summary.get("stages", {})

    rows_html = []
    for key in STAGE_KEYS:
        st_row = stages.get(key, {})
        label = STAGE_LABELS.get(key, key)
        is_total = key == "end_to_end_ms"
        row_cls = ' style="font-weight:700;background:rgba(139,92,246,0.10);"' if is_total else ""
        rows_html.append(
            f"<tr{row_cls}>"
            f"<td style='padding:5px 8px;text-align:left;'>{label}</td>"
            f"<td style='padding:5px 8px;text-align:right;font-variant-numeric:tabular-nums;'>{float(st_row.get('p50', 0.0)):.1f} ms</td>"
            f"<td style='padding:5px 8px;text-align:right;font-variant-numeric:tabular-nums;'>{float(st_row.get('p95', 0.0)):.1f} ms</td>"
            f"<td style='padding:5px 8px;text-align:right;font-variant-numeric:tabular-nums;'>{float(st_row.get('last', 0.0)):.1f} ms</td>"
            f"</tr>"
        )

    return (
        "<div id='live-dev-timing-panel' style='margin-top:12px;padding:14px 16px;border-radius:12px;"
        "border:1px solid var(--border-color, #2B2745);background:var(--bg-secondary, rgba(24,21,43,0.7));font-size:12.5px;'>"
        "<div style='display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;gap:8px;flex-wrap:wrap;'>"
        "<span style='font-weight:700;color:var(--primary-text, #F8FAFC);'>Developer: Live Stage Timing (rolling p50 / p95)</span>"
        f"<span style='color:var(--secondary-text, #94A3B8);font-variant-numeric:tabular-nums;'>Samples: {count} · Display FPS: {disp_fps} · E2E: {e2e:.0f} ms · Track Cache: {cache_pct:.0f}%</span>"
        "</div>"
        "<table style='width:100%;border-collapse:collapse;color:var(--primary-text, #E2E8F0);'>"
        "<thead><tr style='border-bottom:1px solid var(--border-color, #2B2745);color:var(--secondary-text, #94A3B8);font-size:11.5px;'>"
        "<th style='padding:4px 8px;text-align:left;'>Stage</th>"
        "<th style='padding:4px 8px;text-align:right;'>p50</th>"
        "<th style='padding:4px 8px;text-align:right;'>p95</th>"
        "<th style='padding:4px 8px;text-align:right;'>Last</th>"
        "</tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody>"
        "</table>"
        "<div style='margin-top:6px;font-size:11px;color:var(--secondary-text, #94A3B8);'>Session-scoped live telemetry only (frames and face images stay in memory and are never saved).</div>"
        "</div>"
    )
