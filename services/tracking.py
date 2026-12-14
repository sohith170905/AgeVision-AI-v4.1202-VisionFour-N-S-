from collections import deque
from dataclasses import dataclass, field
import statistics
import time
from typing import Any


def iou(a, b):
    ax, ay, aw, ah = map(float, a)
    bx, by, bw, bh = map(float, b)
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = aw * ah + bw * bh - intersection
    return intersection / union if union > 0 else 0.0


def _ema_box(prev_box, det_box, overlap: float):
    """Smooth bounding box with adaptive EMA to cut micro-jitter without motion lag."""
    alpha = 0.78 if overlap < 0.45 else 0.56
    return tuple(alpha * float(d) + (1.0 - alpha) * float(p) for p, d in zip(prev_box, det_box))


@dataclass
class _Track:
    box: tuple[float, float, float, float]
    track_id: int = 0
    ages: deque = field(default_factory=lambda: deque(maxlen=5))
    genders: deque = field(default_factory=lambda: deque(maxlen=5))
    gender_confs: deque = field(default_factory=lambda: deque(maxlen=5))
    emotions: deque = field(default_factory=lambda: deque(maxlen=5))
    missing: int = 0
    last_seen_ts: float = 0.0
    last_infer_ts: float = 0.0
    last_emotion_ts: float = 0.0
    last_prediction: dict[str, Any] | None = None
    last_emotion_conf: float | None = None
    crop_uri: str | None = None
    stable_gender: str | None = None
    stable_gender_conf: float = 0.0


class TemporalFaceTracker:
    """Greedy IoU tracker with short-window smoothing; holds no persistent image buffers."""

    def __init__(
        self,
        threshold: float = 0.25,
        window: int = 5,
        age_alpha: float = 0.35,
        max_missing: int = 2,
        max_stale_s: float = 0.35,
    ):
        self.threshold = threshold
        self.window = max(1, int(window))
        self.age_alpha = age_alpha
        self.max_missing = max_missing
        self.max_stale_s = max_stale_s
        self._next_id = 1
        self._tracks: list[_Track] = []

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1

    def _new_track(self, box, ts: float = 0.0) -> _Track:
        tid = self._next_id
        self._next_id += 1
        return _Track(
            box=tuple(float(v) for v in box),
            track_id=tid,
            ages=deque(maxlen=self.window),
            genders=deque(maxlen=self.window),
            gender_confs=deque(maxlen=self.window),
            emotions=deque(maxlen=self.window),
            last_seen_ts=ts,
        )

    @staticmethod
    def _age_group(age: int) -> str:
        low = max(0, (int(age) // 10) * 10)
        high = low + 9 if low < 110 else 116
        return f"{low}-{high}"

    @staticmethod
    def _majority(items: deque):
        if not items:
            return None
        counts = {value: items.count(value) for value in set(items)}
        best = max(counts.values())
        return next(value for value in reversed(items) if counts[value] == best)

    def _build_stabilized(self, track: _Track, base_prediction: dict[str, Any] | None = None) -> dict[str, Any] | None:
        src = base_prediction if base_prediction is not None else track.last_prediction
        if src is None:
            return None
        smoothed = dict(src)
        if track.ages:
            med_age = float(statistics.median(track.ages))
            age_int = max(0, min(116, int(round(med_age))))
            age_low = max(0, age_int - 3)
            age_high = min(116, age_int + 3)
            smoothed["age"] = age_int
            smoothed["age_raw"] = round(med_age, 2)
            smoothed["age_low"] = age_low
            smoothed["age_high"] = age_high
            smoothed["age_range"] = f"{age_low}\u2013{age_high}"
            smoothed["age_group"] = self._age_group(age_int)
        if track.stable_gender:
            smoothed["gender"] = track.stable_gender
        elif track.genders:
            smoothed["gender"] = self._majority(track.genders)
        if track.emotions:
            smoothed["emotion"] = self._majority(track.emotions)
            if track.last_emotion_conf is not None:
                smoothed["emotion_confidence"] = track.last_emotion_conf
        if track.track_id:
            smoothed["track_id"] = track.track_id
        return smoothed

    def update(self, boxes: list[tuple], predictions: list[dict[str, Any]]):
        tracks = self._tracks
        used: set[int] = set()
        next_tracks: list[_Track] = []
        output = []
        ts = time.monotonic()
        for box, prediction in zip(boxes, predictions):
            match_index, score = None, self.threshold
            for index, track in enumerate(tracks):
                if index in used:
                    continue
                candidate = iou(box, track.box)
                if candidate > score:
                    match_index, score = index, candidate
            if match_index is not None:
                track = tracks[match_index]
                used.add(match_index)
                track.box = _ema_box(track.box, box, score)
            else:
                track = self._new_track(box, ts=ts)
            track.missing = 0
            track.last_seen_ts = ts
            raw_age = float(prediction.get("age", 0.0))
            if not track.ages:
                ema_age = raw_age
            else:
                prev_ema = float(track.last_prediction.get("_ema_age", track.ages[-1])) if track.last_prediction else float(track.ages[-1])
                ema_age = self.age_alpha * raw_age + (1.0 - self.age_alpha) * prev_ema
            track.ages.append(raw_age)
            gender = prediction.get("gender")
            if gender:
                track.genders.append(gender)
            emotion = prediction.get("emotion")
            if emotion:
                track.emotions.append(emotion)
            track.last_prediction = dict(prediction)
            track.last_prediction["_ema_age"] = ema_age
            track.last_infer_ts = ts
            next_tracks.append(track)
            smoothed = dict(prediction)
            smoothed["age"] = int(round(ema_age))
            if track.genders:
                smoothed["gender"] = self._majority(track.genders)
            if track.emotions:
                smoothed["emotion"] = self._majority(track.emotions)
            output.append(smoothed)
        self._tracks = next_tracks
        return output

    def update_boxes(
        self,
        boxes: list[tuple[float, float, float, float]],
        now: float | None = None,
        *,
        sort_left_to_right: bool = False,
    ) -> list[dict[str, Any]]:
        ts = time.monotonic() if now is None else float(now)
        used: set[int] = set()
        for det_box in boxes:
            match_index, score = None, self.threshold
            for index, track in enumerate(self._tracks):
                if index in used:
                    continue
                candidate = iou(det_box, track.box)
                if candidate > score:
                    match_index, score = index, candidate
            if match_index is not None:
                track = self._tracks[match_index]
                used.add(match_index)
                track.box = _ema_box(track.box, det_box, score)
                track.missing = 0
                track.last_seen_ts = ts
            else:
                track = self._new_track(det_box, ts=ts)
                self._tracks.append(track)
                used.add(len(self._tracks) - 1)

        kept: list[_Track] = []
        for idx, track in enumerate(self._tracks):
            if idx not in used:
                track.missing += 1
            if track.missing <= self.max_missing and (ts - track.last_seen_ts) <= self.max_stale_s:
                kept.append(track)

        # Suppress overlapping duplicate tracks that converge onto the same face
        if len(kept) > 1:
            kept.sort(
                key=lambda t: (
                    t.missing == 0,
                    t.last_prediction is not None,
                    len(t.ages),
                    -t.track_id,
                ),
                reverse=True,
            )
            deduped: list[_Track] = []
            for track in kept:
                bx, by, bw, bh = track.box
                bcx, bcy = bx + 0.5 * bw, by + 0.5 * bh
                barea = max(bw * bh, 1e-12)
                is_dup = False
                for existing in deduped:
                    ex, ey, ew, eh = existing.box
                    ix = max(0.0, min(bx + bw, ex + ew) - max(bx, ex))
                    iy = max(0.0, min(by + bh, ey + eh) - max(by, ey))
                    inter = ix * iy
                    if inter <= 0.0:
                        continue
                    ecx, ecy = ex + 0.5 * ew, ey + 0.5 * eh
                    center_inside = (ex <= bcx <= ex + ew and ey <= bcy <= ey + eh) or (
                        bx <= ecx <= bx + bw and by <= ecy <= by + bh
                    )
                    smaller = min(barea, max(ew * eh, 1e-12))
                    if iou(track.box, existing.box) > 0.28 or (center_inside and (inter / smaller) > 0.30):
                        is_dup = True
                        break
                if not is_dup:
                    deduped.append(track)
            kept = deduped

        self._tracks = kept
        return self.snapshot_state(now=ts, sort_left_to_right=sort_left_to_right)

    def pending_attr_targets(self, now: float | None = None, interval_s: float = 0.50) -> list[tuple[int, tuple[float, float, float, float]]]:
        ts = time.monotonic() if now is None else float(now)
        return [
            (t.track_id, t.box)
            for t in self._tracks
            if t.missing == 0 and (t.last_prediction is None or (ts - t.last_infer_ts) >= interval_s)
        ]

    def pending_emotion_targets(self, now: float | None = None, interval_s: float = 1.35) -> list[tuple[int, tuple[float, float, float, float]]]:
        ts = time.monotonic() if now is None else float(now)
        return [
            (t.track_id, t.box)
            for t in self._tracks
            if t.missing == 0 and (not t.emotions or (ts - t.last_emotion_ts) >= interval_s)
        ]

    def record_prediction(self, track_id: int, prediction: dict[str, Any], now: float | None = None, crop_uri: str | None = None) -> None:
        ts = time.monotonic() if now is None else float(now)
        for track in self._tracks:
            if track.track_id == track_id:
                raw_age = prediction.get("age_raw", prediction.get("age"))
                if raw_age is not None:
                    track.ages.append(float(raw_age))
                gender = prediction.get("gender")
                gconf = float(prediction.get("gender_confidence", 90.0) or 0.0)
                if gender:
                    track.genders.append(gender)
                    track.gender_confs.append(gconf)
                    if track.stable_gender is None:
                        track.stable_gender = str(gender)
                        track.stable_gender_conf = gconf
                    elif gender == track.stable_gender:
                        track.stable_gender_conf = 0.5 * track.stable_gender_conf + 0.5 * gconf
                    else:
                        new_cnt = track.genders.count(gender)
                        cur_cnt = track.genders.count(track.stable_gender)
                        if (gconf >= 72.0 and new_cnt >= cur_cnt) or (
                            new_cnt > cur_cnt and gconf >= track.stable_gender_conf - 5.0
                        ):
                            track.stable_gender = str(gender)
                            track.stable_gender_conf = gconf
                track.last_prediction = dict(prediction)
                track.last_infer_ts = ts
                if crop_uri is not None:
                    track.crop_uri = crop_uri
                break

    def record_emotion(self, track_id: int, emotion_result: dict[str, Any] | None, now: float | None = None) -> None:
        ts = time.monotonic() if now is None else float(now)
        for track in self._tracks:
            if track.track_id == track_id:
                if emotion_result and emotion_result.get("emotion"):
                    track.emotions.append(str(emotion_result["emotion"]))
                    if "confidence" in emotion_result:
                        track.last_emotion_conf = float(emotion_result["confidence"])
                track.last_emotion_ts = ts
                break

    def clear_emotions(self) -> None:
        for track in self._tracks:
            track.emotions.clear()
            track.last_emotion_conf = None
            track.last_emotion_ts = 0.0

    def snapshot_state(self, now: float | None = None, *, sort_left_to_right: bool = False) -> list[dict[str, Any]]:
        ts = time.monotonic() if now is None else float(now)
        items: list[dict[str, Any]] = []
        ordered_tracks = (
            sorted(self._tracks, key=lambda t: (round(float(t.box[0]), 4), round(float(t.box[1]), 4), t.track_id))
            if sort_left_to_right
            else sorted(self._tracks, key=lambda t: t.track_id)
        )
        for track in ordered_tracks:
            if (ts - track.last_seen_ts) > self.max_stale_s:
                continue
            items.append({
                "track_id": track.track_id,
                "box": track.box,
                "prediction": self._build_stabilized(track),
                "crop_uri": track.crop_uri,
            })
        return items
