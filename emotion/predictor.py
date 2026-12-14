"""Multi-face AG-44B emotion predictor with source-compatible probability TTA."""

from __future__ import annotations

import threading
import time

import numpy as np
from PIL import Image

from .face_detection import detect_faces
from .preprocessing import preprocess_face
from .tta import STANDARD, TTA5, build_input_batch


class EmotionPredictor:
    def __init__(self, model, classes, face_detector, *, model_lock=None):
        self.model = model
        self.classes = tuple(classes)
        self.face_detector = face_detector
        self.model_lock = threading.RLock() if model_lock is None else model_lock
        if len(self.classes) != 7:
            raise ValueError("AG-44B must have seven emotion classes.")

    def predict(
        self,
        image,
        mode=TTA5,
        boxes=None,
        *,
        batch_size: int = 16,
        progress_cb=None,
        cancel_check=None,
        deadline_monotonic: float | None = None,
    ):
        """Predict each face; confidence is the top averaged softmax probability."""
        started = time.perf_counter()
        if not isinstance(image, Image.Image):
            try:
                image = Image.fromarray(np.asarray(image))
            except Exception as exc:
                raise ValueError("Invalid image supplied for emotion prediction.") from exc
        if image.mode != "RGB":
            image = image.convert("RGB")
        if image.width <= 0 or image.height <= 0:
            raise ValueError("The image is empty.")
        if mode not in (STANDARD, TTA5):
            raise ValueError("Emotion mode must be 'standard' or 'tta5'.")

        face_boxes = detect_faces(image, self.face_detector) if boxes is None else [
            tuple(int(round(float(v))) for v in box)
            for box in boxes
            if len(box) == 4 and float(box[2]) > 0 and float(box[3]) > 0
        ]
        results = []
        total_faces = len(face_boxes)
        chunk_faces = max(1, int(batch_size))
        use_direct_call = callable(self.model)

        for start_idx in range(0, total_faces, chunk_faces):
            if cancel_check is not None and cancel_check():
                break
            if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic and results:
                break

            chunk_boxes = face_boxes[start_idx:start_idx + chunk_faces]
            chunk_started = time.perf_counter()
            view_batches = []
            for bbox in chunk_boxes:
                gray, _ = preprocess_face(image, bbox)
                view_batches.append(build_input_batch(gray, mode))

            views_per_face = int(view_batches[0].shape[0])
            flat_batch = np.ascontiguousarray(np.concatenate(view_batches, axis=0), dtype=np.float32)

            with self.model_lock:
                if use_direct_call:
                    raw = self.model(flat_batch, training=False)
                else:
                    raw = self.model.predict(flat_batch, batch_size=len(flat_batch), verbose=0)

            probabilities = np.asarray(raw, dtype=np.float32)
            if probabilities.ndim == 1:
                probabilities = probabilities[None, :]
            expected_shape = (len(chunk_boxes) * views_per_face, len(self.classes))
            if probabilities.shape != expected_shape:
                raise RuntimeError(f"Unexpected AG-44B prediction shape: {probabilities.shape}")
            if not np.all(np.isfinite(probabilities)):
                raise RuntimeError("AG-44B returned non-finite probabilities.")

            per_face_probs = probabilities.reshape(len(chunk_boxes), views_per_face, len(self.classes))
            per_face_ms = ((time.perf_counter() - chunk_started) * 1000.0) / float(len(chunk_boxes))

            for offset, bbox in enumerate(chunk_boxes):
                # The verified evaluator takes the equal arithmetic mean of the
                # softmax vectors without a second normalization step.
                averaged = per_face_probs[offset].mean(axis=0, dtype=np.float32)
                index = int(np.argmax(averaged))
                probability_map = {
                    name.lower(): float(averaged[i])
                    for i, name in enumerate(self.classes)
                }
                results.append({
                    "face_id": start_idx + offset + 1,
                    "bbox": tuple(bbox),
                    "emotion": self.classes[index],
                    "confidence": float(averaged[index] * 100.0),
                    "probabilities": probability_map,
                    "inference_mode": mode,
                    "inference_latency_ms": per_face_ms,
                })

            if progress_cb is not None:
                progress_cb(len(results), total_faces)

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        for item in results:
            item["total_latency_ms"] = elapsed_ms
        return results
