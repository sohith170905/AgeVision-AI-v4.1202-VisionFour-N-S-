"""AG-44B tight-crop preprocessing, kept separate from age/gender crops."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image


def preprocess_face(image: Image.Image, bbox):
    """Crop first to avoid full-frame copies, BGR-to-gray, INTER_AREA resize, then /255."""
    x, y, width, height = (int(round(float(value))) for value in bbox)
    if isinstance(image, Image.Image):
        image_width, image_height = image.size
        if image_width <= 0 or image_height <= 0:
            raise ValueError("Invalid image supplied to emotion preprocessing.")
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(image_width, x + width), min(image_height, y + height)
        if x2 <= x1 or y2 <= y1:
            raise ValueError("Emotion face crop is empty or outside the image.")
        crop_pil = image.crop((x1, y1, x2, y2))
        if crop_pil.mode != "RGB":
            crop_pil = crop_pil.convert("RGB")
        rgb_crop = np.asarray(crop_pil, dtype=np.uint8)
    else:
        arr = np.asarray(image)
        if arr.ndim not in (2, 3) or arr.size == 0:
            raise ValueError("Invalid image supplied to emotion preprocessing.")
        if arr.ndim == 3 and arr.shape[2] not in (3, 4):
            raise ValueError("Invalid image supplied to emotion preprocessing.")
        image_height, image_width = arr.shape[:2]
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(image_width, x + width), min(image_height, y + height)
        if x2 <= x1 or y2 <= y1:
            raise ValueError("Emotion face crop is empty or outside the image.")
        arr_slice = arr[y1:y2, x1:x2]
        if arr_slice.ndim == 3 and arr_slice.shape[2] == 3 and arr_slice.dtype == np.uint8:
            rgb_crop = arr_slice
        else:
            rgb_crop = np.asarray(Image.fromarray(arr_slice).convert("RGB"), dtype=np.uint8)

    if rgb_crop.ndim != 3 or rgb_crop.shape[2] != 3 or rgb_crop.size == 0:
        raise ValueError("Invalid image supplied to emotion preprocessing.")

    # Perform RGB->BGR and BGR->GRAY only on the small face crop (bitwise identical to full-frame).
    bgr_crop = cv2.cvtColor(rgb_crop, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (48, 48), interpolation=cv2.INTER_AREA)
    tensor = np.expand_dims(resized.astype(np.float32) / 255.0, axis=-1)
    return resized, tensor