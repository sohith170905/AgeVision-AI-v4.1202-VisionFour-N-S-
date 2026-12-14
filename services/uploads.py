"""Safe, in-memory image validation and decoding. No image bytes are written to disk."""
from __future__ import annotations

from io import BytesIO
import warnings

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
DEFAULT_MAX_IMAGE_DIMENSION = 16_384
DEFAULT_LIVE_MAX_BYTES = 4 * 1024 * 1024
DEFAULT_LIVE_MAX_PIXELS = 16_000_000
DEFAULT_LIVE_MAX_DIMENSION = 4096


class ImageValidationError(ValueError):
    """User-correctable image upload or live-frame validation error."""


def sniff_image_format(image_bytes: bytes) -> str | None:
    """Inspect magic bytes so non-JPG/PNG/WEBP containers never reach native image decoders."""
    if len(image_bytes) < 12:
        return None
    if image_bytes.startswith(b"\xff\xd8\xff"):
        return "JPEG"
    if image_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "PNG"
    if image_bytes[:4] == b"RIFF" and image_bytes[8:12] == b"WEBP":
        return "WEBP"
    return None


def validate_image_header(
    image_bytes: bytes,
    *,
    max_bytes: int,
    max_pixels: int,
    max_dimension: int = DEFAULT_MAX_IMAGE_DIMENSION,
) -> tuple[str, int, int]:
    """Validate payload size, magic signature, header format, dimensions, and pixel budget without decoding raster pixels."""
    if not isinstance(image_bytes, (bytes, bytearray, memoryview)) or len(image_bytes) == 0:
        raise ImageValidationError("Choose a non-empty JPG, PNG, or WEBP image.")
    raw = bytes(image_bytes) if not isinstance(image_bytes, bytes) else image_bytes
    if len(raw) > int(max_bytes):
        limit_mb = max(1, int(max_bytes) // (1024 * 1024))
        raise ImageValidationError(f"Image exceeds the {limit_mb} MB upload limit.")

    sniffed = sniff_image_format(raw)
    if sniffed is None:
        raise ImageValidationError("This file is not a valid supported image. Use a JPG, PNG, or WEBP image.")

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(raw), formats=["JPEG", "PNG", "WEBP"]) as source:
                fmt = str(source.format or "").upper()
                width, height = int(source.width), int(source.height)
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ImageValidationError("This file is not a valid supported image.") from exc

    if fmt not in ALLOWED_FORMATS or fmt != sniffed:
        raise ImageValidationError("This file is not a valid supported image. Use a JPG, PNG, or WEBP image.")
    if width <= 0 or height <= 0 or width > int(max_dimension) or height > int(max_dimension) or (width * height) > int(max_pixels):
        raise ImageValidationError("Image dimensions are too large to process safely.")
    return fmt, width, height


def decode_image(
    image_bytes: bytes,
    *,
    max_bytes: int,
    max_pixels: int,
    max_dimension: int = DEFAULT_MAX_IMAGE_DIMENSION,
) -> Image.Image:
    """Validate headers first and safely decode an uploaded JPG, PNG, or WEBP into sanitized RGB PIL Image."""
    validate_image_header(image_bytes, max_bytes=max_bytes, max_pixels=max_pixels, max_dimension=max_dimension)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(image_bytes), formats=["JPEG", "PNG", "WEBP"]) as source:
                if source.format not in ALLOWED_FORMATS:
                    raise ImageValidationError("Use a JPG, PNG, or WEBP image.")
                if source.width <= 0 or source.height <= 0 or source.width * source.height > max_pixels:
                    raise ImageValidationError("Image dimensions are too large to process safely.")
                source.load()
                try:
                    transposed = ImageOps.exif_transpose(source)
                except Exception:
                    transposed = source
                image = transposed.convert("RGB")
                image.info.clear()
                return image
    except ImageValidationError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError, EOFError, MemoryError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ImageValidationError("This file is not a valid supported image.") from exc


def decode_live_frame_bgr(
    image_bytes: bytes,
    *,
    max_bytes: int = DEFAULT_LIVE_MAX_BYTES,
    max_pixels: int = DEFAULT_LIVE_MAX_PIXELS,
    max_dimension: int = DEFAULT_LIVE_MAX_DIMENSION,
) -> np.ndarray:
    """Pre-validate container signature and pixel bounds before native cv2.imdecode on live frames."""
    _, hdr_w, hdr_h = validate_image_header(
        image_bytes,
        max_bytes=max_bytes,
        max_pixels=max_pixels,
        max_dimension=max_dimension,
    )
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if (
        bgr is None
        or bgr.size == 0
        or bgr.ndim != 3
        or int(bgr.shape[2]) != 3
        or int(bgr.shape[1]) != hdr_w
        or int(bgr.shape[0]) != hdr_h
    ):
        raise ImageValidationError("Invalid or malformed live frame payload.")
    return bgr
