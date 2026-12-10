"""Canonical image validation, EXIF-stripping, and normalization pipeline.

Shared directly between training/evaluation scripts and FastAPI inference
endpoints to guarantee training-inference preprocessing parity.
"""

from __future__ import annotations

import hashlib
import io
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB
MIN_IMAGE_DIM = 16
MAX_IMAGE_DIM = 8192

HANDWRITING_CANVAS_H = 128
HANDWRITING_CANVAS_W = 384
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

SIGNATURE_CANVAS_SIZE = (224, 224)
SIGNATURE_MODEL_SIZE = (128, 128)


class ImageValidationError(ValueError):
    """Raised when an uploaded image fails type, magic-byte, size, or decode checks."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def image_pixel_sha256(img: Image.Image) -> str:
    return hashlib.sha256(img.tobytes()).hexdigest()


def detect_image_magic(data: bytes) -> str | None:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def validate_and_decode_image(
    raw_bytes: bytes,
    declared_content_type: str | None = None,
    max_bytes: int = MAX_IMAGE_BYTES,
) -> tuple[Image.Image, str]:
    """Validate file size, magic bytes, and pixel dimensions, and strip EXIF metadata."""
    if not raw_bytes:
        raise ImageValidationError("Uploaded file is empty (0 bytes).")
    if len(raw_bytes) > max_bytes:
        raise ImageValidationError(
            f"Uploaded file exceeds {max_bytes // (1024 * 1024)} MB limit."
        )

    detected_mime = detect_image_magic(raw_bytes)
    if detected_mime is None:
        raise ImageValidationError(
            "Unsupported or invalid image file. Only PNG, JPEG, and WebP are accepted."
        )

    if declared_content_type:
        norm_decl = declared_content_type.lower().split(";")[0].strip()
        if norm_decl == "image/jpg":
            norm_decl = "image/jpeg"
        if norm_decl in ("image/png", "image/jpeg", "image/webp") and norm_decl != detected_mime:
            raise ImageValidationError(
                f"Declared content type ({norm_decl}) does not match file signature ({detected_mime})."
            )

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.load()
            transposed = ImageOps.exif_transpose(img)
            w, h = transposed.size
            if w < MIN_IMAGE_DIM or h < MIN_IMAGE_DIM:
                raise ImageValidationError(
                    f"Image dimensions ({w}x{h}) are smaller than minimum {MIN_IMAGE_DIM}x{MIN_IMAGE_DIM}."
                )
            if w > MAX_IMAGE_DIM or h > MAX_IMAGE_DIM:
                raise ImageValidationError(
                    f"Image dimensions ({w}x{h}) exceed maximum {MAX_IMAGE_DIM}x{MAX_IMAGE_DIM}."
                )
            # Copy raw pixel data into a new Image to strip all EXIF/metadata
            clean = Image.new(transposed.mode, transposed.size)
            clean.putdata(list(transposed.getdata()))
            if transposed.mode == "P" and "transparency" in transposed.info:
                clean = transposed.convert("RGBA")
            return clean, detected_mime
    except ImageValidationError:
        raise
    except Exception as exc:
        raise ImageValidationError(f"Could not decode image: {exc}") from exc


def _flatten_uneven_illumination(gray_arr: np.ndarray, spread_threshold: float = 24.0) -> np.ndarray:
    """Flatten uneven phone/notebook shadow gradients while preserving uniform clean scans."""
    paper = gray_arr[gray_arr >= 170]
    if paper.size == 0:
        return gray_arr
    spread = float(np.percentile(paper, 90) - np.percentile(paper, 10))
    if spread <= spread_threshold:
        return gray_arr
    h, w = gray_arr.shape
    k = min(41, max(19, (min(h, w) // 4) | 1))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bg = cv2.morphologyEx(gray_arr, cv2.MORPH_CLOSE, kernel)
    bg_s = cv2.GaussianBlur(bg, (0, 0), sigmaX=max(3.0, k / 5.0))
    flat = (gray_arr.astype(np.float32) / np.maximum(bg_s.astype(np.float32), 8.0)) * 248.0
    return np.clip(flat, 0, 255).astype(np.uint8)


def normalize_handwriting_image(
    img: Image.Image, target_height: int = HANDWRITING_CANVAS_H, pad_px: int = 6
) -> Image.Image:
    """Normalize a raw handwriting image to grayscale, fixed height, and even contrast."""
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        gray = Image.alpha_composite(bg, rgba).convert("L")
    else:
        gray = img.convert("L")

    arr = _flatten_uneven_illumination(np.asarray(gray, dtype=np.uint8))
    gray = Image.fromarray(arr, mode="L")
    mask = arr < 235
    if np.any(mask):
        ys, xs = np.where(mask)
        y0 = max(0, int(ys.min()) - pad_px)
        y1 = min(arr.shape[0], int(ys.max()) + pad_px + 1)
        x0 = max(0, int(xs.min()) - pad_px)
        x1 = min(arr.shape[1], int(xs.max()) + pad_px + 1)
        gray = gray.crop((x0, y0, x1, y1))

    gray = ImageOps.autocontrast(gray, cutoff=0.5)

    w, h = gray.size
    if h <= 0:
        h = 1
    new_w = max(16, int(round(w * (target_height / h))))
    return gray.resize((new_w, target_height), Image.Resampling.BICUBIC)


def _handwriting_canvas_to_tensor(canvas: Image.Image) -> np.ndarray:
    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    rgb = np.stack([arr, arr, arr], axis=-1)  # (H, W, 3)
    norm = (rgb - IMAGENET_MEAN) / IMAGENET_STD
    return np.transpose(norm, (2, 0, 1)).astype(np.float32)


def extract_handwriting_tile_arrays(
    norm_img: Image.Image,
    target_h: int = HANDWRITING_CANVAS_H,
    target_w: int = HANDWRITING_CANVAS_W,
    max_tiles: int = 6,
) -> list[np.ndarray]:
    """Extract native-scale (3, H, W) horizontal tiles without vertically crushing wide lines."""
    gray = norm_img.convert("L")
    w, h = gray.size
    if h != target_h:
        new_w = max(16, int(round(w * (target_h / max(1, h)))))
        gray = gray.resize((new_w, target_h), Image.Resampling.BICUBIC)
        w = new_w

    if w <= target_w:
        canvas = Image.new("L", (target_w, target_h), 255)
        canvas.paste(gray, ((target_w - w) // 2, 0))
        return [_handwriting_canvas_to_tensor(canvas)]

    max_x = w - target_w
    if max_tiles <= 1:
        x0 = max_x // 2
        return [_handwriting_canvas_to_tensor(gray.crop((x0, 0, x0 + target_w, target_h)))]

    n_tiles = min(max_tiles, max(2, math.ceil(w / 256)))
    xs = [int(round(i * max_x / (n_tiles - 1))) for i in range(n_tiles)]
    return [
        _handwriting_canvas_to_tensor(gray.crop((x0, 0, x0 + target_w, target_h)))
        for x0 in xs
    ]


def handwriting_normalized_to_tensor_array(
    norm_img: Image.Image,
    target_h: int = HANDWRITING_CANVAS_H,
    target_w: int = HANDWRITING_CANVAS_W,
) -> np.ndarray:
    """Convert normalized 128px-height grayscale handwriting to a center (3, H, W) tile."""
    return extract_handwriting_tile_arrays(
        norm_img, target_h=target_h, target_w=target_w, max_tiles=1
    )[0]


def compute_handwriting_quality_warnings(raw_img: Image.Image) -> list[dict]:
    """Compute lightweight image quality warnings matching frontend heuristics."""
    w, h = raw_img.size
    gray = raw_img.convert("L")
    max_side = 360
    scale = min(1.0, max_side / max(w, h))
    sw = max(24, int(round(w * scale)))
    sh = max(24, int(round(h * scale)))
    small = np.asarray(gray.resize((sw, sh), Image.Resampling.BILINEAR), dtype=np.float32)

    lap = cv2.Laplacian(small, cv2.CV_32F)
    blur_score = float(np.var(lap))
    glare_ratio = float(np.mean(small >= 248.0))
    ink_coverage = float(np.mean(small < 170.0))
    paper = small[small >= 170.0]
    paper_spread = (
        float(np.percentile(paper, 90) - np.percentile(paper, 10))
        if paper.size > 0
        else 0.0
    )
    paper_shade_ratio = float(np.mean((small >= 140.0) & (small < 225.0)))

    mx = max(2, int(round(sw * 0.04)))
    my = max(2, int(round(sh * 0.06)))
    border_mask = np.zeros_like(small, dtype=bool)
    border_mask[:my, :] = True
    border_mask[-my:, :] = True
    border_mask[:, :mx] = True
    border_mask[:, -mx:] = True
    border_ink_ratio = float(np.mean(small[border_mask] < 165.0))

    warnings: list[dict] = []
    if h > w * 1.25:
        warnings.append(
            {
                "code": "wrong_orientation",
                "label": "Portrait / Sideways Orientation",
                "detail": (
                    f"Image is taller than wide ({w}x{h} px). Sideways text or vertical "
                    f"notebook strips compress severely when normalized to {HANDWRITING_CANVAS_H}x{HANDWRITING_CANVAS_W}."
                ),
            }
        )
    elif (w / max(1, h)) < 1.8 and h >= 180:
        warnings.append(
            {
                "code": "multi_line_crop",
                "label": "Tall / Multi-Line Crop Risk",
                "detail": (
                    f"Tall crop aspect ({w}x{h} px) suggests multiple stacked lines or extra margins; "
                    f"single horizontal text lines match training preprocessing."
                ),
            }
        )
    if w < 256 or h < 64:
        warnings.append(
            {
                "code": "low_resolution",
                "label": "Low Resolution",
                "detail": f"Image is {w}x{h} px; fine stroke details may be lost below ~256x64 px.",
            }
        )
    if blur_score < 180.0:
        warnings.append(
            {
                "code": "blur",
                "label": "Possible Focus / Motion Blur",
                "detail": f"Low Laplacian edge sharpness score ({blur_score:.0f}).",
            }
        )
    if (
        0.10 < glare_ratio < 0.85
        and ink_coverage < 0.25
        and paper_shade_ratio >= 0.12
        and paper_spread >= 28.0
    ):
        warnings.append(
            {
                "code": "glare",
                "label": "Uneven Lighting / Glare Risk",
                "detail": f"{glare_ratio * 100:.0f}% near-clipped highlights alongside shaded regions (paper spread {paper_spread:.0f}).",
            }
        )
    if border_ink_ratio > 0.08 or ink_coverage < 0.008:
        warnings.append(
            {
                "code": "poor_crop",
                "label": "Poor Crop / Framing",
                "detail": "Foreground ink touches image borders or covers <0.8% of frame.",
            }
        )
    return warnings


def normalize_signature_image(
    img: Image.Image, target_size: tuple[int, int] = SIGNATURE_CANVAS_SIZE, pad_px: int = 12
) -> Image.Image:
    """Normalize a signature onto a white square canvas via local background flattening + adaptive Otsu."""
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        gray = Image.alpha_composite(bg, rgba).convert("L")
    else:
        gray = img.convert("L")

    arr = np.asarray(gray, dtype=np.uint8)
    if float(np.median(arr)) < 127.0:
        arr = 255 - arr

    h, w = arr.shape
    k = min(51, max(21, (min(h, w) // 6) | 1))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bg_closed = cv2.morphologyEx(arr, cv2.MORPH_CLOSE, kernel)
    bg_smooth = cv2.GaussianBlur(bg_closed, (0, 0), sigmaX=max(3.0, k / 4.0))
    flat = np.clip(
        (arr.astype(np.float32) / np.maximum(bg_smooth.astype(np.float32), 8.0)) * 255.0,
        0,
        255,
    ).astype(np.uint8)

    otsu_thr, binary = cv2.threshold(flat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if otsu_thr > 235:
        _, binary = cv2.threshold(flat, 220, 255, cv2.THRESH_BINARY)
    if np.mean(binary) < 127:
        binary = 255 - binary

    fg = (binary < 128).astype(np.uint8)
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    if n_lbl > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        if len(areas) > 0 and areas.max() >= 12:
            keep = np.zeros_like(fg)
            for idx in range(1, n_lbl):
                if stats[idx, cv2.CC_STAT_AREA] >= 3:
                    keep[labels == idx] = 1
            binary = np.where(keep == 1, 0, 255).astype(np.uint8)

    fg_mask = binary < 128
    if np.any(fg_mask):
        ys, xs = np.where(fg_mask)
        y0 = max(0, int(ys.min()) - pad_px)
        y1 = min(binary.shape[0], int(ys.max()) + pad_px + 1)
        x0 = max(0, int(xs.min()) - pad_px)
        x1 = min(binary.shape[1], int(xs.max()) + pad_px + 1)
        cropped = Image.fromarray(binary[y0:y1, x0:x1], mode="L")
    else:
        cropped = Image.fromarray(binary, mode="L")

    tw, th = target_size
    cw, ch = cropped.size
    scale = min((tw - 16) / max(1, cw), (th - 16) / max(1, ch))
    nw = max(1, int(round(cw * scale)))
    nh = max(1, int(round(ch * scale)))
    resized = cropped.resize((nw, nh), Image.Resampling.BICUBIC)

    canvas = Image.new("L", target_size, 255)
    canvas.paste(resized, ((tw - nw) // 2, (th - nh) // 2))
    return canvas


def signature_normalized_to_tensor_array(
    norm_img: Image.Image, target_size: tuple[int, int] = SIGNATURE_MODEL_SIZE
) -> np.ndarray:
    """Convert normalized signature canvas to (1, H, W) float32 ink-intensity array in [0, 1]."""
    gray = norm_img.convert("L")
    if gray.size != target_size:
        gray = gray.resize(target_size, Image.Resampling.BICUBIC)
    # Invert so ink strokes = 1.0 and clean white background = 0.0
    arr = 1.0 - (np.asarray(gray, dtype=np.float32) / 255.0)
    return arr[np.newaxis, :, :].astype(np.float32)


def single_signature_normalized_to_tensor_array(
    norm_img: Image.Image, target_size: tuple[int, int] = SIGNATURE_CANVAS_SIZE
) -> np.ndarray:
    """Convert normalized 224x224 signature canvas to (3, H, W) ImageNet-normalized array."""
    gray = norm_img.convert("L")
    if gray.size != target_size:
        gray = gray.resize(target_size, Image.Resampling.BICUBIC)
    arr = np.asarray(gray, dtype=np.float32) / 255.0
    rgb = np.stack([arr, arr, arr], axis=-1)
    norm = (rgb - IMAGENET_MEAN) / IMAGENET_STD
    return np.transpose(norm, (2, 0, 1)).astype(np.float32)


def compute_signature_quality_warnings(raw_img: Image.Image) -> list[dict]:
    """Compute lightweight image-quality checks for single-image signature uploads."""
    w, h = raw_img.size
    gray = raw_img.convert("L")
    max_side = 360
    scale = min(1.0, max_side / max(w, h))
    sw = max(24, int(round(w * scale)))
    sh = max(24, int(round(h * scale)))
    small = np.asarray(gray.resize((sw, sh), Image.Resampling.BILINEAR), dtype=np.float32)

    lap = cv2.Laplacian(small, cv2.CV_32F)
    blur_score = float(np.var(lap))
    glare_ratio = float(np.mean(small >= 248.0))
    ink_coverage = float(np.mean(small < 170.0))
    paper = small[small >= 170.0]
    paper_spread = (
        float(np.percentile(paper, 90) - np.percentile(paper, 10))
        if paper.size > 0
        else 0.0
    )
    paper_shade_ratio = float(np.mean((small >= 140.0) & (small < 225.0)))

    mx = max(2, int(round(sw * 0.04)))
    my = max(2, int(round(sh * 0.04)))
    border_mask = np.zeros_like(small, dtype=bool)
    border_mask[:my, :] = True
    border_mask[-my:, :] = True
    border_mask[:, :mx] = True
    border_mask[:, -mx:] = True
    border_ink_ratio = float(np.mean(small[border_mask] < 165.0))

    warnings: list[dict] = []
    if w < 160 or h < 64:
        warnings.append(
            {
                "code": "low_resolution",
                "label": "Low Resolution",
                "detail": f"Signature image is {w}x{h} px; fine stroke edges may be lost below ~160x64 px.",
            }
        )
    if blur_score < 120.0:
        warnings.append(
            {
                "code": "blur",
                "label": "Possible Focus / Motion Blur",
                "detail": f"Low Laplacian edge sharpness score ({blur_score:.0f}).",
            }
        )
    if (
        0.10 < glare_ratio < 0.85
        and ink_coverage < 0.25
        and paper_shade_ratio >= 0.12
        and paper_spread >= 28.0
    ):
        warnings.append(
            {
                "code": "glare",
                "label": "Uneven Lighting / Glare Risk",
                "detail": f"{glare_ratio * 100:.0f}% near-clipped highlights alongside shaded regions (paper spread {paper_spread:.0f}).",
            }
        )
    if border_ink_ratio > 0.08 or ink_coverage < 0.005 or ink_coverage > 0.45:
        warnings.append(
            {
                "code": "poor_crop",
                "label": "Poor Crop / Framing",
                "detail": (
                    "Signature ink covers <0.5% or >45% of frame, or heavy ink touches borders."
                ),
            }
        )
    return warnings


def dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
