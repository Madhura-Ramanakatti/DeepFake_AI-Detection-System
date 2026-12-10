"""Signature-only v2 preprocessing (isolated from handwriting and shared backend).

Fixes the indexed PIL 'P'-mode palette drop bug via palette/alpha-safe grayscale
decoding, neutralizes scanner paper-brightness bias via local morphological
background flattening + pure-white background masking, and standardizes ink
dynamic range so continuous pen-pressure shading is preserved without L-vs-P
exposure shortcuts.
"""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

SIGNATURE_V2_CANVAS_SIZE = (224, 224)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def safe_decode_signature_to_l(img: Image.Image) -> Image.Image:
    """Safely resolve 'RGBA', 'LA', and indexed 'P' (with/without transparency) to L."""
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(bg, rgba).convert("L")
    return img.convert("L")


def _flatten_and_mask_signature(
    img: Image.Image,
) -> tuple[np.ndarray, np.ndarray]:
    """Return illumination-flattened uint8 image and clean binary foreground mask."""
    gray = safe_decode_signature_to_l(img)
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
            fg = keep

    return flat, fg


def _crop_and_place_on_white(
    arr_u8: np.ndarray,
    fg_mask_bool: np.ndarray,
    target_size: tuple[int, int] = SIGNATURE_V2_CANVAS_SIZE,
    pad_px: int = 12,
) -> Image.Image:
    if np.any(fg_mask_bool):
        ys, xs = np.where(fg_mask_bool)
        y0 = max(0, int(ys.min()) - pad_px)
        y1 = min(arr_u8.shape[0], int(ys.max()) + pad_px + 1)
        x0 = max(0, int(xs.min()) - pad_px)
        x1 = min(arr_u8.shape[1], int(xs.max()) + pad_px + 1)
        cropped = Image.fromarray(arr_u8[y0:y1, x0:x1], mode="L")
    else:
        cropped = Image.fromarray(arr_u8, mode="L")

    tw, th = target_size
    cw, ch = cropped.size
    scale = min((tw - 16) / max(1, cw), (th - 16) / max(1, ch))
    nw = max(1, int(round(cw * scale)))
    nh = max(1, int(round(ch * scale)))
    resized = cropped.resize((nw, nh), Image.Resampling.BICUBIC)

    canvas = Image.new("L", target_size, 255)
    canvas.paste(resized, ((tw - nw) // 2, (th - nh) // 2))
    return canvas


def normalize_signature_soft_gray(
    img: Image.Image,
    target_size: tuple[int, int] = SIGNATURE_V2_CANVAS_SIZE,
    pad_px: int = 12,
) -> Image.Image:
    """Normalize signature to white 224x224 canvas preserving standardized grayscale stroke tones."""
    soft_img, _ = normalize_signature_both_224(img, target_size=target_size, pad_px=pad_px)
    return soft_img


def normalize_signature_otsu_safe(
    img: Image.Image,
    target_size: tuple[int, int] = SIGNATURE_V2_CANVAS_SIZE,
    pad_px: int = 12,
) -> Image.Image:
    """Palette-safe Otsu binary normalization onto a white 224x224 canvas."""
    _, otsu_img = normalize_signature_both_224(img, target_size=target_size, pad_px=pad_px)
    return otsu_img


def normalize_signature_both_224(
    img: Image.Image,
    target_size: tuple[int, int] = SIGNATURE_V2_CANVAS_SIZE,
    pad_px: int = 12,
) -> tuple[Image.Image, Image.Image]:
    """Compute both soft-gray and Otsu-binary 224x224 canvases from a single morphological pass."""
    flat, fg = _flatten_and_mask_signature(img)
    fg_bool = fg == 1

    dilated = cv2.dilate(fg, np.ones((3, 3), dtype=np.uint8), iterations=1) == 1
    out = np.full_like(flat, 255, dtype=np.uint8)

    if np.any(fg_bool):
        ink_vals = flat[fg_bool].astype(np.float32)
        mu = float(np.mean(ink_vals))
        sd = float(np.std(ink_vals))
        # Per-signature ink moment standardization (target mean=115, std=38 on core strokes):
        # preserves relative spatial pen-pressure modulation while forcing global ink mean/std
        # to be invariant across CEDAR L vs P scanner batches.
        if sd >= 4.0:
            normed = 115.0 + ((flat[dilated].astype(np.float32) - mu) / sd) * 38.0
            out[dilated] = np.clip(normed, 20, 238).astype(np.uint8)
        else:
            out[dilated] = 115

    soft_img = _crop_and_place_on_white(out, fg_bool, target_size=target_size, pad_px=pad_px)
    binary = np.where(fg_bool, 0, 255).astype(np.uint8)
    otsu_img = _crop_and_place_on_white(binary, fg_bool, target_size=target_size, pad_px=pad_px)
    return soft_img, otsu_img


def signature_canvas_to_tensor_array(
    norm_img: Image.Image,
    target_size: tuple[int, int] = SIGNATURE_V2_CANVAS_SIZE,
) -> np.ndarray:
    """Convert normalized 224x224 L canvas to (3, H, W) ImageNet-normalized float32."""
    gray = norm_img.convert("L")
    if gray.size != target_size:
        gray = gray.resize(target_size, Image.Resampling.BICUBIC)
    arr = np.asarray(gray, dtype=np.float32) / 255.0
    rgb = np.stack([arr, arr, arr], axis=-1)
    norm = (rgb - IMAGENET_MEAN) / IMAGENET_STD
    return np.transpose(norm, (2, 0, 1)).astype(np.float32)
