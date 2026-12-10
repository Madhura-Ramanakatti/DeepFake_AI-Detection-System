"""Signature-only v2 validation, palette-safe decoding, and normalization runtime.

Kept strictly separate from backend.app.preprocessing.validate_and_decode_image
and handwriting preprocessing so handwriting behavior cannot be affected.
"""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

from .architectures import build_convnext_single_signature
from .preprocessing import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    MAX_IMAGE_BYTES,
    MAX_IMAGE_DIM,
    MIN_IMAGE_DIM,
    SIGNATURE_CANVAS_SIZE,
    ImageValidationError,
    detect_image_magic,
)


def validate_and_decode_signature_image(
    raw_bytes: bytes,
    declared_content_type: str | None = None,
    max_bytes: int = MAX_IMAGE_BYTES,
) -> tuple[Image.Image, str]:
    """Validate signature image bytes, strip EXIF, and preserve indexed 'P' palettes cleanly."""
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
        if (
            norm_decl in ("image/png", "image/jpeg", "image/webp")
            and norm_decl != detected_mime
        ):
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

            # Resolve palette ('P') BEFORE stripping EXIF/metadata so palette lookup is preserved
            if transposed.mode == "P":
                resolved = transposed.convert(
                    "RGBA" if "transparency" in transposed.info else "RGB"
                )
            else:
                resolved = transposed

            # Reconstruct from pixel array to strip all EXIF/metadata cleanly
            arr = np.asarray(resolved)
            clean = Image.fromarray(arr.copy(), mode=resolved.mode)
            return clean, detected_mime
    except ImageValidationError:
        raise
    except Exception as exc:
        raise ImageValidationError(f"Could not decode signature image: {exc}") from exc


def safe_resolve_signature_to_l(img: Image.Image) -> Image.Image:
    """Resolve alpha or palette images cleanly onto a white grayscale ('L') canvas."""
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(bg, rgba).convert("L")
    return img.convert("L")


def normalize_signature_otsu_v2(
    img: Image.Image,
    target_size: tuple[int, int] = SIGNATURE_CANVAS_SIZE,
    pad_px: int = 12,
) -> Image.Image:
    """Palette-safe local background flattening + Otsu binarization + 224x224 white canvas."""
    gray = safe_resolve_signature_to_l(img)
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

    fg_bool = fg == 1
    clean_bin = np.where(fg_bool, 0, 255).astype(np.uint8)
    if np.any(fg_bool):
        ys, xs = np.where(fg_bool)
        y0 = max(0, int(ys.min()) - pad_px)
        y1 = min(clean_bin.shape[0], int(ys.max()) + pad_px + 1)
        x0 = max(0, int(xs.min()) - pad_px)
        x1 = min(clean_bin.shape[1], int(xs.max()) + pad_px + 1)
        cropped = Image.fromarray(clean_bin[y0:y1, x0:x1], mode="L")
    else:
        cropped = Image.fromarray(clean_bin, mode="L")

    tw, th = target_size
    cw, ch = cropped.size
    scale = min((tw - 16) / max(1, cw), (th - 16) / max(1, ch))
    nw = max(1, int(round(cw * scale)))
    nh = max(1, int(round(ch * scale)))
    resized = cropped.resize((nw, nh), Image.Resampling.BICUBIC)

    canvas = Image.new("L", target_size, 255)
    canvas.paste(resized, ((tw - nw) // 2, (th - nh) // 2))
    return canvas


def signature_v2_canvas_to_tensor(
    norm_img: Image.Image, target_size: tuple[int, int] = SIGNATURE_CANVAS_SIZE
) -> np.ndarray:
    """Convert normalized 224x224 L canvas to (3, H, W) ImageNet-normalized float32."""
    gray = norm_img.convert("L")
    if gray.size != target_size:
        gray = gray.resize(target_size, Image.Resampling.BICUBIC)
    arr = np.asarray(gray, dtype=np.float32) / 255.0
    rgb = np.stack([arr, arr, arr], axis=-1)
    norm = (rgb - IMAGENET_MEAN) / IMAGENET_STD
    return np.transpose(norm, (2, 0, 1)).astype(np.float32)


def load_signature_v2_model(
    ckpt_path: Path, device: torch.device
) -> tuple[torch.nn.Module, dict]:
    """Load the verified Phase 3/4 single-image signature v2 checkpoint."""
    saved = torch.load(ckpt_path, map_location=device, weights_only=False)
    arch = str(saved.get("arch", "convnext_tiny"))
    if arch != "convnext_tiny":
        raise RuntimeError(f"Unexpected signature v2 architecture: {arch}")

    model = build_convnext_single_signature(
        num_classes=2,
        use_imagenet_init=False,
        dropout=float(saved.get("dropout", 0.45)),
    )
    model.load_state_dict(saved["model_state_dict"])
    model.to(device).eval()
    canvas = saved.get("canvas_size", list(SIGNATURE_CANVAS_SIZE))
    meta = {
        "model_name": str(saved.get("model_name", "ConvNeXt-Tiny-SingleSignature-V2")),
        "model_version": str(saved.get("model_version", "0.2.0-sig-v2")),
        "temperature": float(saved.get("temperature", 1.8712)),
        "cal_tau_eer": float(saved.get("cal_tau_eer", 0.6465)),
        "inconclusive_band": float(saved.get("inconclusive_band", 0.12)),
        "canvas_size": (int(canvas[0]), int(canvas[1])),
        "calibration_loocv_ece": float(saved.get("calibration_loocv_ece", 0.1096)),
    }
    return model, meta
