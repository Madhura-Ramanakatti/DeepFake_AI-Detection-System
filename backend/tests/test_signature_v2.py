"""Signature-only regression tests for v2 decoding, normalization, calibration metadata, and API parity."""

from __future__ import annotations

import asyncio
import csv
import io
import sys
from pathlib import Path

import httpx
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.inference import DEFAULT_CKPT_DIR, DEFAULT_SIG_V2_CKPT  # noqa: E402
from backend.app.main import app, registry  # noqa: E402
from backend.app.signature_v2_runtime import (  # noqa: E402
    normalize_signature_otsu_v2,
    signature_v2_canvas_to_tensor,
    validate_and_decode_signature_image,
)

RAW_TOKII_DIR = ROOT / "datasets" / "raw" / "t0kii_signatures"
EVAL_CSV = ROOT / "models" / "experiments" / "signature_v2" / "test_per_image_eval.csv"


def _make_indexed_p_signature_bytes() -> tuple[bytes, Image.Image]:
    """Create a synthetic indexed 'P' PNG without transparency where index 0 is white and 1 is dark ink."""
    img_l = Image.new("L", (240, 120), 255)
    draw = ImageDraw.Draw(img_l)
    draw.line([(24, 70), (210, 50)], fill=15, width=4)
    draw.arc([(60, 30), (160, 90)], start=0, end=270, fill=15, width=3)

    # Custom palette where index 1 = pure white (255) and index 2 = near black (15)
    # (Exposes any bug that drops the palette and interprets raw index 1 as near-black!)
    arr = np.asarray(img_l, dtype=np.uint8)
    idx_arr = np.where(arr < 128, 2, 1).astype(np.uint8)
    p_img = Image.fromarray(idx_arr, mode="P")
    palette = [0, 0, 0] + [255, 255, 255] + [15, 15, 15] + [0, 0, 0] * 253
    p_img.putpalette(palette)

    buf = io.BytesIO()
    p_img.save(buf, format="PNG")
    return buf.getvalue(), p_img


def test_p_palette_decode_preserves_palette_and_strips_exif() -> None:
    raw_bytes, direct_p = _make_indexed_p_signature_bytes()
    decoded, mime = validate_and_decode_signature_image(raw_bytes, declared_content_type="image/png")
    assert mime == "image/png"

    arr_direct = signature_v2_canvas_to_tensor(normalize_signature_otsu_v2(direct_p))
    arr_decoded = signature_v2_canvas_to_tensor(normalize_signature_otsu_v2(decoded))
    assert float(np.max(np.abs(arr_direct - arr_decoded))) == 0.0
    assert len(decoded.info) == 0


def test_rollback_checkpoints_and_handwriting_preserved() -> None:
    assert (DEFAULT_CKPT_DIR / "convnext_handwriting.pt").exists()
    assert (DEFAULT_CKPT_DIR / "siamese_signature.pt").exists()
    assert (DEFAULT_CKPT_DIR / "single_signature_clf.pt").exists()
    assert DEFAULT_SIG_V2_CKPT.exists()


@pytest.mark.skipif(
    not DEFAULT_SIG_V2_CKPT.exists()
    or not (RAW_TOKII_DIR / "forgeries_2_1.png").exists()
    or not EVAL_CSV.exists(),
    reason="Signature v2 checkpoint or CEDAR test samples not present.",
)
def test_signature_v2_cedar_l_and_p_parity_and_reproducibility() -> None:
    registry.load_models()
    with EVAL_CSV.open("r", encoding="utf-8") as f:
        csv_map = {r["raw_file"]: r for r in csv.DictReader(f)}

    async def _post(fn: str) -> dict:
        b = (RAW_TOKII_DIR / fn).read_bytes()
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            res = await client.post(
                "/api/v1/analyze-signature",
                files={"image": (fn, b, "image/png")},
            )
            assert res.status_code == 200
            return res.json()

    for fn in ("original_16_1.png", "forgeries_16_1.png", "forgeries_2_1.png"):
        r1 = asyncio.run(_post(fn))
        r2 = asyncio.run(_post(fn))
        assert r1 == r2, f"Non-deterministic response for {fn}"
        ref = csv_map[fn]
        assert abs(r1["forged_score"] - float(ref["prob_forged_temp"])) < 1e-3
        assert r1["outcome"] == ref["tri_state_decision"]
        assert r1["scores_are_calibrated"] is True
        assert "AI-generated" not in r1["headline"]


@pytest.mark.skipif(
    not DEFAULT_SIG_V2_CKPT.exists(),
    reason="Signature v2 checkpoint not present.",
)
def test_low_resolution_blurry_signature_triggers_quality_warnings() -> None:
    registry.load_models()
    im = Image.new("RGB", (90, 48), (245, 245, 245))
    draw = ImageDraw.Draw(im)
    draw.line([(10, 24), (80, 24)], fill=(120, 120, 120), width=2)
    im = im.filter(ImageFilter.GaussianBlur(radius=2.5))
    buf = io.BytesIO()
    im.save(buf, format="PNG")

    async def _post_lowres() -> dict:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            res = await client.post(
                "/api/v1/analyze-signature",
                files={"image": ("tiny_sig.png", buf.getvalue(), "image/png")},
            )
            assert res.status_code == 200
            return res.json()

    body = asyncio.run(_post_lowres())
    codes = {w["code"] for w in body["quality_warnings"]}
    assert "low_resolution" in codes
    assert "blur" in codes
