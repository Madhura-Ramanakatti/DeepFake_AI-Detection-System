"""Pytest suite for FastAPI validation, no-silent-mock error handling, and live inference."""

from __future__ import annotations

import asyncio
import io
import sys
from pathlib import Path

import httpx
import pytest
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.inference import DEFAULT_CKPT_DIR, DEFAULT_SIG_V2_CKPT, ModelRegistry  # noqa: E402
from backend.app.main import app, registry  # noqa: E402
from backend.app.preprocessing import compute_handwriting_quality_warnings  # noqa: E402


def _make_png_bytes(width: int = 320, height: int = 128, text: str = "Sample") -> bytes:
    im = Image.new("RGB", (width, height), (248, 248, 246))
    draw = ImageDraw.Draw(im)
    draw.line([(20, height // 2), (width - 20, height // 2 - 12)], fill=(20, 20, 20), width=4)
    draw.text((24, 24), text, fill=(15, 15, 15))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


async def _request(method: str, path: str, **kwargs) -> httpx.Response:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        return await client.request(method, path, **kwargs)


def test_health_endpoint() -> None:
    registry.load_models()
    res = asyncio.run(_request("GET", "/api/v1/health"))
    assert res.status_code == 200
    body = res.json()
    assert body["storage_policy"] == "ephemeral_in_memory_no_save"
    assert body["status"] in ("ok", "degraded")


def test_missing_models_never_substitute_mock(tmp_path: Path) -> None:
    empty_registry = ModelRegistry(ckpt_dir=tmp_path)
    empty_registry.load_models()
    orig_hw, orig_sig = registry.hw_model, registry.sig_model
    orig_hw_err, orig_sig_err = registry.hw_error, registry.sig_error
    orig_ssig, orig_ssig_err = registry.single_sig_model, registry.single_sig_error
    try:
        registry.hw_model = empty_registry.hw_model
        registry.hw_error = empty_registry.hw_error
        registry.sig_model = empty_registry.sig_model
        registry.sig_error = empty_registry.sig_error
        registry.single_sig_model = empty_registry.single_sig_model
        registry.single_sig_error = empty_registry.single_sig_error

        png = _make_png_bytes()

        res_hw = asyncio.run(
            _request(
                "POST",
                "/api/v1/analyze-handwriting",
                files={"image": ("sample.png", png, "image/png")},
            )
        )
        assert res_hw.status_code == 503
        assert res_hw.json()["detail"]["error_code"] == "MODEL_NOT_READY"
        assert res_hw.json()["detail"]["is_mock"] is False

        res_sig = asyncio.run(
            _request(
                "POST",
                "/api/v1/compare-signatures",
                files=[
                    ("query", ("q.png", png, "image/png")),
                    ("references", ("r1.png", png, "image/png")),
                ],
            )
        )
        assert res_sig.status_code == 503
        assert res_sig.json()["detail"]["error_code"] == "MODEL_NOT_READY"
        assert res_sig.json()["detail"]["is_mock"] is False

        res_ssig = asyncio.run(
            _request(
                "POST",
                "/api/v1/analyze-signature",
                files={"image": ("sig.png", png, "image/png")},
            )
        )
        assert res_ssig.status_code == 503
        assert res_ssig.json()["detail"]["error_code"] == "MODEL_NOT_READY"
        assert res_ssig.json()["detail"]["is_mock"] is False
    finally:
        registry.hw_model, registry.sig_model = orig_hw, orig_sig
        registry.hw_error, registry.sig_error = orig_hw_err, orig_sig_err
        registry.single_sig_model, registry.single_sig_error = orig_ssig, orig_ssig_err


def test_image_validation_rejects_bad_inputs() -> None:
    res_bad = asyncio.run(
        _request(
            "POST",
            "/api/v1/analyze-handwriting",
            files={"image": ("fake.png", b"not-an-image", "image/png")},
        )
    )
    assert res_bad.status_code == 400
    assert res_bad.json()["detail"]["error_code"] == "INVALID_IMAGE"

    tiny = _make_png_bytes(width=8, height=8)
    res_tiny = asyncio.run(
        _request(
            "POST",
            "/api/v1/analyze-handwriting",
            files={"image": ("tiny.png", tiny, "image/png")},
        )
    )
    assert res_tiny.status_code == 400

    png = _make_png_bytes(width=240, height=160)
    too_many = [("query", ("q.png", png, "image/png"))] + [
        ("references", (f"r{i}.png", png, "image/png")) for i in range(6)
    ]
    res_many = asyncio.run(
        _request("POST", "/api/v1/compare-signatures", files=too_many)
    )
    assert res_many.status_code == 400
    assert res_many.json()["detail"]["error_code"] == "TOO_MANY_REFERENCES"

    res_bad_ssig = asyncio.run(
        _request(
            "POST",
            "/api/v1/analyze-signature",
            files={"image": ("bad.png", b"not-a-signature", "image/png")},
        )
    )
    assert res_bad_ssig.status_code == 400
    assert res_bad_ssig.json()["detail"]["error_code"] == "INVALID_IMAGE"


@pytest.mark.skipif(
    not (DEFAULT_CKPT_DIR / "convnext_handwriting.pt").exists()
    or not (DEFAULT_CKPT_DIR / "siamese_signature.pt").exists()
    or not DEFAULT_SIG_V2_CKPT.exists(),
    reason="Trained model checkpoints not present yet.",
)
def test_live_inference_endpoints() -> None:
    registry.load_models()
    hw_png = _make_png_bytes(width=360, height=128)
    res_hw = asyncio.run(
        _request(
            "POST",
            "/api/v1/analyze-handwriting",
            files={"image": ("hw.png", hw_png, "image/png")},
        )
    )
    assert res_hw.status_code == 200
    hw_body = res_hw.json()
    assert hw_body["is_mock"] is False
    assert hw_body["model_name"] == "ConvNeXt-Tiny-Handwriting"
    assert hw_body["model_version"]
    assert abs(hw_body["human_probability"] + hw_body["synthetic_probability"] - 1.0) < 1e-2
    assert hw_body["uncertainty_margin"] > 0
    assert len(hw_body["limitations"]) >= 1

    sig_png = _make_png_bytes(width=260, height=140)
    res_sig = asyncio.run(
        _request(
            "POST",
            "/api/v1/compare-signatures",
            files=[
                ("query", ("q.png", sig_png, "image/png")),
                ("references", ("r1.png", sig_png, "image/png")),
                ("references", ("r2.png", sig_png, "image/png")),
            ],
        )
    )
    assert res_sig.status_code == 200
    sig_body = res_sig.json()
    assert sig_body["is_mock"] is False
    assert sig_body["model_name"] == "SiameseCNN-Contrastive"
    assert sig_body["outcome"] in ("likely_genuine", "possible_forgery", "inconclusive")
    assert sig_body["reference_count"] == 2
    assert "NOT LEGAL AUTHENTICATION" in sig_body["legal_disclaimer"]

    res_ssig = asyncio.run(
        _request(
            "POST",
            "/api/v1/analyze-signature",
            files={"image": ("q.png", sig_png, "image/png")},
        )
    )
    assert res_ssig.status_code == 200
    ssig_body = res_ssig.json()
    assert ssig_body["is_mock"] is False
    assert ssig_body["model_name"] == "convnext_tiny-SingleSignature-V2"
    assert ssig_body["outcome"] in ("genuine_like", "forgery_like", "inconclusive")
    assert abs(ssig_body["genuine_score"] + ssig_body["forged_score"] - 1.0) < 1e-2
    assert ssig_body["scores_are_calibrated"] is True
    assert ssig_body["score_type"] == "calibrated_probabilities"
    assert ssig_body["calibration_ece_test"] == 0.0737
    assert "NOT LEGAL AUTHENTICATION" in ssig_body["legal_disclaimer"]


def test_handwriting_orientation_and_multiline_warnings() -> None:
    portrait = Image.new("RGB", (156, 1119), (245, 245, 245))
    portrait_codes = {w["code"] for w in compute_handwriting_quality_warnings(portrait)}
    assert "wrong_orientation" in portrait_codes
    assert "low_resolution" in portrait_codes

    multiline_block = Image.new("RGB", (360, 280), (245, 245, 245))
    block_codes = {
        w["code"] for w in compute_handwriting_quality_warnings(multiline_block)
    }
    assert "multi_line_crop" in block_codes
    assert "wrong_orientation" not in block_codes

    clean_line = Image.new("RGB", (360, 128), (245, 245, 245))
    clean_codes = {w["code"] for w in compute_handwriting_quality_warnings(clean_line)}
    assert "wrong_orientation" not in clean_codes
    assert "multi_line_crop" not in clean_codes
