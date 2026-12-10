"""FastAPI application for DeepFake AI Detection System."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from .inference import ModelNotReadyError, ModelRegistry
from .preprocessing import ImageValidationError, validate_and_decode_image
from .signature_v2_runtime import validate_and_decode_signature_image
from .schemas import (
    HandwritingAnalysisResponse,
    HealthResponse,
    SignatureComparisonResponse,
    SingleSignatureAnalysisResponse,
)

MAX_REFERENCES = 5

registry = ModelRegistry()


@asynccontextmanager
async def lifespan(_: FastAPI):
    registry.load_models()
    yield


app = FastAPI(
    title="DeepFake AI Detection System API",
    description="Handwriting Analysis and Signature Comparison research prototype API.",
    version="0.1.0-phase6",
    lifespan=lifespan,
)

_default_origins = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "https://madhura-ramanakatti.github.io",
]
_extra_origins = [
    o.strip() for o in os.getenv("CORS_ORIGINS", "").split(",") if o.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_default_origins + _extra_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/api/v1/health", response_model=HealthResponse)
def health() -> HealthResponse:
    hw_ready = registry.hw_model is not None
    sig_ready = registry.single_sig_model is not None
    return HealthResponse(
        status="ok" if (hw_ready and sig_ready) else "degraded",
        device=str(registry.device),
        handwriting_model_ready=hw_ready,
        handwriting_model_version=registry.hw_meta.get("model_version") if hw_ready else None,
        signature_model_ready=sig_ready,
        signature_model_version=registry.single_sig_meta.get("model_version") if sig_ready else None,
    )


@app.post("/api/v1/analyze-handwriting", response_model=HandwritingAnalysisResponse)
async def analyze_handwriting(
    image: Annotated[UploadFile, File(description="Single handwriting image (PNG, JPEG, or WebP)")],
) -> HandwritingAnalysisResponse:
    raw_bytes = await image.read()
    try:
        clean_img, _ = validate_and_decode_image(raw_bytes, declared_content_type=image.content_type)
    except ImageValidationError as exc:
        raise HTTPException(
            status_code=400,
            detail={"message": str(exc), "error_code": "INVALID_IMAGE", "is_mock": False},
        ) from exc

    try:
        result = registry.predict_handwriting(clean_img)
        return HandwritingAnalysisResponse(**result)
    except ModelNotReadyError as exc:
        raise HTTPException(
            status_code=503,
            detail={"message": str(exc), "error_code": "MODEL_NOT_READY", "is_mock": False},
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail={
                "message": f"Handwriting inference failed: {exc}",
                "error_code": "INFERENCE_FAILED",
                "is_mock": False,
            },
        ) from exc


@app.post("/api/v1/compare-signatures", response_model=SignatureComparisonResponse)
async def compare_signatures(
    query: Annotated[UploadFile, File(description="Query signature image to evaluate")],
    references: Annotated[
        list[UploadFile],
        File(description="One or more genuine reference signatures from the same signer (1-5)"),
    ],
) -> SignatureComparisonResponse:
    if not references:
        raise HTTPException(
            status_code=400,
            detail={
                "message": "At least 1 genuine reference signature from the same signer is required.",
                "error_code": "MISSING_REFERENCES",
                "is_mock": False,
            },
        )
    if len(references) > MAX_REFERENCES:
        raise HTTPException(
            status_code=400,
            detail={
                "message": f"At most {MAX_REFERENCES} reference signatures may be submitted per comparison.",
                "error_code": "TOO_MANY_REFERENCES",
                "is_mock": False,
            },
        )

    try:
        q_bytes = await query.read()
        clean_query, _ = validate_and_decode_image(
            q_bytes, declared_content_type=query.content_type
        )
        clean_refs = []
        for idx, ref_file in enumerate(references, start=1):
            r_bytes = await ref_file.read()
            clean_ref, _ = validate_and_decode_image(
                r_bytes, declared_content_type=ref_file.content_type
            )
            clean_refs.append((ref_file.filename or f"reference_{idx}", clean_ref))
    except ImageValidationError as exc:
        raise HTTPException(
            status_code=400,
            detail={"message": str(exc), "error_code": "INVALID_IMAGE", "is_mock": False},
        ) from exc

    try:
        result = registry.compare_signatures(clean_refs, clean_query)
        return SignatureComparisonResponse(**result)
    except ModelNotReadyError as exc:
        raise HTTPException(
            status_code=503,
            detail={"message": str(exc), "error_code": "MODEL_NOT_READY", "is_mock": False},
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail={
                "message": f"Signature comparison failed: {exc}",
                "error_code": "INFERENCE_FAILED",
                "is_mock": False,
            },
        ) from exc


@app.post("/api/v1/analyze-signature", response_model=SingleSignatureAnalysisResponse)
async def analyze_signature(
    image: Annotated[UploadFile, File(description="Single signature image (PNG, JPEG, or WebP)")],
) -> SingleSignatureAnalysisResponse:
    raw_bytes = await image.read()
    try:
        clean_img, _ = validate_and_decode_signature_image(
            raw_bytes, declared_content_type=image.content_type
        )
    except ImageValidationError as exc:
        raise HTTPException(
            status_code=400,
            detail={"message": str(exc), "error_code": "INVALID_IMAGE", "is_mock": False},
        ) from exc

    try:
        result = registry.predict_single_signature(clean_img)
        return SingleSignatureAnalysisResponse(**result)
    except ModelNotReadyError as exc:
        raise HTTPException(
            status_code=503,
            detail={"message": str(exc), "error_code": "MODEL_NOT_READY", "is_mock": False},
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail={
                "message": f"Single-signature analysis failed: {exc}",
                "error_code": "INFERENCE_FAILED",
                "is_mock": False,
            },
        ) from exc
