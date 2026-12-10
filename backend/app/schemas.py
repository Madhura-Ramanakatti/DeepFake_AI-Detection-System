"""Pydantic response schemas for DeepFake AI Detection System FastAPI endpoints."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class QualityWarningSchema(BaseModel):
    code: str
    label: str
    detail: str


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    device: str
    handwriting_model_ready: bool
    handwriting_model_version: str | None = None
    signature_model_ready: bool
    signature_model_version: str | None = None
    storage_policy: str = "ephemeral_in_memory_no_save"


class HandwritingAnalysisResponse(BaseModel):
    is_mock: Literal[False] = False
    model_name: str
    model_version: str
    classification: Literal["human_written", "synthetic_ai", "uncertain"]
    headline: str
    human_probability: float = Field(ge=0.0, le=1.0)
    synthetic_probability: float = Field(ge=0.0, le=1.0)
    uncertainty_margin: float = Field(ge=0.0, le=1.0)
    confidence_label: Literal["Low", "Moderate", "Elevated"]
    quality_warnings: list[QualityWarningSchema]
    notes: list[str]
    limitations: list[str]
    disclaimer: str


class ReferenceComparisonScoreSchema(BaseModel):
    reference_index: int
    reference_name: str
    similarity_score: float = Field(ge=0.0, le=1.0)
    distance_score: float = Field(ge=0.0)


class SignatureComparisonResponse(BaseModel):
    is_mock: Literal[False] = False
    model_name: str
    model_version: str
    outcome: Literal["likely_genuine", "possible_forgery", "inconclusive"]
    headline: str
    reference_count: int = Field(ge=1)
    mean_similarity: float = Field(ge=0.0, le=1.0)
    mean_distance: float = Field(ge=0.0)
    uncertainty_band: str
    reference_scores: list[ReferenceComparisonScoreSchema]
    explanation: str
    limitations: list[str]
    legal_disclaimer: str


class SingleSignatureAnalysisResponse(BaseModel):
    is_mock: Literal[False] = False
    model_name: str
    model_version: str
    outcome: Literal["genuine_like", "forgery_like", "inconclusive"]
    headline: str
    genuine_score: float = Field(ge=0.0, le=1.0)
    forged_score: float = Field(ge=0.0, le=1.0)
    scores_are_calibrated: bool = False
    score_type: Literal["model_scores", "calibrated_probabilities"] = "model_scores"
    calibration_ece_test: float | None = None
    calibration_brier_test: float | None = None
    operating_threshold: float = Field(ge=0.0, le=1.0)
    uncertainty_margin: float = Field(ge=0.0, le=1.0)
    confidence_label: Literal["Low", "Moderate", "Elevated"]
    quality_warnings: list[QualityWarningSchema]
    notes: list[str]
    limitations: list[str]
    legal_disclaimer: str
