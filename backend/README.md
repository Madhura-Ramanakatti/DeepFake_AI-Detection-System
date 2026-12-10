# Backend Service (FastAPI + PyTorch)

FastAPI inference service for **DeepFake AI Detection System: Handwriting Analysis and Signature Comparison**.

## Modules
- **`app/preprocessing.py`**: Canonical image validation (magic bytes, size ≤ 10 MB, min/max dimensions, EXIF stripping), handwriting normalization (`128×384` grayscale + ImageNet normalization), and signature normalization (`224×224` Otsu-binarized clean canvas → `128×128` ink-intensity tensor). Imported directly by both training scripts and API endpoints to ensure training–inference parity.
- **`app/architectures.py`**: Shared `build_convnext_handwriting` (`ConvNeXt-Tiny`) and `SiameseSignatureCNN` definitions.
- **`app/inference.py`**: Checkpoint loading, temperature-calibrated handwriting predictions, calibrated tri-state signature verification (`likely_genuine`, `possible_forgery`, `inconclusive`), and explicit error raising (`ModelNotReadyError`) with zero silent mock fallback.
- **`app/schemas.py`**: Pydantic response schemas with `is_mock: false`, `model_name`, `model_version`, `uncertainty`, and `limitations`.
- **`app/main.py`**: Endpoints:
  - `GET /api/v1/health`
  - `POST /api/v1/analyze-handwriting`
  - `POST /api/v1/compare-signatures`
- **`tests/test_api.py`**: API validation, missing-checkpoint `503` error verification, and live inference tests.

## Run Locally
```powershell
.\.venv\Scripts\uvicorn.exe backend.app.main:app --host 127.0.0.1 --port 8000
```

## Run Tests
```powershell
.\.venv\Scripts\pytest.exe backend/tests/test_api.py -v
```
