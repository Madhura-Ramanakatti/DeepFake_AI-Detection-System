# Architecture & User Flow

> **Status (Phase 8):** Implemented in `frontend/` and `backend/app/`; evaluated in [phase7-evaluation-report.md](phase7-evaluation-report.md) as a non-production research prototype.

---

## 1. High-Level System Architecture

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ Frontend (Next.js / React + TypeScript + Tailwind CSS + Framer Motion)  │
│  ├─ Mode A: Handwriting Analysis (1 handwriting image upload)           │
│  └─ Mode B: Signature Analysis (1 signature image upload)                │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    │ HTTPS / REST (Multipart Upload)
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ Backend API (Python + FastAPI)                                          │
│  ├─ Input validation (file format, dimensions, max payload/count)       │
│  ├─ EXIF/metadata stripping & ephemeral memory/temp handling            │
│  ├─ Preprocessing Pipeline (Pillow + OpenCV)                            │
│  │    ├─ Track A: line-crop/aspect normalization, artifact-safe scaling │
│  │    └─ Track B: palette-safe decode, flattening, Otsu, bbox alignment │
│  ├─ POST /api/v1/analyze-handwriting ──► ConvNeXt-Tiny Classifier       │
│  ├─ POST /api/v1/analyze-signature   ──► ConvNeXt-Tiny-V2 Screener    │
│  └─ POST /api/v1/compare-signatures  ──► Legacy Siamese Metric Verifier │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 2. User Flows

### Track A — Handwriting Analysis
1. User selects **Handwriting Analysis** and uploads one handwriting image.
2. Backend validates file format/size, strips EXIF metadata, and applies Track A normalization (preserving fine stroke/texture signals while avoiding layout or color shortcuts).
3. Fine-tuned ConvNeXt-Tiny outputs a probability estimate (`Human-written` vs. `Synthetic / AI-generated`), confidence score, and model-scope limitations.

### Track B — Single-Image Signature Analysis (Active UI)
1. User selects **Signature** and uploads **one signature image** (`PNG`, `JPG/JPEG`, or `WebP`, up to `10 MB`), then clicks **Analyze Signature**.
2. Backend (`POST /api/v1/analyze-signature`) validates and decodes the image via `backend/app/signature_v2_runtime.py` (preserving indexed `"P"` palettes while stripping EXIF metadata), applies local illumination flattening + Otsu normalization (`224×224` white canvas), and runs `convnext_tiny-SingleSignature-V2` (`best_signature_v2.pt`) with held-out temperature calibration (`T = 1.8712`).
3. Outputs CEDAR-calibrated **Estimated Genuine** and **Estimated Forged (Human Forgery)** percentages, verdict (**Genuine-like**, **Forgery-like**, or **Inconclusive**), uncertainty margin, client/server image-quality warnings, and explicit CEDAR-scope and non-legal disclaimers. *(Legacy `POST /api/v1/compare-signatures` remains available on disk/API for backward compatibility.)*

---

## 3. Why Two Separate Models Are Required

| Dimension | Handwriting Analysis (Track A) | Signature Comparison (Track B) |
| :--- | :--- | :--- |
| **Question** | *Was this handwriting written by a human or generated synthetically?* | *Do the query and reference signatures belong to the same signer?* |
| **Formulation** | Single-image binary classification | Pairwise/set metric learning (contrastive distance) |
| **Required Invariances** | Must generalize across arbitrary writers and text content while remaining sensitive to subtle synthetic rendering/stroke textures. | Must be invariant to minor scan noise, binarization, and natural intra-signer variation while capturing signer-specific shape and stroke habits. |

Combining both tasks into a single network creates conflicting invariance objectives and blurs two distinct outputs (generative origin vs. writer identity similarity).
