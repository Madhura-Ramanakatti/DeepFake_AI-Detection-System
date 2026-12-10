# DeepFake AI Detection System

**Handwriting Analysis and Signature Comparison**

> **Project Status (Evaluated Research Prototype, Not Production-Ready):**
> All models remain educational research screening prototypes:
> - **Handwriting (`ConvNeXt-Tiny-Handwriting`, `v0.2.0-phase9`):** Evaluated on writer-disjoint `IAM-line` + `OpenHand-Synth` (`99.14%` test accuracy via native `128×384` tiling) and `breitburg/penpal` (`99.52%`, sharing `sjvasquez/handwriting-synthesis`), with unseen diffusion/GAN generators unmeasured.
> - **Single-Image Signature Screening (`convnext_tiny-SingleSignature-V2`, `0.2.0-sig-v2` — active Signature tab):** Trained and evaluated on strictly signer-disjoint 4-way CEDAR splits (`T0KII/signatures-dataset`: `31` train / `6` val / `6` calibration / `12` test writers), reaching **ROC-AUC `0.8226`**, EER **`24.65%`**, **`74.83%`** accuracy at `cal_tau_eer = 0.6465` (**`78.90%`** resolved accuracy across `78.99%` coverage with `Inconclusive` band), and sealed **`test ECE = 0.0737`**, `Brier = 0.1760` (`6`-signer calibration LOOCV `ECE = 0.1096`). Reported as CEDAR-calibrated research estimates—never legal proof or AI-signature detection.
> - Preserved rollback/legacy checkpoints: `single_signature_clf.pt` (`v0.1.0-single-sig`) and pairwise `SiameseCNN-Contrastive` (`siamese_signature.pt`, `v0.2.0-phase9` on `/api/v1/compare-signatures`) remain on disk.

---

## 1. Overview & Features

This research prototype provides two independent computer-vision workflows for document screening:

1. **Handwriting Analysis**: Estimates whether a submitted handwriting image looks **human-written** or **synthetic / AI-generated**.
2. **Single-Image Signature Screening**: Screens one uploaded signature image using offline stroke cues and outputs **Genuine-like**, **Forgery-like**, or **Inconclusive** alongside CEDAR-calibrated **probabilities** (human skilled forgery vs. genuine—**not** AI-generated detection and **not** identity matching against a reference).

### Why Two Separate Models?
Handwriting-origin detection and signature verification solve incompatible machine learning problems:
- **Handwriting Analysis** asks *how* strokes were produced (human motor variation vs. synthetic generation patterns) and must generalize across writers while preserving subtle rendering textures.
- **Signature Comparison** asks *whether two samples come from the same individual* via metric learning, requiring invariance to benign scan differences while remaining sensitive to signer-specific stroke geometry and proportions.

See [docs/architecture.md](docs/architecture.md) for full details.

---

## 2. User Inputs and Outputs

### Feature 1: Handwriting Analysis
- **Input**: A single handwriting image (`PNG`, `JPG/JPEG`, or `WebP`, up to `10 MB`).
- **Output**:
  - Predicted class estimate (`Human-written`, `Synthetic / AI-generated`, or `Uncertain`)
  - Calibrated probability score and uncertainty margin
  - Client-side and backend image quality warnings (`blur`, `glare`, `low_resolution`, `poor_crop`)
  - Explicit disclaimer that estimates are not proof of human authorship or AI generation

### Feature 2: Single-Image Signature Analysis (`Analyze Signature`)
- **Input**: One signature image (`PNG`, `JPG/JPEG`, or `WebP`, up to `10 MB`) via `POST /api/v1/analyze-signature`.
- **Output**:
  - Outcome (`Genuine-like`, `Forgery-like`, or `Inconclusive`)
  - CEDAR-calibrated probability estimates (Estimated Genuine `%` and Estimated Forged `%`, with sealed `test ECE = 0.0737`, `Brier = 0.1760`, and CEDAR-only scope notice)
  - Uncertainty margin, image-quality warnings (`low_resolution`, `blur`, `glare`, `poor_crop`), and explicit disclaimer that outputs are experimental screening scores—**not** signer-identity verification, **not** AI-generated signature detection, and **not** legal authentication.

### Live API vs. Opt-In Mock Mode
The frontend connects to the live FastAPI backend by default. If the backend is offline or a checkpoint is missing (`HTTP 503`), the interface displays an explicit error and **never silently substitutes mock predictions**. An explicit **Opt-In Demo (`MOCK / DEMO`)** toggle is available for UI previewing without the backend and labels all outputs prominently as `MOCK / DEMO`.

---

## 3. Languages and Technology Stack

- **Programming Languages**: TypeScript (Frontend), Python (Backend & ML)
- **Frontend**: Next.js 15, React 19, TypeScript, Tailwind CSS, Framer Motion (`package.json`)
- **Backend**: Python 3.13, FastAPI, Uvicorn, Pydantic (`requirements.txt`)
- **Machine Learning**: PyTorch, Torchvision, Hugging Face Datasets, Hugging Face Hub, scikit-learn, Keras 3 (for optional experimental baseline evaluation)
- **Image Processing**: Pillow, OpenCV, NumPy

---

## 4. Algorithms and Models

Trained checkpoints (`convnext_handwriting.pt`, `single_signature_clf.pt`, and preserved `siamese_signature.pt`) and evaluation reports live locally in git-ignored `models/checkpoints/`. See [models/README.md](models/README.md) for full model cards.

### Handwriting Analysis Model
- **Primary Model**: **ConvNeXt-Tiny** (`ConvNeXt-Tiny-Handwriting`, v`0.1.0-phase6`) fine-tuned for binary classification (`human` vs. `synthetic`), with temperature scaling (`T = 1.0992`) calibrated on validation data.
  - Reference: Zhuang Liu, Hanzi Mao, Chao-Yuan Wu, Christoph Feichtenhofer, Trevor Darrell, and Saining Xie, *"A ConvNet for the 2020s"* (CVPR 2022): https://openaccess.thecvf.com/content/CVPR2022/html/Liu_A_ConvNet_for_the_2020s_CVPR_2022_paper.html
  - **Important**: Pretrained ImageNet-1K weights are **only an initialization starting point**—they are *not* an AI-handwriting detector.
- **Optional Research Comparison (Excluded)**: **TSD + BAD-Net** (https://github.com/570Www/AI-Generated-Handwriting-Detection).
  - *Published vs. App Distinction*: Its paper reports **99.9% standard** and **99.8% hard-set** accuracy on its own benchmark, alongside weaker cross-dataset performance before specialized training. Those numbers apply strictly to that published paper setup and are **not** promised for this application. The GitHub repository and dataset could not be verified via public search indexing and remain excluded.

### Single-Image Signature Screening Model (Active UI Endpoint)
- **Active Model**: **ConvNeXt-Tiny** (`convnext_tiny-SingleSignature-V2`, `0.2.0-sig-v2` in `models/experiments/signature_v2/best_signature_v2.pt`) selected on `val` (`0.8460` AUC vs. `EfficientNet-B0`, `ResNet-34`, and frozen linear probes) using strictly signer-disjoint 4-way CEDAR splits (`T0KII/signatures-dataset`: `31` train / `6` val / `6` calibration / `12` test writers; palette-safe `224×224` background-flattened Otsu grayscale input, `calibration` temperature `T = 1.8712`, `cal_tau_eer = 0.6465`).
  - **Palette Fix & Shortcut Audit**: Dedicated `backend/app/signature_v2_runtime.py` resolves indexed `"P"` palettes before EXIF stripping (`0.0` tensor diff vs. raw files), and `soft_gray` was rejected (`0.8225` scalar intensity shortcut AUC) in favor of `otsu_binary` (`0.5694` scalar shortcut AUC).
  - **Why not reuse Siamese?** The pairwise Siamese model requires a genuine reference signature and cannot produce a one-image genuine/forged score. `Mels22/SigDetectVerifyFlow` lacks per-image genuine/forged labels (`216/415` images appear in both genuine and forged pairs) and signer IDs, so it was excluded from single-image training/testing.
  - See [docs/single-signature-evaluation-report.md](docs/single-signature-evaluation-report.md) for full held-out metrics, calibration bins, per-signer breakdown, and per-image CSV details.

### Legacy Signature Comparison Model (Preserved on Disk)
- **Preserved Model**: **Siamese CNN with contrastive learning** (`SiameseCNN-Contrastive`, v`0.2.0-phase9`; `siamese_signature.pt`), kept available on `POST /api/v1/compare-signatures` for reference comparison.
  - Foundational Reference: Jane Bromley, Isabelle Guyon, Yann LeCun, Eduard Säckinger, and Roopak Shah, *"Signature Verification using a 'Siamese' Time Delay Neural Network"* (NeurIPS 1993): https://papers.nips.cc/paper_files/paper/1993/hash/288cc0ff022877bd3df94bc9360b9c5d-Abstract.html
- **Experimental Pretrained Baseline Evaluated**: [`T0KII/signature-similarity`](https://huggingface.co/T0KII/signature-similarity) (Keras 3 / TensorFlow).
  - Its Hugging Face model card reports **no measured accuracy**. Evaluated experimentally on `SigDetectVerifyFlow` (`504` test pairs), it scored **ROC-AUC `0.6679`** and **EER `36.86%`**, and is not used for serving.

---

## 5. Datasets

All dataset metadata, commit revisions, license checks (including original-source terms), preparation details, and exclusion decisions (`HanSig` and `570Www`) are documented in [datasets/README.md](datasets/README.md) and [datasets/manifest.csv](datasets/manifest.csv).

Actual dataset binaries and raw images are **not stored in Git** (`datasets/raw/` and `datasets/prepared/` total `~2.57 GiB` locally) due to storage size and original-source non-commercial/no-redistribution terms (such as FKI IAM and CEDAR).

---

## 6. Setup, Download, and Run Instructions

### Prerequisites
- Python 3.11–3.13 (tested with Python 3.13.16 in `.venv`)
- Node.js 20+ and npm (tested with Node v24.21.0 and npm 11.19.0)

### 1. Python Environment Setup (Backend & ML)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Frontend Dependency Setup
```powershell
npm install
```

### 3. Download Approved Datasets, Verify Splits & Train/Evaluate
```powershell
.\.venv\Scripts\python.exe scripts\prepare_datasets.py
.\.venv\Scripts\python.exe scripts\prepare_single_signature_data_v2.py
.\.venv\Scripts\python.exe scripts\verify_splits.py
.\.venv\Scripts\python.exe scripts\train_handwriting.py --epochs 2 --batch-size 64 --train-cap 3840 --val-cap 960 --test-cap 800 --unfreeze-from 6
.\.venv\Scripts\python.exe scripts\train_single_signature_v2.py
.\.venv\Scripts\python.exe scripts\evaluate_single_signature_v2.py
.\.venv\Scripts\python.exe scripts\train_signatures.py --epochs 10 --batch-size 64
.\.venv\Scripts\python.exe scripts\evaluate_phase7.py
```

### 4. Run Backend API, Frontend UI & Tests
Start the FastAPI backend (`http://127.0.0.1:8000`):
```powershell
.\.venv\Scripts\uvicorn.exe backend.app.main:app --host 127.0.0.1 --port 8000
```
In a second terminal, start the Next.js frontend (`http://localhost:3000`):
```powershell
npm run dev
```
Run verification checks:
```powershell
.\.venv\Scripts\pytest.exe backend/tests/test_api.py backend/tests/test_signature_v2.py -v
npm run typecheck
npm run build
```

---

## 7. Measured Evaluation Results

Evaluation results reflect performance on our specific held-out test sets and **are not model guarantees** (we do not promise 95% or 100% accuracy). Full details are in [docs/single-signature-evaluation-report.md](docs/single-signature-evaluation-report.md), [docs/phase7-evaluation-report.md](docs/phase7-evaluation-report.md), and `models/checkpoints/phase9_evaluation_report.json`.

- **Single-Image Signature Screening (`convnext_tiny-SingleSignature-V2`, `0.2.0-sig-v2` — Active UI)**:
  - **Signer-Disjoint `T0KII` Sealed Test (`12` unseen writers, `576` images):** ROC-AUC **0.8226**, EER **24.65%**, Accuracy @ `cal_tau_eer=0.6465`: **74.83%** (`TN=220, FP=68, FN=77, TP=211`, FAR `26.74%`, FRR `23.61%`, F1 `0.7443`), `test ECE` **0.0737**, `test Brier` **0.1760** (`6`-signer calibration LOOCV `ECE = 0.1096`).
  - **Tri-State (`Inconclusive` band `[0.5265, 0.7665)`):** Coverage **78.99%** (`21.01%` inconclusive), resolved accuracy **78.90%** (`tri_FRR 17.36%`, `tri_FAR 15.97%`).
  - **Per-Signer Spread:** Accuracy spans `47.92%` (`cedar_w02`) to `91.67%` (`cedar_w16`).
- **Handwriting (`ConvNeXt-Tiny-Handwriting`, v`0.2.0-phase9` — Native `128×384` Tiling)**:
  - **Primary Writer-Disjoint Test (`5,830` lines):** Accuracy **99.14%**, ROC-AUC **0.9994**, FPR **0.96%**, FNR **0.75%**, ECE **0.0065**.
  - **Held-Out `breitburg/penpal` (`5,830` balanced; `3,000` `penpal`):** Balanced accuracy **99.52%** (`penpal` recall **100.00%**; shares `sjvasquez` Graves-RNN generator family with `OpenHand-Synth`).
  - **Distortion Suite (`600` × 5 = `3,000` checks):** `99.33%` clean → `99.17%` (`jpeg_q45`, `lighting_uneven`), `98.17%` (`resize_half_roundtrip`), `95.67%` (`blur_gaussian_r1_5`), `91.17%` (`phone_photo_composite`).
- **Legacy Siamese Reference Comparison (`SiameseCNN-Contrastive`, v`0.2.0-phase9` — Preserved)**:
  - **`T0KII` Test (`12` unseen writers, `576` pairs):** *1v1* ROC-AUC **0.7852**, EER **29.34%**; *3-Ref* ROC-AUC **0.8028**, EER **24.65%**; *Distortions*: `lighting_uneven` **0.7815** AUC, `phone_photo_composite` **0.7615** AUC (`30.21%` tri-state FRR).
  - **`Mels22/SigDetectVerifyFlow` Secondary Check (`372` deduplicated pairs, `2` clusters, lacks signer IDs):** ROC-AUC **0.8164**, EER **25.80%** (does **not** establish signer-disjointness).

---

## 8. Limitations & Privacy

- **Not Proof of Authorship or Legal Authenticity**: All model outputs are statistical estimates, never forensic proof of AI authorship, human identity, or legal signature authenticity.
- **Cross-Generator & Lighting Fragility**: Handwriting accuracy drops sharply on unseen synthetic renderers (`penpal` `59.06%`), and global Otsu signature thresholding fails under uneven lighting/phone shadows (`99.65%` FRR).
- **Offline Static Image & Script Limits**: Signature comparison lacks pen pressure, velocity, and stroke order; all training/evaluation covered English/Western Latin corpora only.
- **Ephemeral Privacy**: Uploaded images are validated in memory, stripped of EXIF metadata, processed ephemerally without saving to disk or browser storage, and never added to training sets.
