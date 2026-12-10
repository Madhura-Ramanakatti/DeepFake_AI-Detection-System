# Single-Image Signature Screening Evaluation Report (v2)

> **Strict Separation & Honesty Policy:** Measured once on the sealed test split using `convnext_tiny-SingleSignature-V2` (`0.2.0-sig-v2`, checkpoint `models/experiments/signature_v2/best_signature_v2.pt`, SHA-256 `157aed1070fb48d5be82248a6c1d78f4d00405b1113975fc3de09396dc6344fd`) and strictly signer-disjoint 4-way CEDAR splits (`seed = 42`). **No test samples were used for training, architecture selection, threshold selection, or temperature calibration.** Results are experimental research estimates—not proof of identity, legal authenticity, or AI-generated signature detection.

---

## 1. Dataset Provenance, License Terms & 4-Way Split Plan

- **Included Source:** `T0KII/signatures-dataset` (`f31ea14511cc6a6f601502e5c85dc9b94cfa0427`, local `datasets/raw/t0kii_signatures/`). HF dataset card lists `MIT`; original source is the **CEDAR Signature Dataset (University at Buffalo)** under non-commercial academic/research terms with no third-party raw redistribution.
  - Contains `2,640` valid PNGs across `55` writers (`1,320` genuine `original_*.png` + `1,320` human skilled forgeries `forgeries_*.png`, `24 + 24` per signer). **Zero AI-generated signatures exist in the dataset.**
- **Excluded Source:** `Mels22/SigDetectVerifyFlow` (`datasets/raw/sigdetect_verify_flow/data/`) has `6,414` pair rows across `415` unique images (`0` signer IDs); **`216 / 415` unique images appear in both `label=0` and `label=1` pairs**, making single-image genuine/forged labels undefined without inventing labels.
- **Reproducible 4-Way Signer-Disjoint Split (`seed = 42`, `datasets/prepared/signatures_single_v2/manifest.csv`):**
  - `train`: `31` signers (`1,488` images: `744` genuine / `744` forged) — model training only
  - `val`: `6` signers (`288` images: `144` genuine / `144` forged) — preprocessing & model selection only
  - `calibration`: `6` signers (`288` images: `144` genuine / `144` forged) — temperature calibration & EER threshold selection only
  - `test` (**sealed**): `12` signers (`576` images: `288` genuine / `288` forged) — single final evaluation only
- **Pre-Split Duplicate & Leakage Audit:** `0` corrupt PNGs, `0` raw SHA-256 duplicates, `0` raw grayscale SHA-256 duplicates, `0` raw `dHash <= 8` pairs, `0` cross-signer normalized `dHash <= 8` pairs (`78` same-signer normalized `dHash <= 8` pairs and `3` same-signer normalized exact hashes), and **`0` cross-split overlap** across all `6` split pairs (`signer_id`, `raw_sha256`, `raw_gray_sha256`, `norm_sha256`, `dHash <= 8`).

---

## 2. Shortcut Audit & Validation Model Comparison (`split == 'val'`)

- **Raw Encoding Confound:** `1,248 / 1,320` CEDAR `forgeries_*.png` files are indexed PIL mode `"P"` (`bg_med ~ 254–255`), while `1,248 / 1,320` `original_*.png` files are mode `"L"` (`bg_med ~ 238–241`).
  - **Live Decode Bug Fixed (`v2`):** Previously, shared `validate_and_decode_image` stripped EXIF by copying raw `"P"` pixel indices without palette resolution (`max_tensor_abs_diff = 4.4643` on `"P"` files). `backend/app/signature_v2_runtime.py` resolves `"P"` to `"RGB"`/`"RGBA"` before metadata stripping, verified at **`0.0` tensor max diff** on both `"L"` and `"P"` files.
- **Scalar Shortcut Rejection:** `4`-feature logistic check (`ink_cov`, `ink_mean`, `ink_std`, `bg_mean`) on `train -> val`:
  - `soft_gray` (rejected): **`0.8225` ROC-AUC** (residual scanner/quantization leakage)
  - `otsu_binary` (selected): **`0.5694` ROC-AUC** (near chance; neutralizes scanner tonal shortcuts)
- **Model Selection on `val` (`288` images, `6` unseen signers):**
  - `convnext_tiny__otsu_binary` *(selected winner)*: **`0.8460` ROC-AUC**, `0.1719` Brier, `0.6378` NLL, `0.2535` EER, `77.43%` acc@0.50
  - `convnext_tiny_linear__otsu_binary`: `0.8453` ROC-AUC, `0.1647` Brier, `0.6332` NLL, `0.2083` EER, `78.82%` acc@0.50
  - `resnet34_linear__otsu_binary`: `0.7991` ROC-AUC, `0.2195` Brier, `65.97%` acc@0.50
  - `resnet34__otsu_binary`: `0.7969` ROC-AUC, `0.2177` Brier, `70.49%` acc@0.50
  - `efficientnet_b0__otsu_binary`: `0.7875` ROC-AUC, `0.2376` Brier, `70.14%` acc@0.50
  - `efficientnet_b0_linear__otsu_binary`: `0.7447` ROC-AUC, `0.2471` Brier, `69.10%` acc@0.50

---

## 3. Calibration Split & Sealed Test Results

### Held-Out Calibration (`split == 'calibration'`, `288` images, `6` signers)
- Uncalibrated: `ECE = 0.1394`, `Brier = 0.1752`, `NLL = 0.5409`, `ROC-AUC = 0.8656`
- Temperature Scaled (`T = 1.8712`): `ECE = 0.0929`, `Brier = 0.1587`, `NLL = 0.4742`, **`cal_tau_eer = 0.6465`** (`EER = 0.2604`)
- 6-Signer LOOCV within `calibration`: `LOOCV ECE = 0.1096`, `LOOCV Brier = 0.1680`

### Sealed Test Evaluation (`split == 'test'`, `576` images, `12` unseen signers)

| Operating Point | Accuracy | Precision (Forged) | Recall (Forged) | F1 (Forged) | FAR *(Forged → Genuine)* | FRR *(Genuine → Forged)* | CM (`TN / FP / FN / TP`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`0.50`** | `75.35%` | `0.7086` | `0.8611` | `0.7774` | `13.89%` (`40/288`) | `35.42%` (`102/288`) | `186 / 102 / 40 / 248` |
| **`cal_tau_eer = 0.6465`** | `74.83%` | `0.7563` | `0.7326` | `0.7443` | `26.74%` (`77/288`) | `23.61%` (`68/288`) | `220 / 68 / 77 / 211` |

- **Discrimination:** `ROC-AUC = 0.8226` | Intrinsic `EER = 0.2465` (down from `0.2674` on v1)
- **Tri-State Abstention (`±0.12` band `[0.5265, 0.7665)`):**
  - Coverage: **`78.99%`** (`455/576` resolved; `121` / `21.01%` `Inconclusive`)
  - Resolved Accuracy: **`78.90%`** | Tri-state FRR: `17.36%` (`50/288`) | Tri-state FAR: `15.97%` (`46/288`)
- **Sealed Test Calibration (`T = 1.8712`):** Uncalibrated `ECE = 0.1223`, `Brier = 0.1904` → Temperature-scaled **`ECE = 0.0737`**, **`Brier = 0.1760`**, `NLL = 0.5308`.
  - Calibration meets `ECE <= 0.08` on clean CEDAR scans, so UI displays percentages as **CEDAR-Calibrated Probability Estimates** alongside `Test ECE: 0.0737 · Brier: 0.1760` and explicit caveats that unseen-signer calibration varies (`6`-signer LOOCV `ECE = 0.1096`) and does not transfer automatically outside CEDAR.
- **Image Quality Stratification:** `clean_no_warnings` (`563`): `ROC-AUC = 0.8180`, `acc@0.6465 = 74.42%`. `has_warnings` (`13`: `13` blur, `1` poor_crop): `acc@0.6465 = 92.31%` (`n=13`, `roc_auc: null`).

---

## 4. Per-Signer Breakdown (`12` Unseen Test Signers) & Failure Cases

- Per-signer accuracy at `cal_tau_eer = 0.6465` spans **`47.92%`** (`cedar_w02`, `ROC-AUC = 0.5469`, `100.00%` genuine false-reject rate) and **`52.08%`** (`cedar_w48`, `95.83%` FRR) up to **`89.58%`** (`cedar_w09`, `1.0000` AUC; `cedar_w15`, `0.9913` AUC) and **`91.67%`** (`cedar_w16`, `0.9844` AUC).
- High-confidence errors still occur when natural writer morphology overlaps forgery patterns without a same-signer reference (`cedar_w48_genuine_09` scored `0.9369` forged; `cedar_w07_forged_21` scored `0.1018` forged).
- **Artifacts & Rollback:** Evaluation logs live in `models/experiments/signature_v2/test_evaluation_report.json` and `test_per_image_eval.csv`. Legacy rollback checkpoints `models/checkpoints/single_signature_clf.pt` and `models/checkpoints/siamese_signature.pt` remain intact on disk.

---

## 5. Known Limitations

1. **No Reference Matching:** Single-image screening cannot confirm writer identity against genuine samples from a specific signer.
2. **Human Skilled Forgeries Only:** `"Forged"` represents CEDAR human skilled forgeries only—not AI-generated signatures.
3. **Domain Scope:** Trained and calibrated solely on clean academic CEDAR paper scans (`55` Western writers); smartphone shadows, non-Latin scripts, or complex backgrounds fall outside domain.
