# Models Directory

> **Status (Phase 8):** Trained PyTorch checkpoints and Phase 7 evaluation reports are stored locally in `models/checkpoints/` (git-ignored). No model binaries are committed to Git. Detailed Phase 7 evaluation metrics are in [docs/phase7-evaluation-report.md](../docs/phase7-evaluation-report.md).

This project uses **two separate models** because handwriting-origin detection and signature comparison solve fundamentally different tasks.

---

## 1. Track A — Handwriting Analysis Model (`ConvNeXt-Tiny-Handwriting`, v`0.1.0-phase6`)

- **Architecture**: `torchvision.models.convnext_tiny` (Liu et al., CVPR 2022) initialized from ImageNet-1K weights (initialization only, not an AI detector) and fine-tuned (blocks `6..7` + classifier head, 2 epochs, temperature-calibrated `T = 1.0992` on `val`) on normalized `128×384` grayscale line tensors.
- **Approved Training Data**: `1,280` balanced lines (`640` `Teklia/IAM-line` + `640` English `to-be/OpenHand-Synth` across disjoint `train` writers).
- **Phase 7 Measured Results (NOT Published Paper Benchmarks & NOT Model Guarantees)**:
  - **Primary Writer-Disjoint Test** (`5,830` lines: `2,915` `IAM-line` test + `2,915` `OpenHand-Synth` `61` unseen writers):
    - Accuracy: **`94.89%`** | Precision: **`98.05%`** | Recall: **`91.60%`** | F1: **`0.9471`** | ROC-AUC: **`0.9931`** | FPR: **`1.82%`** | FNR: **`8.40%`** | ECE: **`0.0319`**
  - **Excluded Synthetic Source Test** (`5,830` balanced lines: `2,915` `IAM-line` test + `2,915` held-out `breitburg/penpal`; `3,000` `penpal` lines):
    - Accuracy: **`59.06%`** | Precision: **`91.64%`** | Recall: **`19.93%`** | F1: **`0.3274`** | ROC-AUC: **`0.8919`** | FNR: **`80.07%`** | ECE: **`0.3584`**
  - **Robustness (`600` lines × 5 distortions = `3,000` checks)**: Clean baseline **`95.00%`** → `jpeg_q45` **`95.00%`**, `lighting_uneven` **`95.00%`**, `resize_half_roundtrip` **`93.50%`**, `blur_gaussian_r1_5` **`91.50%`** (`FNR 16.00%`), `phone_photo_composite` **`89.33%`** (`FNR 20.33%`, `ECE 0.1120`).
- **TSD + BAD-Net Comparison**: Excluded because `570Www/AI-Generated-Handwriting-Detection` code, weights, dataset URL, and license could not be verified. Published TSD + BAD-Net numbers (99.9% standard / 99.8% hard-set) remain strictly external paper claims.

---

## 2. Track B — Single-Image Signature Screening (`ConvNeXt-Tiny-SingleSignature`, v`0.1.0-single-sig` — Active UI)

- **Checkpoint**: `models/checkpoints/single_signature_clf.pt` (`a502c9ef5ebf1e57095bb0cfda2b7160f73deac0e7999502628dffec4a03d1b3`)
- **Architecture & Preprocessing**: `convnext_tiny` (`unfreeze_from=6`, `dropout=0.3`), trained on `224×224` background-flattened adaptive Otsu grayscale PNGs mapped to ImageNet RGB tensors.
- **Approved Data & Signer-Disjoint Split (`T0KII/signatures-dataset`, CEDAR layout)**: `35` train writers (`1,680` images), `8` val writers (`384` images), `12` test writers (`576` images); `50/50` balanced (`genuine` vs. human skilled `forged`). `Mels22/SigDetectVerifyFlow` excluded because it lacks per-image genuine/forged labels (`216/415` images appear in both pair classes) and signer IDs.
- **Validation Calibration**: Temperature `T = 2.6911`, `val_tau_eer = 0.6298`, `val_ece = 0.0935`.
- **Held-Out Test (`576` images, `12` unseen writers — [docs/single-signature-evaluation-report.md](../docs/single-signature-evaluation-report.md))**:
  - ROC-AUC **`0.8316`** | EER **`26.74%`** | Accuracy @ `0.6298`: **`75.35%`** (FPR `30.56%`, FNR `18.75%`, F1 `0.7672`) | `test ECE = 0.1130` (UI labels outputs as experimental **model scores**, not calibrated probabilities).
  - Tri-state (`Inconclusive` `[0.5098, 0.7498)`): coverage **`70.14%`**, resolved accuracy **`81.44%`**.
  - Per-signer range: `45.83%` (`cedar_w02`) to `95.83%` (`cedar_w16`).

---

## 3. Legacy Track B — Signature Comparison (`SiameseCNN-Contrastive`, Preserved)

- **Architecture**: Weight-sharing 4-block PyTorch Siamese CNN (`128×128` Otsu-normalized ink-intensity input, `128`-d L2-normalized embedding, contrastive loss margin `1.1`, 8 epochs), grounded in Bromley et al. (NeurIPS 1993).
- **Approved Training Data**: `2,400` balanced pairs (`1,200` `T0KII` `train` writers + `1,200` `SigDetectVerifyFlow` `train` clusters).
- **Calibrated Tri-State Thresholds (from `val`, `1,247` pairs)**:
  - `Likely Genuine`: mean distance `< 0.1421` (`tau_eer = 0.1921`)
  - `Inconclusive`: `0.1421 <= distance < 0.2421`
  - `Possible Forgery`: `distance >= 0.2421`
- **Phase 7 Measured Results**:
  - **Primary Signer-Held-Out Test — `T0KII` (`12` unseen writers, `576` queries)**:
    - *1-vs-1*: ROC-AUC **`0.7370`** | EER **`34.20%`** | Binary acc @ `tau_eer`: **`65.80%`** (FAR **`20.14%`**, FRR **`48.26%`**) | Tri-state coverage **`74.48%`** (resolved acc **`68.07%`**, FAR **`9.38%`**, FRR **`38.19%`**)
    - *3-Reference aggregation*: ROC-AUC **`0.7394`** | Tri-state coverage **`68.23%`** (resolved acc **`70.23%`**, FAR drops to **`2.08%`**)
  - **Secondary Image-Disjoint Check — `SigDetectVerifyFlow` (`504` pairs across `2` clusters, lacks signer IDs)**:
    - Does **not** establish signer-disjoint performance. Reported ROC-AUC **`0.7021`** and EER **`34.72%`** (binary acc @ `tau_eer`: `57.74%`, FAR `15.42%`, FRR `66.67%`).
  - **`T0KII` Robustness (`576` pairs × 5 distortions)**:
    - `jpeg_q45` (`0.7410` ROC-AUC / `33.68%` EER), `resize_half_roundtrip` (`0.6139` / `41.49%`), `blur_gaussian_r1_5` (`0.5723` / `43.92%`), `lighting_uneven` (`0.4585` / `55.90%`), `phone_photo_composite` (`0.4543` / `53.65%`, **`99.65%` FRR**).
    - *Failure Cause & Future Direction*: Global Otsu thresholding collapses under uneven shadow gradients; adaptive local thresholding is a possible future improvement.

### Experimental Pretrained Baseline: `T0KII/signature-similarity`
- **Model Card Check**: Built in Keras 3 / TensorFlow (`signature_model.keras`), trained on all `55` writers of `T0KII/signatures-dataset`; model card reports **no accuracy number**.
- **Measured on `SigDetectVerifyFlow` (`504` test pairs across `2` clusters; `val` `863` pairs)**:
  - `val` (`863` pairs): ROC-AUC **`0.6154`** | EER **`42.32%`**
  - `test` (`504` pairs): ROC-AUC **`0.6679`** | EER **`36.86%`**
- **Decision**: Not used for API serving.
