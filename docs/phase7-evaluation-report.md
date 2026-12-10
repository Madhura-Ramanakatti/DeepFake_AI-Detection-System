# Phase 7 Evaluation Report

> **Strict Separation Policy:** Every metric below was measured directly on our frozen Phase 6 checkpoints using held-out evaluation splits and identical inference preprocessing ([backend/app/preprocessing.py](../backend/app/preprocessing.py)). **No external paper accuracy is copied into these results, no thresholds were tuned on test data, and neither checkpoint was modified or retrained.**

---

## 1. Test Conditions, Hardware & Latency

- **Hardware**: `Windows-11-10.0.26200-SP0`, Intel64 Family 6 Model 154 Stepping 4 (`8` logical CPUs, `torch_num_threads=8`, `device=cpu`), Python `3.13.16`, PyTorch `2.15.0+cpu`
- **Total Evaluation Runtime**: `2,987.9s` (~49.8 min) via [scripts/evaluate_phase7.py](../scripts/evaluate_phase7.py)
- **Checkpoints Verified Unchanged Before & After Evaluation**:
  - `models/checkpoints/convnext_handwriting.pt` — SHA-256 `ad7236080feab188276181d3d85a49e8e172231e16251714823aeee3f319f85f` (temperature `T = 1.0992` from `val`)
  - `models/checkpoints/siamese_signature.pt` — SHA-256 `d6a1f687402e714cd10bb4cd191e56811234de3ef9beb2ef00391ee30283770b` (thresholds `tau_genuine = 0.1421`, `tau_eer = 0.1921`, `tau_forgery = 0.2421` from `val`)
- **Single-Request End-to-End Inference Latency** (measured over `n=30` requests via `ModelRegistry` on CPU, including preprocessing):
  - **Handwriting (`ConvNeXt-Tiny`)**: Mean **`298.0 ms`** | p50 **`259.6 ms`** | p95 **`502.6 ms`**
  - **Signature 1v1 (`SiameseCNN`)**: Mean **`27.6 ms`** | p50 **`27.6 ms`** | p95 **`32.8 ms`**

---

## 2. Track A — Handwriting Analysis (`ConvNeXt-Tiny-Handwriting`, v`0.1.0-phase6`)

### A. Held-Out Test Splits (Writer-Disjoint & Unseen Source)

| Evaluation Split | Count | Accuracy | Precision (Synth) | Recall (Synth) | F1 | ROC-AUC | Confusion Matrix (`TN / FP / FN / TP`) | FPR (`Human->Synth`) | FNR (`Synth->Human`) | ECE | Brier |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: |
| **Primary Writer-Disjoint Test** (`IAM-line` test + `OpenHand-Synth` 61 unseen writers) | 5,830 | **94.89%** | 98.05% | 91.60% | 0.9471 | 0.9931 | `2,862 / 53 / 245 / 2,670` | **1.82%** | **8.40%** | 0.0319 | 0.0366 |
| **Unseen Synthetic Source Test** (`IAM-line` test + held-out `breitburg/penpal`) | 5,830 | **59.06%** | 91.64% | **19.93%** | 0.3274 | 0.8919 | `2,862 / 53 / 2,334 / 581` | **1.82%** | **80.07%** | 0.3584 | 0.3380 |

- **All `3,000` `breitburg/penpal` lines**: Recall = **`19.93%`**, FNR = **`80.07%`**, mean $P(\text{synthetic}) = 0.2496$.
- **Abstention (`|p - 0.5| < 0.12` uncertain band)**:
  - On primary `5,830` test: `2.44%` flagged uncertain → resolved accuracy **`96.15%`**.
  - On unseen `penpal` `5,830` test: `4.72%` flagged uncertain → resolved accuracy **`59.91%`**.

### B. Breakdown by Dataset / Source / Script & Image Quality (`5,830` Test)

All handwriting splits are **English (Latin script)**:
- **By Dataset Source**:
  - `Teklia/IAM-line` (`2,915` human lines, upstream RWTH test split): Specificity **`98.18%`**, FPR **`1.82%`**, mean $P(\text{synthetic}) = 0.0349$.
  - `to-be/OpenHand-Synth` (`2,915` synthetic lines, `61` unseen `writer_id`s): Recall **`91.60%`**, FNR **`8.40%`**, mean $P(\text{synthetic}) = 0.9013$.
  - `breitburg/penpal` (`3,000` synthetic lines, `13` priming authors, 100% unseen during training): Recall **`19.93%`**, FNR **`80.07%`**, mean $P(\text{synthetic}) = 0.2496$.
- **By Client Quality-Warning Bucket** (`compute_handwriting_quality_warnings` on the `5,830` normalized test lines):
  - **Clean subset** (`1,986` lines): Accuracy **`96.88%`**, ROC-AUC **`0.9982`**, FPR **`0.24%`** (`2/847`), FNR **`5.27%`** (`60/1,139`).
  - **Quality-warning subset** (`3,844` lines; trigger counts: `glare=3,453`, `poor_crop=614`, `low_resolution=44`, `blur=1`): Accuracy **`93.86%`**, ROC-AUC **`0.9896`**, FPR **`2.47%`** (`51/2,068`), FNR **`10.42%`** (`185/1,776`).
  - *Note on `glare` trigger*: Because prepared lines have bright clean white margins (`32–85%` pixels `>= 248`), the `glare` pixel-ratio heuristic triggers frequently on clean margin lines; refining that threshold to distinguish specular hotspots from clean paper margins is an actionable improvement.

### C. Confidence Calibration (`5,830` Primary Test vs. `5,830` Unseen `penpal`)
- **In-distribution calibration is strong overall (`ECE = 0.0319`, `Brier = 0.0366`)**:
  - `[0.0, 0.1)` bin (`n = 2,770`): mean $P(\text{synth}) = 0.0103$, empirical synthetic rate = `0.0220` (`97.80%` bin accuracy).
  - `[0.9, 1.0]` bin (`n = 2,383`): mean $P(\text{synth}) = 0.9876$, empirical synthetic rate = `0.9950` (`99.50%` bin accuracy).
  - Intermediate bins `[0.1, 0.5)` (`n = 337`) are slightly under-confident on synthetic edge cases (`empirical_synthetic_rate` ranges from `44.9%` to `74.7%`).
- **Under domain shift (`penpal`), calibration breaks (`ECE = 0.3584`)**: `[0.0, 0.1)` (`n = 4,252`) averages $P(\text{synth}) = 0.0191$ while containing `36.29%` synthetic `penpal` lines (`bin_accuracy = 63.71%`).

### D. Robustness Stress Tests (`600` Balanced Test Lines × 5 Distortions = `3,000` Checks)

| Condition | Accuracy | Precision | Recall | F1 | ROC-AUC | CM (`TN/FP/FN/TP`) | FPR | FNR | ECE |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: |
| **Clean 600 baseline** | 95.00% | 96.88% | 93.00% | 0.9490 | 0.9932 | `291 / 9 / 21 / 279` | 3.00% | 7.00% | 0.0211 |
| **Blur (`GaussianBlur r=1.5`)** | 91.50% | 98.82% | 84.00% | 0.9081 | 0.9853 | `297 / 3 / 48 / 252` | 1.00% | 16.00% | 0.0847 |
| **Resize (`0.5× -> 2.0×`)** | 93.50% | 97.45% | 89.33% | 0.9322 | 0.9877 | `293 / 7 / 32 / 268` | 2.33% | 10.67% | 0.0510 |
| **Compression (`JPEG q=45`)** | 95.00% | 97.87% | 92.00% | 0.9485 | 0.9933 | `294 / 6 / 24 / 276` | 2.00% | 8.00% | 0.0298 |
| **Lighting (`uneven gradient`)** | 95.00% | 96.88% | 93.00% | 0.9490 | 0.9927 | `291 / 9 / 21 / 279` | 3.00% | 7.00% | 0.0226 |
| **Phone-photo composite** | **89.33%** | 98.76% | **79.67%** | 0.8819 | 0.9868 | `297 / 3 / 61 / 239` | 1.00% | **20.33%** | 0.1120 |

- **Observation**: Blur and phone-photo composite cause the synthetic false-negative rate (`FNR`) to jump from `7.00%` to `16.00%` and `20.33%` respectively, because smoothing and perspective resampling soften subtle synthetic stroke artifacts toward human-like ink appearance (`ECE` rises to `0.1120`).

### E. Concrete Handwriting Failure Examples (`test`)
- **False Positives (Human flagged as Synthetic)**: `iam_test_00467` ($P=0.9960$), `iam_test_01348` ($P=0.9916$), `iam_test_02654` ($P=0.9891$), `iam_test_02376` ($P=0.9774$), `iam_test_00162` ($P=0.9723$).
- **False Negatives (Synthetic missed as Human)**: `ohs_test_01678` (`ohs_w59`, $P=0.0042$), `ohs_test_00398` (`ohs_w71`, $P=0.0044$), `ohs_test_00890` (`ohs_w71`, $P=0.0055$), `ohs_test_00458` (`ohs_w71`, $P=0.0055$), `ohs_test_01772` (`ohs_w11`, $P=0.0094$).

---

## 3. Track B — Signature Comparison (`SiameseCNN-Contrastive`, v`0.1.0-phase6`)

### A. Primary Provably Signer-Held-Out Benchmark (`T0KII` `test`, `12` Unseen Writers, `576` Queries)

| Mode | Count | ROC-AUC | Intrinsic EER | Binary Acc @ `tau_eer=0.1921` | Precision (Forg) | Recall (Forg) | F1 | CM (`TN/FP/FN/TP`) | FAR (FNR) | FRR (FPR) | Tri-State Coverage | Inconclusive Rate | Tri-State Resolved Acc | Tri-State FAR | Tri-State FRR |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1-vs-1 Pairs** | 576 | **0.7370** | **34.20%** | 65.80% | 62.33% | 79.86% | 0.7002 | `149 / 139 / 58 / 230` | 20.14% | 48.26% | 74.48% | 25.52% | 68.07% | **9.38%** | 38.19% |
| **3-Reference Aggregation** | 576 | **0.7394** | **35.07%** | 64.41% | 60.40% | 83.68% | 0.7016 | `130 / 158 / 47 / 241` | 16.32% | 54.86% | 68.23% | 31.77% | **70.23%** | **2.08%** | 38.54% |

- **Tri-State 3×2 Breakdown (`T0KII` 1v1 vs. 3-Ref)**:
  - **1-vs-1**: True Genuine → `{likely_genuine: 93, inconclusive: 85, possible_forgery: 110}`; True Forgery → `{likely_genuine: 27, inconclusive: 62, possible_forgery: 199}`.
  - **3-Ref**: True Genuine → `{likely_genuine: 74, inconclusive: 103, possible_forgery: 111}`; True Forgery → `{likely_genuine: 6, inconclusive: 80, possible_forgery: 202}` (**false-accepts drop from `27` down to `6`** when using 3 references!).
- **Similarity Calibration (`T0KII` 1v1, `sim = exp(-distance)`)**: Monotonic relationship between predicted similarity and genuine rate: `[0.2, 0.4)` (`0.0%` genuine, `n=22`), `[0.4, 0.6)` (`22.37%`, `n=76`), `[0.6, 0.8)` (`43.91%`, `n=230`), `[0.8, 1.0]` (`68.55%`, `n=248`; `70.39%` under 3-ref).

### B. Secondary Image-Disjoint Cross-Format Check (`Mels22/SigDetectVerifyFlow` `test`, `504` Pairs)

> **Provenance Caveat:** `SigDetectVerifyFlow` lacks explicit signer IDs (`test` has only `2` connected image-hash clusters / `44` unique images), so this split verifies image-disjoint cross-format performance rather than guaranteed unseen signers.

- **`SiameseCNN-Contrastive` (ours)**: ROC-AUC **`0.7021`**, EER **`34.72%`**, binary accuracy @ `tau_eer=0.1921`: `57.74%` (`CM: 88 / 176 / 37 / 203`, `FAR = 15.42%`, `FRR = 66.67%`); tri-state coverage `76.39%` (resolved accuracy `61.82%`, `FAR = 7.92%`, `FRR = 48.48%`).
- **Experimental `T0KII/signature-similarity` Keras Baseline** (same `504` pairs): ROC-AUC **`0.6679`**, EER **`36.86%`**.

### C. Signature Robustness Stress Tests (`T0KII` `576` Pairs × 5 Distortions)

| Condition | ROC-AUC | EER | Binary Acc @ `tau_eer` | CM (`TN/FP/FN/TP`) | Binary FAR / FRR | Tri-State Coverage | Tri-State Resolved Acc |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: |
| **Clean baseline (`1v1`)** | 0.7370 | 34.20% | 65.80% | `149 / 139 / 58 / 230` | 20.14% / 48.26% | 74.48% | 68.07% |
| **JPEG (`q=45`)** | 0.7410 | 33.68% | 62.15% | `122 / 166 / 52 / 236` | 18.06% / 57.64% | 76.04% | 67.35% |
| **Resize (`0.5× -> 2.0×`)** | 0.6139 | 41.49% | 49.83% | `27 / 261 / 28 / 260` | 9.72% / 90.62% | 91.84% | 49.15% |
| **Blur (`GaussianBlur r=1.5`)** | 0.5723 | 43.92% | 49.48% | `13 / 275 / 16 / 272` | 5.56% / 95.49% | 94.10% | 50.00% |
| **Lighting (`uneven gradient`)** | **0.4585** | **55.90%** | 53.30% | `40 / 248 / 21 / 267` | 7.29% / 86.11% | 90.10% | 52.60% |
| **Phone-photo composite** | **0.4543** | **53.65%** | 50.17% | `1 / 287 / 0 / 288` | 0.00% / **99.65%** | 99.65% | 50.17% |

- **Critical Failure Diagnosis**: Global Otsu binarization (`cv2.threshold(..., THRESH_BINARY + THRESH_OTSU)`) in `normalize_signature_image` collapses under uneven shadow/lighting gradients (`lighting_uneven` and `phone_photo_composite`), turning the shaded side of the page into solid black ink and causing **`99.65%` FRR** (nearly every genuine signature flagged as forgery). Switching to adaptive local thresholding (e.g., Sauvola/Gaussian adaptive threshold) before foreground cropping is the #1 recommended preprocessing fix for future iterations.

### D. Concrete Signature Failure Examples (`T0KII` `test`)
- **Worst False-Accept Skilled Forgeries** (closest embedding distance to genuine reference): `cedar_w16` (`w16_orig_1` vs `w16_forg_1`, dist `0.0380`), `cedar_w06` (`w06_orig_5` vs `w06_forg_5`, dist `0.0481`), `cedar_w02` (`dist=0.0589`), `cedar_w07` (`dist=0.0597`), `cedar_w18` (`dist=0.0717`).
- **Worst False-Reject Genuine Pairs** (high intra-signer variation): `cedar_w41` (`w41_orig_17` vs `w41_orig_18`, dist `0.8688`; `w41_orig_23` vs `w41_orig_24`, dist `0.8512`; `w41_orig_11` vs `w41_orig_12`, dist `0.6662`; `w41_orig_19` vs `w41_orig_2`, dist `0.5926`) and `cedar_w16` (`w16_orig_8` vs `w16_orig_9`, dist `0.5907`).

---

## 4. Summary of Known Limitations

1. **Cross-Generator Drop (Handwriting)**: In-distribution writer-disjoint accuracy (`94.89%`) drops to **`59.06%`** (`19.93%` recall) on `breitburg/penpal` without retraining on that renderer.
2. **Skilled-Forgery Difficulty (Signatures)**: Static offline comparison yields **`34.20%` EER** on unseen CEDAR writers (`T0KII` `test`); skilled visual imitations and high intra-signer variance (`cedar_w41`) remain challenging without stroke dynamics.
3. **Global Otsu Fragility**: Uneven lighting/phone shadows break global Otsu signature thresholding (`FRR = 99.65%`), restricting current signature reliability to clean, evenly lit flatbed scans.
4. **Domain & Provenance Scope**: Evaluated strictly on English/Western datasets; `Teklia/IAM-line` does not expose per-writer IDs in HF metadata, and `SigDetectVerifyFlow` lacks signer IDs.
