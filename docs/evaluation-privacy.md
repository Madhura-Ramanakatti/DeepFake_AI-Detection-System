# Evaluation Protocol & Privacy Design

---

## 1. Accuracy Honesty & Reporting Policy

- **No Accuracy Promises**: We do **not** promise 95% or 100% accuracy for either Handwriting Analysis or Signature Comparison.
- **Published vs. App-Measured Results**: Any literature metrics (for example, TSD + BAD-Net's 99.9% standard / 99.8% hard-set benchmark accuracy) must always be labeled as **published external paper results** on their specific benchmarks and kept strictly separate from metrics actually measured on our own held-out test splits.
- **Initialization Honesty**: ImageNet-pretrained ConvNeXt-Tiny weights and unbenchmarked Hugging Face weights (`T0KII/signature-similarity`) must be fine-tuned and/or evaluated before reporting any application metrics.

---

## 2. Evaluation Plan

### Track A — Handwriting Analysis
- **Split Discipline**: Strict **writer-disjoint** splits (leveraging `Teklia/IAM-line` RWTH partitioning and `OpenHand-Synth` stratified `writer_id` splits).
- **Shortcut Controls**: Normalize single-line height, grayscale channels, background margins, and compression across human and synthetic classes so classifiers cannot rely on resolution, canvas color, or multi-line layout.
- **Metrics**: Accuracy, Precision, Recall, F1, ROC-AUC, Expected Calibration Error (ECE).
- **Robustness Checks**: Cross-generator evaluation (ensuring we do not treat `OpenHand-Synth` vs. `penpal` alone as an unseen-generator test, since both use `sjvasquez/handwriting-synthesis`), plus JPEG re-compression, blur, and resize sensitivity tests.

### Track B — Signature Comparison
- **Split Discipline**: Strict **signer-disjoint** train/validation/test splits—no signer in training may appear in test evaluation. Do not evaluate `T0KII/signature-similarity` on `T0KII/signatures-dataset` as an "unseen" benchmark.
- **Metrics**:
  - **FAR** (False Acceptance Rate, reported separately for *skilled* forgeries and *random* mismatched signers)
  - **FRR** (False Rejection Rate on genuine samples)
  - **EER** (Equal Error Rate) & **ROC-AUC**
  - **Abstention / Inconclusive Trade-off**: Error rate vs. coverage across threshold margins for the **Inconclusive** band.

---

## 3. Privacy & Data Handling

Handwriting samples and signatures are sensitive personal and biometric artifacts. The planned system enforces:
1. **Ephemeral Inference**: Uploaded images are processed in memory (or short-lived temp files deleted immediately after the response) and never stored permanently.
2. **No Silent Data Collection**: User uploads are never logged, cached to disk, or added to training datasets.
3. **Metadata Stripping**: Strip EXIF/device metadata upon upload.
4. **No Persistent Biometric Database**: The prototype does not store reference signature templates across user sessions; users supply reference signatures per comparison request.
