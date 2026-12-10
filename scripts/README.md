# Scripts

Scripts for dataset download, normalization, and split verification.

- **`preprocessing_utils.py`**: Deterministic image normalization (`normalize_handwriting_image` to 128 px grayscale PNGs; `normalize_signature_image` to 224×224 Otsu-thresholded clean-canvas grayscale PNGs) and SHA-256 pixel/byte hashing.
- **`prepare_datasets.py`**: Downloads/streams the five approved Phase 5 datasets from Hugging Face, deduplicates repeated rows/images, enforces writer/signer/cluster-disjoint train/val/test splits, reserves `breitburg/penpal` strictly for `unseen_source_test`, and writes `datasets/prepared/preparation_summary.json`.
- **`verify_splits.py`**: Verifies zero writer/signer/cluster ID overlap and zero normalized image hash overlap across train, validation, and test splits.
- **`train_handwriting.py`**: Fine-tunes `ConvNeXt-Tiny` with temperature calibration on `val`.
- **`train_signatures.py`**: Trains `SiameseCNN` with contrastive loss and calibrates tri-state thresholds on `val`.
- **`eval_t0kii_baseline.py`**: Evaluates experimental `T0KII/signature-similarity` Keras baseline on `SigDetectVerifyFlow`.
- **`evaluate_phase7.py`**: Runs frozen-checkpoint Phase 7 evaluation across full held-out test splits, `penpal`, multi-reference signatures, calibration bins, latency benchmarks, and 5-distortion robustness suites.

## Usage
```powershell
.\.venv\Scripts\python.exe scripts\prepare_datasets.py
.\.venv\Scripts\python.exe scripts\verify_splits.py
.\.venv\Scripts\python.exe scripts\evaluate_phase7.py
```
