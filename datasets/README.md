# Datasets Documentation & Phase 5 Preparation Report

This directory stores git-ignored raw downloads (`datasets/raw/`) and normalized, identity-disjoint splits (`datasets/prepared/`), alongside tracked governance metadata in [manifest.csv](manifest.csv).

---

## 1. Local Storage & Git Exclusion

- **Measured Local Footprint (`datasets/` total)**: **2,762,725,554 bytes (~2.57 GiB / 2.76 GB)**
  - `datasets/raw/iam_line`: `254.28 MiB` (`266,627,452` bytes)
  - `datasets/raw/openhand_synth`: `0.00 MiB` (`209` bytes summary JSON; streamed directly without caching the 6.8 GB archive)
  - `datasets/raw/penpal`: `0.00 MiB` (`215` bytes summary JSON; streamed directly without caching the 2.9 GB archive)
  - `datasets/raw/t0kii_signatures`: `241.66 MiB` (`253,399,241` bytes)
  - `datasets/raw/sigdetect_verify_flow`: `710.07 MiB` (`744,566,050` bytes — 1 train shard + 1 test shard)
  - `datasets/prepared/handwriting`: `1,416.89 MiB` (`1,485,715,349` bytes)
  - `datasets/prepared/signatures`: `11.86 MiB` (`12,435,955` bytes)
- **Git Hygiene**: `.gitignore` excludes `datasets/raw/`, `datasets/prepared/`, `datasets/cache/`, `samples/`, all image/Parquet/JSONL payloads, and `.venv/` so neither multi-GB datasets nor restricted source images are ever committed.

---

## 2. Prepared Splits, Identity Exclusivity & Class Balance

Verified programmatically by [scripts/verify_splits.py](../scripts/verify_splits.py) (`0` writer/signer/cluster overlap and `0` normalized image hash overlap across train/val/test):

### A. Handwriting Analysis (`datasets/prepared/handwriting/`)
- **Preprocessing**: All images converted to `L` grayscale, cropped around foreground ink (`< 235`), mild `autocontrast(cutoff=0.5)`, and resized to fixed `128 px` height PNGs to neutralize RGB ink colors (`blue`/`red`), multi-line aspect ratios, and raw canvas differences.
- **Balanced Train / Val / Test (1:1 Human vs. Synthetic)**:
  - `train`: **6,482** human (`Teklia/IAM-line`) + **6,482** synthetic (`to-be/OpenHand-Synth`, 138 writers) = **12,964**
  - `val`: **976** human (`Teklia/IAM-line`) + **976** synthetic (`to-be/OpenHand-Synth`, 21 writers) = **1,952**
  - `test`: **2,915** human (`Teklia/IAM-line`) + **2,915** synthetic (`to-be/OpenHand-Synth`, 61 writers) = **5,830**
- **Reserved Unseen-Source Test**:
  - `unseen_source_test`: **3,000** synthetic lines (`breitburg/penpal`, all 13 priming authors `0..12`)—100% excluded from train and validation.
- **Duplicates & Source Overlap Notes**:
  - Removed **1** duplicate in `OpenHand-Synth` and **14** duplicates in `penpal` (0 duplicates in `IAM-line`).
  - **Important Generator Overlap Caveat**: Both `OpenHand-Synth` and `penpal` trace to Sean Vasquez's Graves-style RNN synthesis (`sjvasquez/handwriting-synthesis`), differing in text corpora, priming styles (220+ vs. 13), and rendering/noise pipelines. Thus `penpal` evaluates unseen text/renderer/priming-style shift, *not* a fundamentally different generative family (e.g., diffusion or GANs).

### B. Signature Comparison (`datasets/prepared/signatures/`)
- **Preprocessing**: All images converted safely to grayscale, Otsu-thresholded (`THRESH_BINARY + THRESH_OTSU`) onto a clean white background, tight-cropped, and centered on a `224×224` canvas—eliminating CEDAR's `L`-vs-`P` PNG mode and scanner-grain shortcuts.
- **`T0KII/signatures-dataset` (CEDAR layout, 55 mutually exclusive writers)**:
  - `train`: **35** writers, **1,680** unique images (`840` genuine / `840` forged), **1,680** balanced intra-writer pairs (`840` genuine / `840` skilled forgery)
  - `val`: **8** writers, **384** unique images (`192` / `192`), **384** balanced pairs
  - `test`: **12** writers, **576** unique images (`288` / `288`), **576** balanced pairs
- **`Mels22/SigDetectVerifyFlow` (1 train shard + 1 test shard, signature crops only)**:
  - Read **6,414** raw rows, removed **1,243** exact duplicate pairs → **5,171** unique pairs.
  - **Key Finding**: Those 5,171 pairs come from **only 415 unique normalized signature images** forming **17 connected pseudo-signer clusters**. Splitting naively by the original HF shards would leak those images across splits.
  - Cluster-disjoint splits: `train` (**12** clusters, **295** images, **3,804** pairs: 2,004 genuine / 1,800 forged), `val` (**3** clusters, **76** images, **863** pairs: 383 genuine / 480 forged), `test` (**2** clusters, **44** images, **504** pairs: 264 genuine / 240 forged).
  - **Cross-Dataset Check**: **0** normalized pixel-hash hits between `SigDetectVerifyFlow` and `T0KII`/CEDAR.

---

## 3. Excluded Datasets (Not Downloaded)

- **`hsinmin/HanSig`**: Excluded because the GitHub repository has no explicit open-source license file (default copyright applies) and covers Chinese signatures only.
- **`570Www/AI-Generated-Handwriting-Detection`**: Excluded because its repository URL and dataset terms could not be verified.
- **Non-Commercial Boundaries**: `Teklia/IAM-line` (FKI IAM), `T0KII/signatures-dataset` (CEDAR), and `Mels22/SigDetectVerifyFlow` (Kaggle/NanoNets) remain strictly restricted to local non-commercial educational research.

---

## 4. Reproducing Preparation

```powershell
.\.venv\Scripts\python.exe scripts\prepare_datasets.py
.\.venv\Scripts\python.exe scripts\verify_splits.py
```
