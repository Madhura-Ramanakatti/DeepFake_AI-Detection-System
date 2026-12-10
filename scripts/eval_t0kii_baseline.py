"""Experimental evaluation of pretrained hf://T0KII/signature-similarity on unseen SigDetectVerifyFlow clusters.

Note: T0KII/signature-similarity was trained on T0KII/signatures-dataset (all 55 writers),
so it must NOT be evaluated on T0KII as an unseen benchmark. We evaluate it strictly on
Mels22/SigDetectVerifyFlow val + test clusters (not used in T0KII training).
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "torch")

import keras  # noqa: E402
from keras import ops  # noqa: E402
import numpy as np  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402
from PIL import Image  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402


def euclidean_distance(vects):
    x, y = vects
    sum_square = ops.sum(ops.square(x - y), axis=1, keepdims=True)
    return ops.sqrt(ops.maximum(sum_square, 1e-7))

ROOT = Path(__file__).resolve().parent.parent
PREP_SIG = ROOT / "datasets" / "prepared" / "signatures"
CKPT_DIR = ROOT / "models" / "checkpoints"


def load_pairs(split: str) -> list[dict]:
    p = PREP_SIG / f"pairs_sigdetect_{split}.csv"
    with p.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def prep_128(rel_path: str) -> np.ndarray:
    with Image.open(PREP_SIG / rel_path) as im:
        g = im.convert("L").resize((128, 128), Image.Resampling.BICUBIC)
        arr = np.asarray(g, dtype=np.float32) / 255.0
    return arr[..., np.newaxis]


def eval_split(model, rows: list[dict]) -> dict:
    x1 = np.stack([prep_128(r["ref_path"]) for r in rows], axis=0)
    x2 = np.stack([prep_128(r["query_path"]) for r in rows], axis=0)
    y = np.array([int(r["is_forgery"]) for r in rows], dtype=int)

    preds = model.predict([x1, x2], batch_size=32, verbose=0).reshape(-1)
    # Check both orientations in case model outputs distance vs similarity
    auc_pos = float(roc_auc_score(y, preds))
    auc_neg = float(roc_auc_score(y, -preds))
    score = preds if auc_pos >= auc_neg else -preds
    auc = max(auc_pos, auc_neg)
    fpr, tpr, _ = roc_curve(y, score, pos_label=1)
    far = 1.0 - tpr
    frr = fpr
    eer_idx = int(np.argmin(np.abs(far - frr)))
    eer = float((far[eer_idx] + frr[eer_idx]) / 2.0)
    return {
        "count": len(rows),
        "raw_output_min": round(float(np.min(preds)), 4),
        "raw_output_max": round(float(np.max(preds)), 4),
        "orientation": "higher=forgery_distance" if auc_pos >= auc_neg else "higher=similarity",
        "roc_auc": round(auc, 4),
        "eer": round(eer, 4),
    }


def main() -> None:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = CKPT_DIR / "t0kii_baseline_report.json"
    local_dir = CKPT_DIR / "t0kii_hf_baseline"
    try:
        if not (local_dir / "signature_model.keras").exists():
            snapshot_download(
                repo_id="T0KII/signature-similarity",
                repo_type="model",
                local_dir=str(local_dir),
            )
        keras_files = list(local_dir.glob("*.keras")) + list(local_dir.glob("*.h5"))
        if not keras_files:
            raise FileNotFoundError(f"No .keras/.h5 model file found in {local_dir}")
        model = keras.saving.load_model(
            str(keras_files[0]),
            compile=False,
            safe_mode=False,
            custom_objects={"euclidean_distance": euclidean_distance},
        )
        report = {
            "status": "evaluated",
            "model_id": "T0KII/signature-similarity",
            "model_file": keras_files[0].name,
            "keras_backend": os.environ.get("KERAS_BACKEND"),
            "sigdetect_val": eval_split(model, load_pairs("val")),
            "sigdetect_test": eval_split(model, load_pairs("test")),
            "note": "Evaluated on SigDetectVerifyFlow val/test only; T0KII/signatures-dataset excluded because it was the pretrained model's training set.",
        }
    except Exception as exc:
        report = {
            "status": "load_failed",
            "model_id": "T0KII/signature-similarity",
            "keras_backend": os.environ.get("KERAS_BACKEND"),
            "error": f"{type(exc).__name__}: {exc}",
        }
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
