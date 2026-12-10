"""Phase 4: Read-only evaluation of frozen single-image signature classifier on sealed test split.

- Verifies checkpoint SHA-256 unchanged before and after evaluation.
- Never modifies or retrains the checkpoint, and never tunes thresholds on test.
- Evaluates held-out test (576 images, 12 unseen signers), plus val/train logging in
  single_signature_per_image_eval.csv, quality-warning buckets, per-signer metrics,
  calibration bins, top failures, and 5 raw-image distortion suites on test.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.architectures import build_convnext_single_signature  # noqa: E402
from backend.app.preprocessing import (  # noqa: E402
    SIGNATURE_CANVAS_SIZE,
    compute_signature_quality_warnings,
    normalize_signature_image,
    single_signature_normalized_to_tensor_array,
)

PREP_SINGLE = ROOT / "datasets" / "prepared" / "signatures_single"
RAW_SIG = ROOT / "datasets" / "raw" / "t0kii_signatures"
CKPT_DIR = ROOT / "models" / "checkpoints"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def apply_distortion(img: Image.Image, kind: str, seed_idx: int) -> Image.Image:
    gray = img.convert("L")
    w, h = gray.size
    if kind == "blur_gaussian_r1_5":
        return gray.filter(ImageFilter.GaussianBlur(radius=1.5))
    if kind == "resize_half_roundtrip":
        small = gray.resize((max(16, w // 2), max(16, h // 2)), Image.Resampling.BILINEAR)
        return small.resize((w, h), Image.Resampling.BICUBIC)
    if kind == "jpeg_q45":
        buf = io.BytesIO()
        gray.save(buf, format="JPEG", quality=45)
        buf.seek(0)
        with Image.open(buf) as d:
            d.load()
            return d.copy()
    if kind == "lighting_uneven":
        arr = np.asarray(gray, dtype=np.float32)
        xs = np.linspace(0.58, 1.08, w, dtype=np.float32)[None, :]
        ys = np.linspace(0.85, 1.05, h, dtype=np.float32)[:, None]
        if seed_idx % 2 == 1:
            xs = xs[:, ::-1]
        return Image.fromarray(np.clip(arr * (0.75 * xs + 0.25 * ys) + 12.0, 0, 255).astype(np.uint8), mode="L")
    if kind == "phone_photo_composite":
        shear = 0.04 if (seed_idx % 2 == 0) else -0.04
        warped = gray.transform(
            (w, h),
            Image.Transform.AFFINE,
            (1.0, shear, -shear * h * 0.3, 0.015, 0.98, 0.0),
            resample=Image.Resampling.BICUBIC,
            fillcolor=245,
        )
        lit = apply_distortion(warped, "lighting_uneven", seed_idx)
        blurred = lit.filter(ImageFilter.GaussianBlur(radius=0.9))
        buf = io.BytesIO()
        blurred.save(buf, format="JPEG", quality=65)
        buf.seek(0)
        with Image.open(buf) as d:
            d.load()
            return d.copy()
    raise ValueError(f"Unknown distortion: {kind}")


def compute_ece_and_bins(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> tuple[float, float, list[dict]]:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    rel_bins = []
    for i in range(n_bins):
        lo, hi = float(bins[i]), float(bins[i + 1])
        mask = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            mean_p = float(np.mean(probs[mask]))
            emp_pos = float(np.mean(labels[mask]))
            acc = float(np.mean((probs[mask] >= 0.5) == labels[mask]))
            conf = float(np.mean(np.where(probs[mask] >= 0.5, probs[mask], 1.0 - probs[mask])))
            ece += (cnt / max(1, n)) * abs(acc - conf)
            rel_bins.append(
                {
                    "bin": f"[{lo:.1f}, {hi:.1f}{']' if i == n_bins - 1 else ')'}",
                    "count": cnt,
                    "mean_pred_prob_forged": round(mean_p, 4),
                    "empirical_forged_rate": round(emp_pos, 4),
                    "bin_accuracy": round(acc, 4),
                }
            )
    brier = float(np.mean((probs - labels) ** 2)) if n > 0 else 0.0
    return round(float(ece), 4), round(float(brier), 4), rel_bins


def summarize_metrics(
    probs: np.ndarray,
    labels: np.ndarray,
    val_tau_eer: float,
    margin: float = 0.12,
    warn_counts: np.ndarray | None = None,
) -> dict:
    roc_auc = float(roc_auc_score(labels, probs)) if len(np.unique(labels)) == 2 else None
    eer = None
    if len(np.unique(labels)) == 2:
        fpr_c, tpr_c, _ = roc_curve(labels, probs, pos_label=1)
        fnr_c = 1.0 - tpr_c
        ei = int(np.argmin(np.abs(fpr_c - fnr_c)))
        eer = round(float((fpr_c[ei] + fnr_c[ei]) / 2.0), 4)

    def at_thr(thr: float) -> dict:
        preds = (probs >= thr).astype(int)
        cm = confusion_matrix(labels, preds, labels=[0, 1])
        tn, fp, fn, tp = [int(v) for v in cm.ravel()]
        return {
            "threshold": round(float(thr), 4),
            "accuracy": round(float(accuracy_score(labels, preds)), 4),
            "precision_forged": round(float(precision_score(labels, preds, zero_division=0)), 4),
            "recall_forged": round(float(recall_score(labels, preds, zero_division=0)), 4),
            "f1_forged": round(float(f1_score(labels, preds, zero_division=0)), 4),
            "confusion_matrix_labels": ["genuine (0)", "forged (1)"],
            "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
            "fpr_genuine_flagged_forged": round(fp / max(1, fp + tn), 4),
            "fnr_forged_missed_as_genuine": round(fn / max(1, fn + tp), 4),
        }

    # Tri-state around val_tau_eer +/- margin (also abstains if >=2 quality warnings and within 0.20)
    low_t = max(0.05, val_tau_eer - margin)
    high_t = min(0.95, val_tau_eer + margin)
    is_gen = probs < low_t
    is_forg = probs >= high_t
    if warn_counts is not None:
        heavy_warn = (warn_counts >= 2) & (np.abs(probs - val_tau_eer) < 0.20)
        is_gen = is_gen & (~heavy_warn)
        is_forg = is_forg & (~heavy_warn)
    is_inc = (~is_gen) & (~is_forg)
    resolved = ~is_inc
    tri_preds = np.where(is_forg, 1, 0)
    resolved_acc = float(np.mean(tri_preds[resolved] == labels[resolved])) if np.any(resolved) else 0.0

    ece, brier, rel_bins = compute_ece_and_bins(probs, labels)
    return {
        "count": int(len(labels)),
        "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
        "eer_intrinsic_on_split": eer,
        "at_threshold_0_50": at_thr(0.50),
        "at_val_threshold_eer": at_thr(val_tau_eer),
        "tri_state_at_val_threshold": {
            "tau_genuine_like": round(low_t, 4),
            "tau_forgery_like": round(high_t, 4),
            "coverage": round(float(np.mean(resolved)), 4),
            "inconclusive_rate": round(float(np.mean(is_inc)), 4),
            "resolved_accuracy": round(resolved_acc, 4),
            "tri_fpr_genuine_as_forgery": round(float(np.mean(is_forg[labels == 0])), 4) if np.any(labels == 0) else None,
            "tri_fnr_forged_as_genuine": round(float(np.mean(is_gen[labels == 1])), 4) if np.any(labels == 1) else None,
            "confusion_3x2": {
                "true_genuine": {
                    "genuine_like": int(np.sum(is_gen & (labels == 0))),
                    "inconclusive": int(np.sum(is_inc & (labels == 0))),
                    "forgery_like": int(np.sum(is_forg & (labels == 0))),
                },
                "true_forged": {
                    "genuine_like": int(np.sum(is_gen & (labels == 1))),
                    "inconclusive": int(np.sum(is_inc & (labels == 1))),
                    "forgery_like": int(np.sum(is_forg & (labels == 1))),
                },
            },
        },
        "ece": ece,
        "brier": brier,
        "reliability_bins": rel_bins,
    }


@torch.no_grad()
def predict_rows(
    model: torch.nn.Module,
    rows: list[dict],
    device: torch.device,
    temperature: float,
    distortion: str | None = None,
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray, list[list[str]]]:
    probs_all = []
    labels_all = []
    warnings_all: list[list[str]] = []

    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        tensors = []
        ys = []
        for idx, r in enumerate(batch):
            raw_path = RAW_SIG / r["raw_file"]
            with Image.open(raw_path) as raw_im:
                raw_im.load()
                if distortion is not None:
                    img_in = apply_distortion(raw_im, distortion, start + idx)
                    ws = compute_signature_quality_warnings(img_in)
                    norm_im = normalize_signature_image(img_in, target_size=SIGNATURE_CANVAS_SIZE)
                else:
                    ws = compute_signature_quality_warnings(raw_im)
                    with Image.open(PREP_SINGLE / r["rel_path"]) as norm_f:
                        norm_f.load()
                        norm_im = norm_f.copy()
                warnings_all.append([w["code"] for w in ws])
                tensors.append(single_signature_normalized_to_tensor_array(norm_im, SIGNATURE_CANVAS_SIZE))
            ys.append(int(r["y"]))
        x = torch.from_numpy(np.stack(tensors, axis=0)).to(device)
        logits = model(x)
        p_forged = torch.softmax(logits / temperature, dim=1)[:, 1].cpu().numpy()
        probs_all.append(p_forged)
        labels_all.append(np.array(ys, dtype=int))

    return np.concatenate(probs_all), np.concatenate(labels_all), warnings_all


def main() -> None:
    t0 = time.time()
    torch.set_num_threads(min(8, os.cpu_count() or 8))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_path = CKPT_DIR / "single_signature_clf.pt"
    sha_before = sha256_file(ckpt_path)
    saved = torch.load(ckpt_path, map_location=device, weights_only=True)
    temperature = float(saved["temperature"])
    val_tau_eer = float(saved["val_tau_eer"])
    margin = float(saved.get("inconclusive_band", 0.12))

    model = build_convnext_single_signature(
        num_classes=2, use_imagenet_init=False, dropout=float(saved.get("dropout", 0.3))
    )
    model.load_state_dict(saved["state_dict"])
    model.to(device).eval()

    rows = list(csv.DictReader((PREP_SINGLE / "metadata.csv").open("r", encoding="utf-8")))
    by_split = defaultdict(list)
    for r in rows:
        by_split[r["split"]].append(r)

    per_image_records = []
    split_summaries = {}
    test_probs = np.array([])
    test_labels = np.array([])
    test_warnings: list[list[str]] = []

    for split_name in ("train", "val", "test"):
        s_rows = by_split[split_name]
        print(f"Evaluating split={split_name} ({len(s_rows)} images)...", flush=True)
        probs, labels, ws = predict_rows(model, s_rows, device, temperature, distortion=None)
        w_cnts = np.array([len(x) for x in ws], dtype=int)
        split_summaries[split_name] = summarize_metrics(probs, labels, val_tau_eer, margin, w_cnts)

        low_t = max(0.05, val_tau_eer - margin)
        high_t = min(0.95, val_tau_eer + margin)
        for idx, r in enumerate(s_rows):
            pf = float(probs[idx])
            pg = 1.0 - pf
            pred_bin = "forged" if pf >= val_tau_eer else "genuine"
            w_list = ws[idx]
            if len(w_list) >= 2 and abs(pf - val_tau_eer) < 0.20:
                pred_tri = "inconclusive"
            elif pf < low_t:
                pred_tri = "genuine_like"
            elif pf >= high_t:
                pred_tri = "forgery_like"
            else:
                pred_tri = "inconclusive"

            gt = r["label"]
            correct_bin = pred_bin == gt
            if pred_tri == "inconclusive":
                correct_tri = "inconclusive"
            else:
                correct_tri = str((pred_tri == "forgery_like" and gt == "forged") or (pred_tri == "genuine_like" and gt == "genuine")).lower()

            per_image_records.append(
                {
                    "sample_id": r["sample_id"],
                    "dataset": r["source_dataset"],
                    "raw_path": f"datasets/raw/t0kii_signatures/{r['raw_file']}",
                    "norm_path": f"datasets/prepared/signatures_single/{r['rel_path']}",
                    "split": split_name,
                    "signer_id": r["signer_id"],
                    "ground_truth_label": gt,
                    "predicted_label": pred_bin,
                    "predicted_label_tri_state": pred_tri,
                    "genuine_score": round(pg, 4),
                    "forged_score": round(pf, 4),
                    "correct": str(correct_bin).lower(),
                    "correct_tri_state": correct_tri,
                    "image_quality_warnings": "|".join(w_list) if w_list else "none",
                }
            )

        if split_name == "test":
            test_probs, test_labels, test_warnings = probs, labels, ws

    # Detailed breakdown on sealed test (576 images, 12 signers)
    test_rows = by_split["test"]
    by_class_test = {}
    for cls_val, cls_name in ((0, "genuine"), (1, "forged")):
        m = test_labels == cls_val
        p_sub = test_probs[m]
        by_class_test[cls_name] = {
            "count": int(np.sum(m)),
            "mean_forged_score": round(float(np.mean(p_sub)), 4),
            "acc_at_0_50": round(float(np.mean((p_sub >= 0.50).astype(int) == cls_val)), 4),
            "acc_at_val_tau_eer": round(float(np.mean((p_sub >= val_tau_eer).astype(int) == cls_val)), 4),
        }

    by_signer_test = []
    for wid in sorted({r["signer_id"] for r in test_rows}):
        idxs = [i for i, r in enumerate(test_rows) if r["signer_id"] == wid]
        sp_p = test_probs[idxs]
        sp_y = test_labels[idxs]
        preds_t = (sp_p >= val_tau_eer).astype(int)
        fp = int(np.sum((sp_y == 0) & (preds_t == 1)))
        fn = int(np.sum((sp_y == 1) & (preds_t == 0)))
        by_signer_test.append(
            {
                "signer_id": wid,
                "count": len(idxs),
                "roc_auc": round(float(roc_auc_score(sp_y, sp_p)), 4),
                "acc_at_0_50": round(float(np.mean((sp_p >= 0.50).astype(int) == sp_y)), 4),
                "acc_at_val_tau_eer": round(float(np.mean(preds_t == sp_y)), 4),
                "fp_genuine_as_forged": fp,
                "fn_forged_as_genuine": fn,
            }
        )
    by_signer_test.sort(key=lambda x: x["acc_at_val_tau_eer"])

    # Quality condition breakdown on raw test images
    warn_code_counts = Counter(w for wl in test_warnings for w in wl)
    clean_mask = np.array([len(wl) == 0 for wl in test_warnings], dtype=bool)
    warn_mask = ~clean_mask
    quality_test_breakdown = {
        "raw_warning_trigger_counts": dict(warn_code_counts),
        "clean_no_warnings": {
            "count": int(np.sum(clean_mask)),
            "acc_at_val_tau_eer": round(float(np.mean(((test_probs[clean_mask] >= val_tau_eer).astype(int)) == test_labels[clean_mask])), 4) if np.any(clean_mask) else None,
            "roc_auc": round(float(roc_auc_score(test_labels[clean_mask], test_probs[clean_mask])), 4) if len(np.unique(test_labels[clean_mask])) == 2 else None,
        },
        "has_warnings": {
            "count": int(np.sum(warn_mask)),
            "acc_at_val_tau_eer": round(float(np.mean(((test_probs[warn_mask] >= val_tau_eer).astype(int)) == test_labels[warn_mask])), 4) if np.any(warn_mask) else None,
            "roc_auc": round(float(roc_auc_score(test_labels[warn_mask], test_probs[warn_mask])), 4) if np.any(warn_mask) and len(np.unique(test_labels[warn_mask])) == 2 else None,
        },
    }

    # Failure examples on test
    fp_idxs = np.where((test_labels == 0) & (test_probs >= val_tau_eer))[0]
    fn_idxs = np.where((test_labels == 1) & (test_probs < val_tau_eer))[0]
    fp_top = fp_idxs[np.argsort(-test_probs[fp_idxs])][:8]
    fn_top = fn_idxs[np.argsort(test_probs[fn_idxs])][:8]
    failure_examples = {
        "worst_false_positives_genuine_flagged_forged": [
            {
                "sample_id": test_rows[i]["sample_id"],
                "signer_id": test_rows[i]["signer_id"],
                "raw_file": test_rows[i]["raw_file"],
                "forged_score": round(float(test_probs[i]), 4),
            }
            for i in fp_top
        ],
        "worst_false_negatives_forged_missed_as_genuine": [
            {
                "sample_id": test_rows[i]["sample_id"],
                "signer_id": test_rows[i]["signer_id"],
                "raw_file": test_rows[i]["raw_file"],
                "forged_score": round(float(test_probs[i]), 4),
            }
            for i in fn_top
        ],
    }

    # Raw distortion robustness on test (576 x 5 distortions)
    distortions = {}
    for dname in (
        "blur_gaussian_r1_5",
        "resize_half_roundtrip",
        "jpeg_q45",
        "lighting_uneven",
        "phone_photo_composite",
    ):
        print(f"Evaluating test distortion={dname}...", flush=True)
        dp, dy, dws = predict_rows(model, test_rows, device, temperature, distortion=dname)
        dw_cnts = np.array([len(x) for x in dws], dtype=int)
        distortions[dname] = summarize_metrics(dp, dy, val_tau_eer, margin, dw_cnts)

    sha_after = sha256_file(ckpt_path)
    assert sha_before == sha_after, "Checkpoint hash changed during evaluation!"

    # Save per-image CSV
    csv_path = CKPT_DIR / "single_signature_per_image_eval.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_image_records[0].keys()))
        writer.writeheader()
        writer.writerows(per_image_records)

    # Check if calibration on test justifies displaying probabilities vs uncalibrated scores
    test_ece = split_summaries["test"]["ece"]
    test_auc = split_summaries["test"]["roc_auc"]
    report = {
        "checkpoint": str(ckpt_path.relative_to(ROOT)),
        "checkpoint_sha256_verified": sha_before,
        "temperature_from_val": round(temperature, 4),
        "val_operating_threshold_eer": round(val_tau_eer, 4),
        "tri_state_margin": margin,
        "calibration_assessment": {
            "val_ece": split_summaries["val"]["ece"],
            "test_ece": test_ece,
            "test_brier": split_summaries["test"]["brier"],
            "test_roc_auc": test_auc,
            "probabilities_justified": bool(test_ece <= 0.12 and (test_auc or 0.0) >= 0.75),
        },
        "splits_summary": split_summaries,
        "test_by_class": by_class_test,
        "test_by_signer_12": by_signer_test,
        "test_by_quality": quality_test_breakdown,
        "test_failure_examples": failure_examples,
        "test_distortions_576x5": distortions,
        "per_image_csv": str(csv_path.relative_to(ROOT)),
        "total_eval_seconds": round(time.time() - t0, 1),
    }
    rep_path = CKPT_DIR / "single_signature_eval_report.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {rep_path} and {csv_path} in {report['total_eval_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
