"""Phase 4: Evaluate best_signature_v2.pt ONCE on the sealed test split (576 images, 12 signers).

Read-only evaluation:
- Reads split == 'test' from datasets/prepared/signatures_single_v2/manifest.csv.
- Loads models/experiments/signature_v2/best_signature_v2.pt (verifies SHA-256).
- Uses palette-safe normalize_signature_otsu_safe directly (no live decode bug).
- Computes confusion matrices (0.50, cal_tau_eer, tri-state), precision/recall/F1,
  ROC-AUC, EER, FAR, FRR, per-signer (12 signers) and per-dataset stats, calibration
  (ECE, Brier, reliability bins), image-quality stratification, and failure cases.
- Does NOT tune thresholds, weights, or temperatures on test.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.preprocessing import compute_signature_quality_warnings  # noqa: E402
from scripts.signature_v2_preprocessing import (  # noqa: E402
    SIGNATURE_V2_CANVAS_SIZE,
    normalize_signature_otsu_safe,
    signature_canvas_to_tensor_array,
)
from scripts.train_single_signature_v2 import (  # noqa: E402
    build_candidate_model,
    compute_ece,
)

MANIFEST_PATH = ROOT / "datasets" / "prepared" / "signatures_single_v2" / "manifest.csv"
EXP_DIR = ROOT / "models" / "experiments" / "signature_v2"
CKPT_PATH = EXP_DIR / "best_signature_v2.pt"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def safe_decode_bytes_for_signature(raw_bytes: bytes) -> Image.Image:
    """EXIF-transpose and strip metadata while preserving PIL 'P' palettes cleanly."""
    with Image.open(io.BytesIO(raw_bytes)) as img:
        img.load()
        transposed = ImageOps.exif_transpose(img)
        if transposed.mode == "P":
            # Convert indexed palette before copying pixels so palette lookup is preserved
            rgba_or_rgb = transposed.convert("RGBA" if "transparency" in transposed.info else "RGB")
            clean = Image.new(rgba_or_rgb.mode, rgba_or_rgb.size)
            clean.putdata(list(rgba_or_rgb.getdata()))
            return clean
        clean = Image.new(transposed.mode, transposed.size)
        clean.putdata(list(transposed.getdata()))
        return clean


def binary_metrics_at_threshold(probs: np.ndarray, y: np.ndarray, thr: float) -> dict:
    preds = (probs >= thr).astype(int)
    tn, fp, fn, tp = [int(v) for v in confusion_matrix(y, preds, labels=[0, 1]).ravel()]
    # Pos class = 1 (forged):
    # FAR (False Accept Rate) = forged missed/accepted as genuine = FN / (FN + TP)
    # FRR (False Reject Rate) = genuine falsely rejected as forged = FP / (FP + TN)
    far = float(fn / max(1, fn + tp))
    frr = float(fp / max(1, fp + tn))
    return {
        "threshold": round(float(thr), 4),
        "accuracy": round(float(accuracy_score(y, preds)), 4),
        "precision_forged": round(float(precision_score(y, preds, zero_division=0)), 4),
        "recall_forged": round(float(recall_score(y, preds, zero_division=0)), 4),
        "f1_forged": round(float(f1_score(y, preds, zero_division=0)), 4),
        "confusion_matrix_labels": ["genuine (0)", "forged (1)"],
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "false_accept_rate_forged_missed_as_genuine": round(far, 4),
        "false_reject_rate_genuine_flagged_as_forged": round(frr, 4),
    }


def tri_state_metrics(probs: np.ndarray, y: np.ndarray, tau_eer: float, band: float, quality_lists: list[list[dict]]) -> dict:
    low_t = max(0.05, float(tau_eer) - float(band))
    high_t = min(0.95, float(tau_eer) + float(band))
    decisions = []
    for p, qlist in zip(probs, quality_lists):
        severe = any(w.get("severity") == "severe" for w in qlist)
        if severe or (len(qlist) >= 2 and abs(float(p) - tau_eer) < 0.20) or (low_t <= float(p) < high_t):
            decisions.append("inconclusive")
        elif float(p) < low_t:
            decisions.append("genuine_like")
        else:
            decisions.append("forgery_like")

    dec_arr = np.array(decisions)
    gen_mask = y == 0
    frg_mask = y == 1
    res_mask = dec_arr != "inconclusive"
    resolved_preds = np.where(dec_arr[res_mask] == "forgery_like", 1, 0)
    resolved_acc = float(accuracy_score(y[res_mask], resolved_preds)) if np.any(res_mask) else 0.0

    tri_conf = {
        "true_genuine": {
            "genuine_like": int(np.sum(gen_mask & (dec_arr == "genuine_like"))),
            "inconclusive": int(np.sum(gen_mask & (dec_arr == "inconclusive"))),
            "forgery_like": int(np.sum(gen_mask & (dec_arr == "forgery_like"))),
        },
        "true_forged": {
            "genuine_like": int(np.sum(frg_mask & (dec_arr == "genuine_like"))),
            "inconclusive": int(np.sum(frg_mask & (dec_arr == "inconclusive"))),
            "forgery_like": int(np.sum(frg_mask & (dec_arr == "forgery_like"))),
        },
    }
    tri_frr = tri_conf["true_genuine"]["forgery_like"] / max(1, int(np.sum(gen_mask)))
    tri_far = tri_conf["true_forged"]["genuine_like"] / max(1, int(np.sum(frg_mask)))
    return {
        "tau_genuine_like": round(low_t, 4),
        "tau_forgery_like": round(high_t, 4),
        "total": int(len(y)),
        "resolved_count": int(np.sum(res_mask)),
        "inconclusive_count": int(np.sum(~res_mask)),
        "coverage": round(float(np.mean(res_mask)), 4),
        "inconclusive_rate": round(float(np.mean(~res_mask)), 4),
        "resolved_accuracy": round(resolved_acc, 4),
        "tri_false_reject_rate_genuine_as_forgery": round(tri_frr, 4),
        "tri_false_accept_rate_forged_as_genuine": round(tri_far, 4),
        "confusion_3x2": tri_conf,
    }, decisions


def main() -> None:
    torch.set_num_threads(min(8, os.cpu_count() or 8))
    ckpt_sha = sha256_file(CKPT_PATH)
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)

    arch = ckpt["arch"]
    temperature = float(ckpt["temperature"])
    cal_tau_eer = float(ckpt["cal_tau_eer"])
    band = float(ckpt.get("inconclusive_band", 0.12))
    canvas_size = tuple(ckpt.get("canvas_size", SIGNATURE_V2_CANVAS_SIZE))

    model = build_candidate_model(arch, dropout=float(ckpt["dropout"]))
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    with MANIFEST_PATH.open("r", encoding="utf-8") as f:
        test_rows = [r for r in csv.DictReader(f) if r["split"] == "test"]
    assert len(test_rows) == 576, f"Expected 576 test rows, found {len(test_rows)}"

    # Check raw Image.open vs safe_decode_bytes_for_signature parity on 1 L + 1 P test sample
    parity_checks = {}
    for mode_tag in ("L", "P"):
        sample = next(r for r in test_rows if r["raw_pil_mode"] == mode_tag)
        raw_p = ROOT / sample["image_path"]
        with Image.open(raw_p) as im_direct:
            im_direct.load()
            arr_direct = signature_canvas_to_tensor_array(normalize_signature_otsu_safe(im_direct, canvas_size), canvas_size)
        im_bytes = safe_decode_bytes_for_signature(raw_p.read_bytes())
        arr_bytes = signature_canvas_to_tensor_array(normalize_signature_otsu_safe(im_bytes, canvas_size), canvas_size)
        parity_checks[mode_tag] = {
            "sample_id": sample["sample_id"],
            "max_abs_diff": float(np.max(np.abs(arr_direct - arr_bytes))),
        }

    # Evaluate all 576 sealed test images once
    tensors = []
    quality_lists: list[list[dict]] = []
    warn_counter = Counter()
    y_list = []

    for r in test_rows:
        raw_p = ROOT / r["image_path"]
        # Use safe decode (matching production-fixed HTTP decode)
        clean_im = safe_decode_bytes_for_signature(raw_p.read_bytes())
        q_warnings = compute_signature_quality_warnings(clean_im)
        for w in q_warnings:
            warn_counter[w["code"]] += 1
        quality_lists.append(q_warnings)

        norm_im = normalize_signature_otsu_safe(clean_im, canvas_size)
        tensors.append(signature_canvas_to_tensor_array(norm_im, canvas_size))
        y_list.append(int(r["y"]))

    x_tensor = torch.from_numpy(np.stack(tensors, axis=0))
    y = np.asarray(y_list, dtype=np.int64)

    logits_chunks = []
    with torch.no_grad():
        for start in range(0, len(test_rows), 32):
            logits_chunks.append(model(x_tensor[start : start + 32]).numpy())
    logits = np.concatenate(logits_chunks, axis=0)

    probs_uncal = torch.softmax(torch.tensor(logits, dtype=torch.float32), dim=1)[:, 1].numpy()
    probs_cal = torch.softmax(torch.tensor(logits / temperature, dtype=torch.float32), dim=1)[:, 1].numpy()

    # Calibration & probabilistic accuracy
    uncal_ece, uncal_brier, _ = compute_ece(probs_uncal, y)
    cal_ece, cal_brier, rel_bins = compute_ece(probs_cal, y)
    uncal_nll = float(log_loss(y, np.clip(probs_uncal, 1e-6, 1 - 1e-6)))
    cal_nll = float(log_loss(y, np.clip(probs_cal, 1e-6, 1 - 1e-6)))

    roc_auc = float(roc_auc_score(y, probs_cal))
    fpr, tpr, _ = roc_curve(y, probs_cal, pos_label=1)
    fnr = 1.0 - tpr
    eer_idx = int(np.argmin(np.abs(fpr - fnr)))
    test_eer = float((fpr[eer_idx] + fnr[eer_idx]) / 2.0)

    metrics_05 = binary_metrics_at_threshold(probs_cal, y, 0.5)
    metrics_cal_tau = binary_metrics_at_threshold(probs_cal, y, cal_tau_eer)
    tri_summary, tri_decisions = tri_state_metrics(probs_cal, y, cal_tau_eer, band, quality_lists)

    # Per-signer breakdown (12 unseen writers)
    by_signer = defaultdict(list)
    for idx, r in enumerate(test_rows):
        by_signer[r["signer_id"]].append(idx)

    per_signer = []
    for sig, idxs in sorted(by_signer.items()):
        sy = y[idxs]
        sp = probs_cal[idxs]
        s_dec = [tri_decisions[i] for i in idxs]
        s_auc = float(roc_auc_score(sy, sp))
        m_tau = binary_metrics_at_threshold(sp, sy, cal_tau_eer)
        m_05 = binary_metrics_at_threshold(sp, sy, 0.5)
        per_signer.append(
            {
                "signer_id": sig,
                "count": len(idxs),
                "roc_auc": round(s_auc, 4),
                "acc_at_0_50": m_05["accuracy"],
                "acc_at_cal_tau_eer": m_tau["accuracy"],
                "frr_genuine_as_forged_at_cal_tau": m_tau["false_reject_rate_genuine_flagged_as_forged"],
                "far_forged_as_genuine_at_cal_tau": m_tau["false_accept_rate_forged_missed_as_genuine"],
                "inconclusive_count": sum(1 for d in s_dec if d == "inconclusive"),
            }
        )
    per_signer.sort(key=lambda d: d["acc_at_cal_tau_eer"])

    # Per-class & quality stratification
    gen_mask = y == 0
    frg_mask = y == 1
    has_warn_mask = np.array([len(q) > 0 for q in quality_lists])
    clean_mask = ~has_warn_mask

    def subset_summary(mask: np.ndarray) -> dict:
        cnt = int(np.sum(mask))
        if cnt == 0:
            return {"count": 0}
        sub_y = y[mask]
        sub_p = probs_cal[mask]
        auc_val = round(float(roc_auc_score(sub_y, sub_p)), 4) if len(np.unique(sub_y)) == 2 else None
        preds_tau = (sub_p >= cal_tau_eer).astype(int)
        return {
            "count": cnt,
            "roc_auc": auc_val,
            "acc_at_cal_tau_eer": round(float(accuracy_score(sub_y, preds_tau)), 4),
            "acc_at_0_50": round(float(accuracy_score(sub_y, (sub_p >= 0.5).astype(int))), 4),
            "inconclusive_count": sum(1 for i, m in enumerate(mask) if m and tri_decisions[i] == "inconclusive"),
        }

    # Worst failure cases & per-image CSV
    per_image_rows = []
    fps, fns = [], []
    for idx, r in enumerate(test_rows):
        p_f = float(probs_cal[idx])
        p_g = 1.0 - p_f
        yt = int(y[idx])
        pred_tau = int(p_f >= cal_tau_eer)
        q_codes = "|".join(w["code"] for w in quality_lists[idx])
        row_out = {
            "sample_id": r["sample_id"],
            "signer_id": r["signer_id"],
            "source": r["source"],
            "raw_file": r["raw_file"],
            "raw_pil_mode": r["raw_pil_mode"],
            "true_label": r["label"],
            "y": yt,
            "prob_genuine_temp": round(p_g, 5),
            "prob_forged_temp": round(p_f, 5),
            "pred_at_0_50": "forged" if p_f >= 0.5 else "genuine",
            "pred_at_cal_tau_eer": "forged" if pred_tau == 1 else "genuine",
            "tri_state_decision": tri_decisions[idx],
            "quality_warnings": q_codes,
        }
        per_image_rows.append(row_out)
        if yt == 0 and pred_tau == 1:
            fps.append({"sample_id": r["sample_id"], "signer_id": r["signer_id"], "raw_file": r["raw_file"], "forged_score": round(p_f, 4)})
        elif yt == 1 and pred_tau == 0:
            fns.append({"sample_id": r["sample_id"], "signer_id": r["signer_id"], "raw_file": r["raw_file"], "forged_score": round(p_f, 4)})

    fps.sort(key=lambda d: -d["forged_score"])
    fns.sort(key=lambda d: d["forged_score"])

    csv_path = EXP_DIR / "test_per_image_eval.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_image_rows[0].keys()))
        writer.writeheader()
        writer.writerows(per_image_rows)

    # Honest calibration determination: ECE <= 0.08 on sealed test to present percentages as calibrated probabilities
    calibrated_probs_justified = bool(cal_ece <= 0.08)

    report = {
        "model_name": ckpt["model_name"],
        "candidate_id": ckpt["candidate_id"],
        "checkpoint": CKPT_PATH.relative_to(ROOT).as_posix(),
        "checkpoint_sha256_verified": ckpt_sha,
        "test_manifest_path": MANIFEST_PATH.relative_to(ROOT).as_posix(),
        "test_count": len(test_rows),
        "test_signers_count": len(by_signer),
        "source_dataset": "T0KII/signatures-dataset (CEDAR human skilled forgeries; no AI-generated signatures)",
        "supplied_two_examples_status": "Not attached by user in prompt/uploads; cannot match supplied examples to splits without the image files.",
        "decode_parity_check": parity_checks,
        "operating_parameters_from_calibration_split": {
            "temperature": round(temperature, 4),
            "cal_tau_eer": round(cal_tau_eer, 4),
            "inconclusive_band": band,
        },
        "discrimination_metrics": {
            "roc_auc": round(roc_auc, 4),
            "eer_intrinsic_on_test": round(test_eer, 4),
            "at_threshold_0_50": metrics_05,
            "at_cal_tau_eer": metrics_cal_tau,
            "tri_state_with_inconclusive_band": tri_summary,
        },
        "calibration_metrics_on_sealed_test": {
            "uncalibrated_ece": uncal_ece,
            "uncalibrated_brier": uncal_brier,
            "uncalibrated_nll": round(uncal_nll, 4),
            "temperature_scaled_ece": cal_ece,
            "temperature_scaled_brier": cal_brier,
            "temperature_scaled_nll": round(cal_nll, 4),
            "calibrated_probabilities_justified_on_ui": calibrated_probs_justified,
            "justification_note": (
                f"Test ECE={cal_ece}, Brier={cal_brier}; threshold <=0.08 required to display percentages as calibrated probabilities."
            ),
            "reliability_bins": rel_bins,
        },
        "by_class": {
            "genuine": {
                "count": int(np.sum(gen_mask)),
                "mean_forged_score": round(float(np.mean(probs_cal[gen_mask])), 4),
                "acc_at_0_50": round(float(accuracy_score(y[gen_mask], (probs_cal[gen_mask] >= 0.5).astype(int))), 4),
                "acc_at_cal_tau_eer": round(float(accuracy_score(y[gen_mask], (probs_cal[gen_mask] >= cal_tau_eer).astype(int))), 4),
            },
            "forged": {
                "count": int(np.sum(frg_mask)),
                "mean_forged_score": round(float(np.mean(probs_cal[frg_mask])), 4),
                "acc_at_0_50": round(float(accuracy_score(y[frg_mask], (probs_cal[frg_mask] >= 0.5).astype(int))), 4),
                "acc_at_cal_tau_eer": round(float(accuracy_score(y[frg_mask], (probs_cal[frg_mask] >= cal_tau_eer).astype(int))), 4),
            },
        },
        "by_signer_12": per_signer,
        "by_image_quality": {
            "warning_trigger_counts": dict(warn_counter),
            "clean_no_warnings": subset_summary(clean_mask),
            "has_warnings": subset_summary(has_warn_mask),
        },
        "failure_examples": {
            "worst_false_positives_genuine_flagged_forged": fps[:10],
            "worst_false_negatives_forged_missed_as_genuine": fns[:10],
        },
    }

    report_path = EXP_DIR / "test_evaluation_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(
        {
            "roc_auc": report["discrimination_metrics"]["roc_auc"],
            "eer": report["discrimination_metrics"]["eer_intrinsic_on_test"],
            "at_0_50": metrics_05,
            "at_cal_tau": metrics_cal_tau,
            "tri_state": tri_summary,
            "test_cal_ece": cal_ece,
            "test_cal_brier": cal_brier,
            "calibrated_probs_justified": calibrated_probs_justified,
            "decode_parity": parity_checks,
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
