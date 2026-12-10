"""Phase 7: Unbiased evaluation of frozen Handwriting & Signature checkpoints.

- Uses ONLY frozen Phase 6 checkpoints and validation-calibrated thresholds/temp.
- Never modifies or retrains checkpoints, and never tunes thresholds on test splits.
- Runs full held-out handwriting (5,830 test + 5,830 unseen penpal/IAM + 3,000 distortion checks)
  and signature benchmarks (576 T0KII unseen-writer pairs, 3-ref multi-ref eval, 504 SigDetect
  secondary image-disjoint check, and 5 signature distortion suites).
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import platform
import random
import sys
import time
from collections import defaultdict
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
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.architectures import SiameseSignatureCNN, build_convnext_handwriting  # noqa: E402
from backend.app.inference import ModelRegistry  # noqa: E402
from backend.app.preprocessing import (  # noqa: E402
    HANDWRITING_CANVAS_H,
    HANDWRITING_CANVAS_W,
    SIGNATURE_CANVAS_SIZE,
    SIGNATURE_MODEL_SIZE,
    compute_handwriting_quality_warnings,
    extract_handwriting_tile_arrays,
    handwriting_normalized_to_tensor_array,
    normalize_handwriting_image,
    normalize_signature_image,
    signature_normalized_to_tensor_array,
)

PREP_HW = ROOT / "datasets" / "prepared" / "handwriting"
PREP_SIG = ROOT / "datasets" / "prepared" / "signatures"
CKPT_DIR = ROOT / "models" / "checkpoints"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def apply_distortion(img: Image.Image, kind: str, seed_idx: int) -> Image.Image:
    """Apply realistic pre-upload distortion before running inference preprocessing."""
    if kind == "clean":
        return img
    gray = img.convert("L")
    w, h = gray.size

    if kind == "blur_gaussian_r1_5":
        return gray.filter(ImageFilter.GaussianBlur(radius=1.5))

    if kind == "resize_half_roundtrip":
        dw = max(16, w // 2)
        dh = max(16, h // 2)
        small = gray.resize((dw, dh), Image.Resampling.BILINEAR)
        return small.resize((w, h), Image.Resampling.BICUBIC)

    if kind == "jpeg_q45":
        buf = io.BytesIO()
        gray.save(buf, format="JPEG", quality=45)
        buf.seek(0)
        with Image.open(buf) as decoded:
            decoded.load()
            return decoded.copy()

    if kind == "lighting_uneven":
        arr = np.asarray(gray, dtype=np.float32)
        xs = np.linspace(0.58, 1.08, w, dtype=np.float32)[None, :]
        ys = np.linspace(0.85, 1.05, h, dtype=np.float32)[:, None]
        if seed_idx % 2 == 1:
            xs = xs[:, ::-1]
        lit = np.clip(arr * (0.75 * xs + 0.25 * ys) + 12.0, 0, 255).astype(np.uint8)
        return Image.fromarray(lit, mode="L")

    if kind == "phone_photo_composite":
        # Mild perspective shear + uneven illumination + slight blur + JPEG q=65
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
        with Image.open(buf) as decoded:
            decoded.load()
            return decoded.copy()

    raise ValueError(f"Unknown distortion kind: {kind}")


class EvalHandwritingDataset(Dataset):
    def __init__(self, rows: list[dict], distortion: str = "clean") -> None:
        self.rows = rows
        self.distortion = distortion

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        row = self.rows[idx]
        with Image.open(PREP_HW / row["rel_path"]) as im:
            im.load()
            if self.distortion != "clean":
                distorted = apply_distortion(im, self.distortion, idx)
                norm_img = normalize_handwriting_image(
                    distorted, target_height=HANDWRITING_CANVAS_H
                )
            else:
                norm_img = im.convert("L")
            arr = handwriting_normalized_to_tensor_array(
                norm_img, target_h=HANDWRITING_CANVAS_H, target_w=HANDWRITING_CANVAS_W
            )
        label = 0 if row["label"] == "human" else 1
        return torch.from_numpy(arr), label


@torch.no_grad()
def run_hw_batches(
    model: torch.nn.Module,
    rows: list[dict],
    device: torch.device,
    temperature: float,
    distortion: str = "clean",
    batch_size: int = 64,
    cache_tag: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if not rows:
        return np.array([], dtype=np.float32), np.array([], dtype=int)

    cache_file = (CKPT_DIR / f"phase9_npz_{cache_tag}.npz") if cache_tag else None
    probs_done: list[np.ndarray] = []
    labels_done: list[np.ndarray] = []
    start_idx = 0

    if cache_file and cache_file.exists():
        loaded = np.load(cache_file)
        cached_p = loaded["probs"]
        cached_y = loaded["labels"]
        if len(cached_p) == len(rows):
            print(f"  [{cache_tag}] loaded complete cache ({len(rows)}/{len(rows)})", flush=True)
            return cached_p, cached_y
        if 0 < len(cached_p) < len(rows):
            probs_done.append(cached_p)
            labels_done.append(cached_y)
            start_idx = len(cached_p)
            print(f"  [{cache_tag}] resuming from {start_idx}/{len(rows)}", flush=True)

    for chunk_start in range(start_idx, len(rows), batch_size):
        chunk_rows = rows[chunk_start : chunk_start + batch_size]
        tile_tensors: list[np.ndarray] = []
        tile_owners: list[int] = []
        chunk_labels: list[int] = []
        for local_i, r in enumerate(chunk_rows):
            global_idx = chunk_start + local_i
            with Image.open(PREP_HW / r["rel_path"]) as im:
                im.load()
                if distortion != "clean":
                    distorted = apply_distortion(im, distortion, global_idx)
                    norm_img = normalize_handwriting_image(
                        distorted, target_height=HANDWRITING_CANVAS_H
                    )
                else:
                    norm_img = im.convert("L")
                tiles = extract_handwriting_tile_arrays(
                    norm_img,
                    target_h=HANDWRITING_CANVAS_H,
                    target_w=HANDWRITING_CANVAS_W,
                    max_tiles=6,
                )
            for t in tiles:
                tile_tensors.append(t)
                tile_owners.append(local_i)
            chunk_labels.append(0 if r["label"] == "human" else 1)

        logits_acc = torch.zeros((len(chunk_rows), 2), dtype=torch.float32)
        counts = [0] * len(chunk_rows)
        for t_s in range(0, len(tile_tensors), batch_size):
            x = torch.from_numpy(np.stack(tile_tensors[t_s : t_s + batch_size])).to(device)
            out = model(x).cpu()
            for pos, owner in enumerate(tile_owners[t_s : t_s + batch_size]):
                logits_acc[owner] += out[pos]
                counts[owner] += 1
        for local_i, cnt in enumerate(counts):
            logits_acc[local_i] /= float(max(1, cnt))

        probs = torch.softmax(logits_acc / temperature, dim=1)[:, 1].numpy()
        probs_done.append(probs)
        labels_done.append(np.array(chunk_labels, dtype=int))
        processed = chunk_start + len(chunk_rows)
        if cache_file and ((chunk_start // batch_size) % 3 == 0 or processed == len(rows)):
            cur_p = np.concatenate(probs_done)
            cur_y = np.concatenate(labels_done)
            np.savez(cache_file, probs=cur_p, labels=cur_y)
            print(f"  [{cache_tag}] progress {processed}/{len(rows)}", flush=True)

    return np.concatenate(probs_done), np.concatenate(labels_done)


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
            pred_acc = float(np.mean((probs[mask] >= 0.5) == labels[mask]))
            mean_conf = float(np.mean(np.where(probs[mask] >= 0.5, probs[mask], 1.0 - probs[mask])))
            ece += (cnt / max(1, n)) * abs(pred_acc - mean_conf)
            rel_bins.append(
                {
                    "bin": f"[{lo:.1f}, {hi:.1f}{']' if i == n_bins - 1 else ')'}",
                    "count": cnt,
                    "mean_pred_prob_synthetic": round(mean_p, 4),
                    "empirical_synthetic_rate": round(emp_pos, 4),
                    "bin_accuracy": round(pred_acc, 4),
                }
            )
    brier = float(np.mean((probs - labels) ** 2)) if n > 0 else 0.0
    return round(float(ece), 4), round(brier, 4), rel_bins


def summarize_binary_hw(probs: np.ndarray, labels: np.ndarray) -> dict:
    preds = (probs >= 0.5).astype(int)
    cm = confusion_matrix(labels, preds, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]
    fpr = fp / max(1, fp + tn)
    fnr = fn / max(1, fn + tp)
    ece, brier, rel_bins = compute_ece_and_bins(probs, labels)

    # Abstain band matching API inference (|p - 0.5| < 0.12)
    uncertain = np.abs(probs - 0.5) < 0.12
    resolved = ~uncertain
    resolved_acc = float(np.mean(preds[resolved] == labels[resolved])) if np.any(resolved) else 0.0

    out = {
        "count": int(len(labels)),
        "accuracy": round(float(accuracy_score(labels, preds)), 4),
        "precision_synthetic": round(float(precision_score(labels, preds, zero_division=0)), 4),
        "recall_synthetic": round(float(recall_score(labels, preds, zero_division=0)), 4),
        "f1_synthetic": round(float(f1_score(labels, preds, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(labels, probs)), 4) if len(np.unique(labels)) == 2 else None,
        "confusion_matrix_labels": ["human (0)", "synthetic (1)"],
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "fpr_human_flagged_synthetic": round(fpr, 4),
        "fnr_synthetic_missed": round(fnr, 4),
        "ece": ece,
        "brier_score": brier,
        "uncertain_band_rate": round(float(np.mean(uncertain)), 4),
        "uncertain_band_resolved_accuracy": round(resolved_acc, 4),
        "reliability_bins": rel_bins,
    }
    return out


def _save_partial(name: str, data: dict) -> None:
    p = CKPT_DIR / f"phase9_partial_{name}.json"
    p.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _load_partial(name: str) -> dict | None:
    p = CKPT_DIR / f"phase9_partial_{name}.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return None


def evaluate_handwriting(hw_ckpt: Path, device: torch.device) -> dict:
    saved = torch.load(hw_ckpt, map_location=device, weights_only=True)
    temperature = float(saved["temperature"])
    model = build_convnext_handwriting(num_classes=2, use_imagenet_init=False)
    model.load_state_dict(saved["state_dict"])
    model.to(device).eval()

    rows_by_split: dict[str, list[dict]] = defaultdict(list)
    with (PREP_HW / "metadata.csv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows_by_split[r["split"]].append(r)

    test_rows = rows_by_split["test"]  # 2,915 human + 2,915 synth = 5,830
    penpal_rows = rows_by_split["unseen_source_test"]  # 3,000 penpal
    iam_test_rows = [r for r in test_rows if r["label"] == "human"]
    unseen_bal_rows = iam_test_rows + penpal_rows[: len(iam_test_rows)]  # 2,915 + 2,915 = 5,830

    cached_primary = _load_partial("hw_primary")
    if cached_primary is None:
        print(f"[Phase 7 HW] Running full writer-disjoint test ({len(test_rows)} lines)...", flush=True)
        t0 = time.time()
        test_probs, test_labels = run_hw_batches(
            model, test_rows, device, temperature, "clean", cache_tag="hw_test_5830"
        )
        test_sec = round(time.time() - t0, 1)
        test_summary = summarize_binary_hw(test_probs, test_labels)
        test_summary["eval_seconds"] = test_sec

        iam_mask = np.array([r["source_dataset"] == "Teklia/IAM-line" for r in test_rows])
        ohs_mask = ~iam_mask
        source_breakdown = {
            "Teklia/IAM-line_human_only": {
                "count": int(np.sum(iam_mask)),
                "specificity_true_human_rate": round(float(np.mean(test_probs[iam_mask] < 0.5)), 4),
                "fpr_misclassified_as_synthetic": round(float(np.mean(test_probs[iam_mask] >= 0.5)), 4),
                "mean_p_synthetic": round(float(np.mean(test_probs[iam_mask])), 4),
            },
            "to-be/OpenHand-Synth_synthetic_only": {
                "count": int(np.sum(ohs_mask)),
                "recall_true_synthetic_rate": round(float(np.mean(test_probs[ohs_mask] >= 0.5)), 4),
                "fnr_missed_as_human": round(float(np.mean(test_probs[ohs_mask] < 0.5)), 4),
                "mean_p_synthetic": round(float(np.mean(test_probs[ohs_mask])), 4),
            },
        }

        has_warn = []
        warn_codes_counts: dict[str, int] = defaultdict(int)
        for r in test_rows:
            with Image.open(PREP_HW / r["rel_path"]) as im:
                im.load()
                ws = compute_handwriting_quality_warnings(im)
            has_warn.append(len(ws) > 0)
            for w in ws:
                warn_codes_counts[w["code"]] += 1
        warn_mask = np.array(has_warn, dtype=bool)
        clean_mask = ~warn_mask
        quality_breakdown = {
            "warning_trigger_counts": dict(warn_codes_counts),
            "clean_subset": summarize_binary_hw(test_probs[clean_mask], test_labels[clean_mask]) if np.any(clean_mask) else None,
            "quality_warning_subset": summarize_binary_hw(test_probs[warn_mask], test_labels[warn_mask]) if np.any(warn_mask) else None,
        }

        fp_idxs = np.where((test_labels == 0) & (test_probs >= 0.5))[0]
        fn_idxs = np.where((test_labels == 1) & (test_probs < 0.5))[0]
        fp_sorted = fp_idxs[np.argsort(-test_probs[fp_idxs])][:5]
        fn_sorted = fn_idxs[np.argsort(test_probs[fn_idxs])][:5]
        failures_test = {
            "false_positives_human_as_synthetic": [
                {
                    "sample_id": test_rows[i]["sample_id"],
                    "source_dataset": test_rows[i]["source_dataset"],
                    "writer_id": test_rows[i]["writer_id"],
                    "p_synthetic": round(float(test_probs[i]), 4),
                }
                for i in fp_sorted
            ],
            "false_negatives_synthetic_as_human": [
                {
                    "sample_id": test_rows[i]["sample_id"],
                    "source_dataset": test_rows[i]["source_dataset"],
                    "writer_id": test_rows[i]["writer_id"],
                    "p_synthetic": round(float(test_probs[i]), 4),
                }
                for i in fn_sorted
            ],
        }
        cached_primary = {
            "primary_writer_disjoint_test_5830": test_summary,
            "source_breakdown_on_test": source_breakdown,
            "quality_breakdown_on_test": quality_breakdown,
            "failure_examples_on_test": failures_test,
        }
        _save_partial("hw_primary", cached_primary)
        print(f"[Phase 7 HW] Saved hw_primary in {test_sec}s", flush=True)
    else:
        print("[Phase 7 HW] Loaded cached hw_primary", flush=True)

    test_summary = cached_primary["primary_writer_disjoint_test_5830"]
    source_breakdown = cached_primary["source_breakdown_on_test"]
    quality_breakdown = cached_primary["quality_breakdown_on_test"]
    failures_test = cached_primary["failure_examples_on_test"]

    unseen_summary = _load_partial("hw_unseen")
    if unseen_summary is None:
        print(f"[Phase 7 HW] Running full unseen-source penpal test ({len(unseen_bal_rows)} balanced + 3,000 penpal-only)...", flush=True)
        t1 = time.time()
        unseen_probs, unseen_labels = run_hw_batches(
            model, unseen_bal_rows, device, temperature, "clean", cache_tag="hw_unseen_5830"
        )
        extra_penpal_rows = penpal_rows[len(iam_test_rows) :]
        extra_probs, _ = run_hw_batches(
            model, extra_penpal_rows, device, temperature, "clean", cache_tag="hw_penpal_extra"
        )
        all_penpal_probs = np.concatenate([unseen_probs[len(iam_test_rows) :], extra_probs])
        unseen_summary = summarize_binary_hw(unseen_probs, unseen_labels)
        unseen_summary["eval_seconds"] = round(time.time() - t1, 1)
        unseen_summary["penpal_all_3000_recall_synthetic"] = round(float(np.mean(all_penpal_probs >= 0.5)), 4)
        unseen_summary["penpal_all_3000_fnr_missed"] = round(float(np.mean(all_penpal_probs < 0.5)), 4)
        unseen_summary["penpal_all_3000_mean_p_synthetic"] = round(float(np.mean(all_penpal_probs)), 4)
        _save_partial("hw_unseen", unseen_summary)
        print(f"[Phase 7 HW] Saved hw_unseen in {unseen_summary['eval_seconds']}s", flush=True)
    else:
        print("[Phase 7 HW] Loaded cached hw_unseen", flush=True)

    # 3,000 distortion checks: 600 balanced test lines x 5 distortions
    rng = random.Random(42)
    ohs_test_rows = [r for r in test_rows if r["label"] == "synthetic"]
    iam_sub = list(iam_test_rows)
    ohs_sub = list(ohs_test_rows)
    rng.shuffle(iam_sub)
    rng.shuffle(ohs_sub)
    dist_rows = iam_sub[:300] + ohs_sub[:300]  # 600 lines

    distortion_results = _load_partial("hw_distortions") or {}
    if "clean_600_baseline" not in distortion_results:
        print("[Phase 7 HW] Running clean 600 baseline...", flush=True)
        clean_sub_probs, clean_sub_labels = run_hw_batches(
            model, dist_rows, device, temperature, "clean", cache_tag="hw_dist_clean"
        )
        distortion_results["clean_600_baseline"] = summarize_binary_hw(clean_sub_probs, clean_sub_labels)
        _save_partial("hw_distortions", distortion_results)

    for dist_name in (
        "blur_gaussian_r1_5",
        "resize_half_roundtrip",
        "jpeg_q45",
        "lighting_uneven",
        "phone_photo_composite",
    ):
        if dist_name in distortion_results:
            print(f"[Phase 7 HW] Loaded cached distortion: {dist_name}", flush=True)
            continue
        print(f"[Phase 7 HW] Running distortion: {dist_name} (600 lines)...", flush=True)
        t_d = time.time()
        dp, dl = run_hw_batches(
            model, dist_rows, device, temperature, dist_name, cache_tag=f"hw_dist_{dist_name}"
        )
        distortion_results[dist_name] = summarize_binary_hw(dp, dl)
        distortion_results[dist_name]["eval_seconds"] = round(time.time() - t_d, 1)
        _save_partial("hw_distortions", distortion_results)
        print(f"[Phase 7 HW] Saved distortion {dist_name} in {distortion_results[dist_name]['eval_seconds']}s", flush=True)

    return {
        "checkpoint": str(hw_ckpt.relative_to(ROOT)),
        "checkpoint_sha256": sha256_file(hw_ckpt),
        "calibrated_temperature_from_val": round(temperature, 4),
        "primary_writer_disjoint_test_5830": test_summary,
        "source_breakdown_on_test": source_breakdown,
        "quality_breakdown_on_test": quality_breakdown,
        "failure_examples_on_test": failures_test,
        "unseen_source_penpal_vs_iam_5830": unseen_summary,
        "robustness_distortions_600x5_equals_3000": distortion_results,
    }


def load_sig_pairs(csv_path: Path) -> list[dict]:
    with csv_path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


@torch.no_grad()
def run_sig_pairs(
    model: SiameseSignatureCNN,
    rows: list[dict],
    device: torch.device,
    query_distortion: str = "clean",
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    dists = []
    labels = []
    for i in range(0, len(rows), batch_size):
        batch = rows[i : i + batch_size]
        x_refs = []
        x_queries = []
        ys = []
        for j, r in enumerate(batch):
            with Image.open(PREP_SIG / r["ref_path"]) as rim:
                rim.load()
                x_refs.append(signature_normalized_to_tensor_array(rim, SIGNATURE_MODEL_SIZE))
            with Image.open(PREP_SIG / r["query_path"]) as qim:
                qim.load()
                if query_distortion != "clean":
                    dq = apply_distortion(qim, query_distortion, i + j)
                    q_norm = normalize_signature_image(dq, target_size=SIGNATURE_CANVAS_SIZE)
                else:
                    q_norm = qim
                x_queries.append(signature_normalized_to_tensor_array(q_norm, SIGNATURE_MODEL_SIZE))
            ys.append(int(r["is_forgery"]))
        xr = torch.from_numpy(np.stack(x_refs)).to(device)
        xq = torch.from_numpy(np.stack(x_queries)).to(device)
        _, _, d = model(xr, xq)
        dists.append(d.cpu().numpy())
        labels.append(np.array(ys, dtype=int))
    return np.concatenate(dists), np.concatenate(labels)


def summarize_sig(dists: np.ndarray, labels: np.ndarray, tau_g: float, tau_eer: float, tau_f: float) -> dict:
    # labels: 0 = genuine, 1 = forgery
    roc_auc = float(roc_auc_score(labels, dists)) if len(np.unique(labels)) == 2 else None
    fpr, tpr, _ = roc_curve(labels, dists, pos_label=1)
    far_curve = 1.0 - tpr
    frr_curve = fpr
    eer = float((far_curve[int(np.argmin(np.abs(far_curve - frr_curve)))] + frr_curve[int(np.argmin(np.abs(far_curve - frr_curve)))]) / 2.0)

    # Binary predictions at validation-calibrated tau_eer (NOT tuned on test!)
    preds = (dists >= tau_eer).astype(int)
    cm = confusion_matrix(labels, preds, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]
    # Pos class = forgery (1)
    far_fnr = fn / max(1, fn + tp)  # Forgery mistakenly accepted as genuine
    frr_fpr = fp / max(1, fp + tn)  # Genuine mistakenly rejected as forgery

    # Tri-state breakdown at validation-calibrated (tau_g, tau_f)
    pred_gen = dists < tau_g
    pred_forg = dists >= tau_f
    pred_inc = (~pred_gen) & (~pred_forg)
    resolved = ~pred_inc

    tri_matrix = {
        "true_genuine": {
            "likely_genuine": int(np.sum(pred_gen & (labels == 0))),
            "inconclusive": int(np.sum(pred_inc & (labels == 0))),
            "possible_forgery": int(np.sum(pred_forg & (labels == 0))),
        },
        "true_forgery": {
            "likely_genuine": int(np.sum(pred_gen & (labels == 1))),
            "inconclusive": int(np.sum(pred_inc & (labels == 1))),
            "possible_forgery": int(np.sum(pred_forg & (labels == 1))),
        },
    }

    # Distance/similarity calibration bins (similarity = exp(-dist))
    sims = np.exp(-dists)
    bins = np.linspace(0.0, 1.0, 6)
    sim_bins = []
    for b_i in range(5):
        lo, hi = float(bins[b_i]), float(bins[b_i + 1])
        m = (sims >= lo) & (sims <= hi if b_i == 4 else sims < hi)
        if np.any(m):
            sim_bins.append(
                {
                    "similarity_bin": f"[{lo:.1f}, {hi:.1f}{']' if b_i == 4 else ')'}",
                    "count": int(np.sum(m)),
                    "mean_similarity": round(float(np.mean(sims[m])), 4),
                    "empirical_genuine_rate": round(float(np.mean(labels[m] == 0)), 4),
                }
            )

    return {
        "count": int(len(labels)),
        "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
        "eer_intrinsic_on_split": round(eer, 4),
        "binary_at_val_tau_eer": {
            "tau_eer_from_val": round(tau_eer, 4),
            "accuracy": round(float(accuracy_score(labels, preds)), 4),
            "precision_forgery": round(float(precision_score(labels, preds, zero_division=0)), 4),
            "recall_forgery": round(float(recall_score(labels, preds, zero_division=0)), 4),
            "f1_forgery": round(float(f1_score(labels, preds, zero_division=0)), 4),
            "confusion_matrix_labels": ["genuine (0)", "forgery (1)"],
            "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
            "far_fnr_forgery_accepted": round(far_fnr, 4),
            "frr_fpr_genuine_rejected": round(frr_fpr, 4),
        },
        "tri_state_at_val_thresholds": {
            "tau_genuine_from_val": round(tau_g, 4),
            "tau_forgery_from_val": round(tau_f, 4),
            "coverage": round(float(np.mean(resolved)), 4),
            "inconclusive_rate": round(float(np.mean(pred_inc)), 4),
            "resolved_accuracy": round(float(np.mean(pred_forg[resolved].astype(int) == labels[resolved])), 4) if np.any(resolved) else 0.0,
            "tri_state_far_forgery_as_genuine": round(float(np.mean(pred_gen[labels == 1])), 4) if np.any(labels == 1) else 0.0,
            "tri_state_frr_genuine_as_forgery": round(float(np.mean(pred_forg[labels == 0])), 4) if np.any(labels == 0) else 0.0,
            "confusion_3x2": tri_matrix,
        },
        "similarity_calibration_bins": sim_bins,
    }


@torch.no_grad()
def evaluate_t0kii_multi_reference(
    model: SiameseSignatureCNN,
    test_rows: list[dict],
    device: torch.device,
    tau_g: float,
    tau_eer: float,
    tau_f: float,
    num_refs: int = 3,
) -> dict:
    """Evaluate 1 query vs 3 genuine references per unseen T0KII test writer (matching UI flow)."""
    by_writer_gen: dict[str, list[str]] = defaultdict(list)
    by_writer_forg: dict[str, list[str]] = defaultdict(list)
    for r in test_rows:
        wid = r["writer_id"]
        if r["is_forgery"] == "0":
            if r["ref_path"] not in by_writer_gen[wid]:
                by_writer_gen[wid].append(r["ref_path"])
        else:
            if r["query_path"] not in by_writer_forg[wid]:
                by_writer_forg[wid].append(r["query_path"])

    # Compute embedding for every unique image once
    all_paths = sorted({p for lst in by_writer_gen.values() for p in lst} | {p for lst in by_writer_forg.values() for p in lst})
    embs: dict[str, torch.Tensor] = {}
    for p in all_paths:
        with Image.open(PREP_SIG / p) as im:
            im.load()
            arr = signature_normalized_to_tensor_array(im, SIGNATURE_MODEL_SIZE)
        t = torch.from_numpy(arr).unsqueeze(0).to(device)
        embs[p] = model.forward_one(t)

    mean_dists = []
    labels = []
    for wid in sorted(by_writer_gen.keys()):
        gens = by_writer_gen[wid]
        forgs = by_writer_forg[wid]
        # Each genuine image compared against 3 other genuine images from same writer
        for idx, q_path in enumerate(gens):
            refs = [gens[(idx + k) % len(gens)] for k in range(1, num_refs + 1)]
            d_list = [float(torch.nn.functional.pairwise_distance(embs[rp], embs[q_path], p=2).item()) for rp in refs]
            mean_dists.append(float(np.mean(d_list)))
            labels.append(0)
        # Each forgery compared against 3 genuine images from target writer
        fixed_refs = gens[:num_refs]
        for q_path in forgs:
            d_list = [float(torch.nn.functional.pairwise_distance(embs[rp], embs[q_path], p=2).item()) for rp in fixed_refs]
            mean_dists.append(float(np.mean(d_list)))
            labels.append(1)

    res = summarize_sig(np.array(mean_dists), np.array(labels), tau_g, tau_eer, tau_f)
    res["num_references_per_query"] = num_refs
    return res


def evaluate_signatures(sig_ckpt: Path, device: torch.device) -> dict:
    saved = torch.load(sig_ckpt, map_location=device, weights_only=True)
    model = SiameseSignatureCNN(embedding_dim=int(saved.get("embedding_dim", 128)))
    model.load_state_dict(saved["state_dict"])
    model.to(device).eval()

    tau_g = float(saved["tau_genuine"])
    tau_eer = float(saved["tau_eer"])
    tau_f = float(saved["tau_forgery"])

    t0kii_rows = load_sig_pairs(PREP_SIG / "pairs_t0kii_test.csv")
    sdf_rows = load_sig_pairs(PREP_SIG / "pairs_sigdetect_test.csv")

    print(f"[Phase 7 SIG] Evaluating T0KII 12 unseen writers ({len(t0kii_rows)} pairs)...", flush=True)
    t0 = time.time()
    t0kii_d, t0kii_y = run_sig_pairs(model, t0kii_rows, device, "clean")
    t0kii_1v1 = summarize_sig(t0kii_d, t0kii_y, tau_g, tau_eer, tau_f)
    t0kii_1v1["eval_seconds"] = round(time.time() - t0, 1)

    # Failure examples on T0KII
    fa_idx = np.where(t0kii_y == 1)[0]
    fr_idx = np.where(t0kii_y == 0)[0]
    fa_sorted = fa_idx[np.argsort(t0kii_d[fa_idx])][:5]
    fr_sorted = fr_idx[np.argsort(-t0kii_d[fr_idx])][:5]
    t0kii_failures = {
        "worst_false_accept_skilled_forgeries": [
            {
                "writer_id": t0kii_rows[i]["writer_id"],
                "ref_path": t0kii_rows[i]["ref_path"],
                "query_path": t0kii_rows[i]["query_path"],
                "distance": round(float(t0kii_d[i]), 4),
            }
            for i in fa_sorted
        ],
        "worst_false_reject_genuine_pairs": [
            {
                "writer_id": t0kii_rows[i]["writer_id"],
                "ref_path": t0kii_rows[i]["ref_path"],
                "query_path": t0kii_rows[i]["query_path"],
                "distance": round(float(t0kii_d[i]), 4),
            }
            for i in fr_sorted
        ],
    }

    print("[Phase 7 SIG] Evaluating T0KII 3-reference aggregation...", flush=True)
    t0kii_3ref = evaluate_t0kii_multi_reference(model, t0kii_rows, device, tau_g, tau_eer, tau_f, num_refs=3)

    print(f"[Phase 7 SIG] Evaluating SigDetectVerifyFlow secondary check ({len(sdf_rows)} pairs)...", flush=True)
    sdf_d, sdf_y = run_sig_pairs(model, sdf_rows, device, "clean")
    sdf_summary = summarize_sig(sdf_d, sdf_y, tau_g, tau_eer, tau_f)
    sdf_summary["provenance_caveat"] = (
        "Image-disjoint only (2 connected hash clusters, 44 unique images); "
        "source dataset lacks explicit signer IDs."
    )

    print("[Phase 7 SIG] Running 5 distortion suites on T0KII 576 pairs...", flush=True)
    dist_results = {}
    for dist_name in (
        "blur_gaussian_r1_5",
        "resize_half_roundtrip",
        "jpeg_q45",
        "lighting_uneven",
        "phone_photo_composite",
    ):
        dd, dy = run_sig_pairs(model, t0kii_rows, device, dist_name)
        dist_results[dist_name] = summarize_sig(dd, dy, tau_g, tau_eer, tau_f)

    t0kii_baseline = None
    base_json = CKPT_DIR / "t0kii_baseline_report.json"
    if base_json.exists():
        t0kii_baseline = json.loads(base_json.read_text(encoding="utf-8"))

    return {
        "checkpoint": str(sig_ckpt.relative_to(ROOT)),
        "checkpoint_sha256": sha256_file(sig_ckpt),
        "primary_t0kii_12_unseen_writers_1v1": t0kii_1v1,
        "primary_t0kii_12_unseen_writers_3ref": t0kii_3ref,
        "t0kii_failure_examples": t0kii_failures,
        "secondary_sigdetect_image_disjoint_check": sdf_summary,
        "experimental_t0kii_keras_baseline_on_sigdetect": t0kii_baseline,
        "robustness_distortions_t0kii_576": dist_results,
    }


def benchmark_single_request_latency() -> dict:
    """Measure end-to-end ModelRegistry inference latency (batch=1, incl. preprocessing)."""
    reg = ModelRegistry(ckpt_dir=CKPT_DIR)
    reg.load_models()

    hw_samples = []
    with (PREP_HW / "metadata.csv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["split"] == "test":
                hw_samples.append(PREP_HW / r["rel_path"])
                if len(hw_samples) >= 30:
                    break

    hw_times = []
    for p in hw_samples:
        with Image.open(p) as im:
            im.load()
            t0 = time.perf_counter()
            reg.predict_handwriting(im)
            hw_times.append((time.perf_counter() - t0) * 1000.0)

    sig_rows = load_sig_pairs(PREP_SIG / "pairs_t0kii_test.csv")[:30]
    sig_times = []
    for r in sig_rows:
        with Image.open(PREP_SIG / r["ref_path"]) as rim, Image.open(PREP_SIG / r["query_path"]) as qim:
            rim.load()
            qim.load()
            t0 = time.perf_counter()
            reg.compare_signatures([("ref_1", rim)], qim)
            sig_times.append((time.perf_counter() - t0) * 1000.0)

    return {
        "handwriting_single_request_ms": {
            "n": len(hw_times),
            "mean_ms": round(float(np.mean(hw_times)), 1),
            "p50_ms": round(float(np.percentile(hw_times, 50)), 1),
            "p95_ms": round(float(np.percentile(hw_times, 95)), 1),
        },
        "signature_1v1_request_ms": {
            "n": len(sig_times),
            "mean_ms": round(float(np.mean(sig_times)), 1),
            "p50_ms": round(float(np.percentile(sig_times, 50)), 1),
            "p95_ms": round(float(np.percentile(sig_times, 95)), 1),
        },
    }


def main() -> None:
    t_start = time.time()
    torch.set_num_threads(min(8, __import__("os").cpu_count() or 8))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hw_ckpt = CKPT_DIR / "convnext_handwriting.pt"
    sig_ckpt = CKPT_DIR / "siamese_signature.pt"

    hardware = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "device": str(device),
        "cpu_count": __import__("os").cpu_count(),
        "torch_num_threads": torch.get_num_threads(),
    }

    sig_report = _load_partial("signatures")
    if sig_report is None:
        sig_report = evaluate_signatures(sig_ckpt, device)
        _save_partial("signatures", sig_report)
    else:
        print("[Phase 7 SIG] Loaded cached signatures", flush=True)

    latency_report = _load_partial("latency")
    if latency_report is None:
        latency_report = benchmark_single_request_latency()
        _save_partial("latency", latency_report)
    else:
        print("[Phase 7 LAT] Loaded cached latency", flush=True)

    hw_report = evaluate_handwriting(hw_ckpt, device)

    report = {
        "phase": "Phase 9 Re-Evaluation",
        "hardware": hardware,
        "latency": latency_report,
        "handwriting": hw_report,
        "signatures": sig_report,
        "total_eval_seconds": round(time.time() - t_start, 1),
    }
    out_json = CKPT_DIR / "phase9_evaluation_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Phase 9 evaluation completed in {report['total_eval_seconds']}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
