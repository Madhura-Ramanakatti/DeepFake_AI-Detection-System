"""Phase 3: Fine-tune ConvNeXt-Tiny single-image signature genuine-vs-forged classifier.

Strict split discipline:
- Trains ONLY on datasets/prepared/signatures_single/metadata.csv split=='train' (35 signers, 1,680 images).
- Selects checkpoint, calibrates temperature, and computes operating threshold ONLY on split=='val' (8 signers, 384 images).
- NEVER touches split=='test' (12 signers, 576 images).
- Saves to models/checkpoints/single_signature_clf.pt without modifying siamese_signature.pt.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageFilter
from sklearn.metrics import (
    accuracy_score,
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

from backend.app.architectures import build_convnext_single_signature  # noqa: E402
from backend.app.preprocessing import (  # noqa: E402
    SIGNATURE_CANVAS_SIZE,
    single_signature_normalized_to_tensor_array,
)

PREP_SINGLE = ROOT / "datasets" / "prepared" / "signatures_single"
CKPT_DIR = ROOT / "models" / "checkpoints"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class SingleSignatureDataset(Dataset):
    def __init__(self, rows: list[dict], augment: bool = False, seed: int = 42) -> None:
        self.rows = rows
        self.augment = augment
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        row = self.rows[idx]
        with Image.open(PREP_SINGLE / row["rel_path"]) as im:
            im.load()
            if self.augment:
                angle = self.rng.uniform(-6.0, 6.0)
                tx = self.rng.randint(-6, 6)
                ty = self.rng.randint(-6, 6)
                im = im.rotate(angle, fillcolor=255, translate=(tx, ty))
                if self.rng.random() < 0.20:
                    arr_u8 = np.asarray(im.convert("L"), dtype=np.uint8)
                    fg = (arr_u8 < 128).astype(np.uint8) * 255
                    k = np.ones((3, 3), dtype=np.uint8)
                    fg = cv2.dilate(fg, k, iterations=1) if self.rng.random() < 0.5 else cv2.erode(fg, k, iterations=1)
                    im = Image.fromarray(255 - fg, mode="L")
                if self.rng.random() < 0.15:
                    im = im.filter(ImageFilter.GaussianBlur(radius=self.rng.uniform(0.3, 0.7)))
                if self.rng.random() < 0.25:
                    arr_f = np.asarray(im.convert("L"), dtype=np.float32)
                    alpha = self.rng.uniform(0.92, 1.08)
                    beta = self.rng.uniform(-8.0, 8.0)
                    arr_f = np.clip(arr_f * alpha + beta, 0, 255).astype(np.uint8)
                    im = Image.fromarray(arr_f, mode="L")
            tensor_arr = single_signature_normalized_to_tensor_array(
                im, target_size=SIGNATURE_CANVAS_SIZE
            )
        y = int(row["y"])  # 0=genuine, 1=forged
        return torch.from_numpy(tensor_arr), y


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> tuple[float, float, list[dict]]:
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


@torch.no_grad()
def evaluate_logits(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits_list = []
    labels_list = []
    for x, y in loader:
        logits = model(x.to(device)).cpu().numpy()
        logits_list.append(logits)
        labels_list.append(y.numpy())
    return np.concatenate(logits_list, axis=0), np.concatenate(labels_list, axis=0)


def fit_temperature(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    logits_t = torch.tensor(val_logits, dtype=torch.float32)
    labels_t = torch.tensor(val_labels, dtype=torch.long)
    log_temp = nn.Parameter(torch.zeros(1))
    opt = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=60)
    criterion = nn.CrossEntropyLoss()

    def closure():
        opt.zero_grad()
        temp = torch.exp(log_temp).clamp(0.2, 5.0)
        loss = criterion(logits_t / temp, labels_t)
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(log_temp).clamp(0.2, 5.0).item())


def summarize_val(logits: np.ndarray, labels: np.ndarray, temp: float) -> tuple[dict, float]:
    scaled = torch.tensor(logits / temp, dtype=torch.float32)
    probs = torch.softmax(scaled, dim=1)[:, 1].numpy()  # P(forged)
    ece, brier, rel_bins = compute_ece(probs, labels)
    roc_auc = float(roc_auc_score(labels, probs)) if len(np.unique(labels)) == 2 else 0.0

    # Validation EER threshold
    fpr, tpr, thresholds = roc_curve(labels, probs, pos_label=1)
    fnr = 1.0 - tpr
    eer_idx = int(np.argmin(np.abs(fpr - fnr)))
    val_tau_eer = float(thresholds[eer_idx])
    val_eer = float((fpr[eer_idx] + fnr[eer_idx]) / 2.0)

    preds_05 = (probs >= 0.5).astype(int)
    preds_tau = (probs >= val_tau_eer).astype(int)

    summary = {
        "count": int(len(labels)),
        "roc_auc": round(roc_auc, 4),
        "val_eer": round(val_eer, 4),
        "val_tau_eer": round(val_tau_eer, 4),
        "accuracy_at_0_5": round(float(accuracy_score(labels, preds_05)), 4),
        "precision_forged_at_0_5": round(float(precision_score(labels, preds_05, zero_division=0)), 4),
        "recall_forged_at_0_5": round(float(recall_score(labels, preds_05, zero_division=0)), 4),
        "f1_forged_at_0_5": round(float(f1_score(labels, preds_05, zero_division=0)), 4),
        "accuracy_at_val_tau_eer": round(float(accuracy_score(labels, preds_tau)), 4),
        "ece": ece,
        "brier": brier,
        "reliability_bins": rel_bins,
    }
    return summary, val_tau_eer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=2e-2)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--unfreeze-from", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.set_num_threads(min(8, os.cpu_count() or 8))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    meta_csv = PREP_SINGLE / "metadata.csv"
    all_rows = list(csv.DictReader(meta_csv.open("r", encoding="utf-8")))
    train_rows = [r for r in all_rows if r["split"] == "train"]
    val_rows = [r for r in all_rows if r["split"] == "val"]
    train_signers = sorted({r["signer_id"] for r in train_rows})
    val_signers = sorted({r["signer_id"] for r in val_rows})
    assert not (set(train_signers) & set(val_signers)), "Signer leakage between train and val!"

    train_loader = DataLoader(
        SingleSignatureDataset(train_rows, augment=True, seed=args.seed),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        SingleSignatureDataset(val_rows, augment=False, seed=args.seed),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    model = build_convnext_single_signature(
        num_classes=2, use_imagenet_init=True, dropout=args.dropout
    ).to(device)
    for idx, block in enumerate(model.features):
        requires = idx >= args.unfreeze_from
        for p in block.parameters():
            p.requires_grad = requires

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss()

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CKPT_DIR / "single_signature_clf.pt"
    best_val_auc = -1.0
    best_epoch = 0
    history = []
    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        ep_t = time.time()
        model.train()
        running_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(y)
        scheduler.step()

        train_loss = running_loss / max(1, len(train_rows))
        val_logits, val_labels = evaluate_logits(model, val_loader, device)
        val_uncal, _ = summarize_val(val_logits, val_labels, temp=1.0)
        ep_sec = time.time() - ep_t
        rec = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_accuracy_0_5": val_uncal["accuracy_at_0_5"],
            "val_roc_auc": val_uncal["roc_auc"],
            "val_eer": val_uncal["val_eer"],
            "val_ece_uncal": val_uncal["ece"],
            "seconds": round(ep_sec, 1),
        }
        history.append(rec)
        print(json.dumps(rec), flush=True)

        if val_uncal["roc_auc"] > best_val_auc:
            best_val_auc = val_uncal["roc_auc"]
            best_epoch = epoch
            torch.save(
                {
                    "model_name": "ConvNeXt-Tiny-SingleSignature",
                    "model_version": "0.1.0-single-sig",
                    "state_dict": model.state_dict(),
                    "unfreeze_from": args.unfreeze_from,
                    "dropout": args.dropout,
                    "canvas_size": list(SIGNATURE_CANVAS_SIZE),
                    "labels": {0: "genuine", 1: "forged"},
                    "dataset": "T0KII/signatures-dataset (f31ea14511cc6a6f601502e5c85dc9b94cfa0427)",
                    "seed": args.seed,
                    "train_signers_count": len(train_signers),
                    "val_signers_count": len(val_signers),
                    "best_epoch": best_epoch,
                },
                ckpt_path,
            )

    # Load best checkpoint and calibrate ONLY on val
    saved = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(saved["state_dict"])
    val_logits, val_labels = evaluate_logits(model, val_loader, device)
    val_uncal_best, _ = summarize_val(val_logits, val_labels, temp=1.0)
    temperature = fit_temperature(val_logits, val_labels)
    val_cal_best, val_tau_eer = summarize_val(val_logits, val_labels, temp=temperature)

    calibration_justified = bool(
        val_cal_best["roc_auc"] >= 0.70 and val_cal_best["ece"] <= 0.12
    )
    saved["temperature"] = temperature
    saved["val_tau_eer"] = val_tau_eer
    saved["calibration_justified"] = calibration_justified
    saved["inconclusive_band"] = 0.12
    torch.save(saved, ckpt_path)

    report = {
        "model_name": "ConvNeXt-Tiny-SingleSignature",
        "model_version": "0.1.0-single-sig",
        "checkpoint": str(ckpt_path.relative_to(ROOT)),
        "checkpoint_sha256": sha256_file(ckpt_path),
        "dataset_id": "T0KII/signatures-dataset",
        "dataset_revision": "f31ea14511cc6a6f601502e5c85dc9b94cfa0427",
        "preprocessing": "normalize_signature_image(224x224 bg-flattened adaptive Otsu) + ImageNet RGB norm",
        "seed": args.seed,
        "train_samples": len(train_rows),
        "val_samples": len(val_rows),
        "train_signers": train_signers,
        "val_signers": val_signers,
        "training_settings": vars(args),
        "best_epoch": best_epoch,
        "total_train_seconds": round(time.time() - t_start, 1),
        "calibrated_temperature": round(temperature, 4),
        "val_operating_threshold_eer": val_tau_eer,
        "calibration_justified": calibration_justified,
        "history": history,
        "val_metrics_uncalibrated": val_uncal_best,
        "val_metrics_calibrated": val_cal_best,
    }
    report_path = CKPT_DIR / "single_signature_train_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
