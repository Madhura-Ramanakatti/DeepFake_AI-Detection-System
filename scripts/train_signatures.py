"""Train and evaluate Siamese CNN with contrastive loss on signer-disjoint splits."""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.architectures import ContrastiveLoss, SiameseSignatureCNN  # noqa: E402
from backend.app.preprocessing import (  # noqa: E402
    SIGNATURE_MODEL_SIZE,
    signature_normalized_to_tensor_array,
)

PREP_SIG = ROOT / "datasets" / "prepared" / "signatures"
CKPT_DIR = ROOT / "models" / "checkpoints"


class SignaturePairDataset(Dataset):
    def __init__(self, rows: list[dict], augment: bool = False, seed: int = 42) -> None:
        self.rows = rows
        self.augment = augment
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.rows)

    def _load_tensor(self, rel_path: str) -> torch.Tensor:
        with Image.open(PREP_SIG / rel_path) as im:
            im.load()
            if self.augment:
                angle = self.rng.uniform(-5.0, 5.0)
                tx = self.rng.randint(-5, 5)
                ty = self.rng.randint(-5, 5)
                im = im.rotate(angle, fillcolor=255, translate=(tx, ty))
                if self.rng.random() < 0.25:
                    arr_u8 = np.asarray(im.convert("L"), dtype=np.uint8)
                    fg = (arr_u8 < 128).astype(np.uint8) * 255
                    k = np.ones((3, 3), dtype=np.uint8)
                    fg = cv2.dilate(fg, k, iterations=1) if self.rng.random() < 0.5 else cv2.erode(fg, k, iterations=1)
                    im = Image.fromarray(255 - fg, mode="L")
            arr = signature_normalized_to_tensor_array(im, target_size=SIGNATURE_MODEL_SIZE)
        return torch.from_numpy(arr)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        row = self.rows[idx]
        x_ref = self._load_tensor(row["ref_path"])
        x_query = self._load_tensor(row["query_path"])
        y = int(row["is_forgery"])  # 0=genuine match, 1=forgery
        return x_ref, x_query, y


def load_pair_rows(prefixes: list[str], split: str) -> list[dict]:
    rows = []
    for pref in prefixes:
        csv_path = PREP_SIG / f"{pref}_{split}.csv"
        if csv_path.exists():
            with csv_path.open("r", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    r["source_prefix"] = pref
                    rows.append(r)
    return rows


@torch.no_grad()
def compute_distances(model: SiameseSignatureCNN, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    dists = []
    labels = []
    for x_ref, x_query, y in loader:
        x_ref, x_query = x_ref.to(device), x_query.to(device)
        _, _, d = model(x_ref, x_query)
        dists.append(d.cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(dists, axis=0), np.concatenate(labels, axis=0)


def compute_verification_metrics(dists: np.ndarray, labels: np.ndarray, tau_genuine: float, tau_forgery: float) -> dict:
    # labels: 0 = genuine pair, 1 = forgery
    # Higher distance => more likely forgery
    roc_auc = float(roc_auc_score(labels, dists)) if len(np.unique(labels)) == 2 else 0.0
    fpr, tpr, thresholds = roc_curve(labels, dists, pos_label=1)
    # Note: pos_label=1 (forgery): TPR = true forgery detection rate (1 - FAR), FPR = FRR on genuine!
    far = 1.0 - tpr  # False Acceptance Rate (forgeries accepted as genuine)
    frr = fpr        # False Rejection Rate (genuines rejected as forgery)
    eer_idx = int(np.argmin(np.abs(far - frr)))
    eer = float((far[eer_idx] + frr[eer_idx]) / 2.0)
    eer_threshold = float(thresholds[eer_idx])

    # Binary metrics at EER threshold
    pred_forg_eer = (dists >= eer_threshold).astype(int)
    far_at_eer = float(np.mean(pred_forg_eer[labels == 1] == 0)) if np.any(labels == 1) else 0.0
    frr_at_eer = float(np.mean(pred_forg_eer[labels == 0] == 1)) if np.any(labels == 0) else 0.0

    # Tri-state metrics with calibrated Inconclusive margin [tau_genuine, tau_forgery)
    is_genuine_pred = dists < tau_genuine
    is_forgery_pred = dists >= tau_forgery
    is_inconclusive = (~is_genuine_pred) & (~is_forgery_pred)
    resolved_mask = ~is_inconclusive

    resolved_acc = (
        float(np.mean((is_forgery_pred[resolved_mask]).astype(int) == labels[resolved_mask]))
        if np.any(resolved_mask)
        else 0.0
    )
    tri_far = (
        float(np.mean(is_genuine_pred[labels == 1]))
        if np.any(labels == 1)
        else 0.0
    )
    tri_frr = (
        float(np.mean(is_forgery_pred[labels == 0]))
        if np.any(labels == 0)
        else 0.0
    )

    return {
        "count": int(len(labels)),
        "roc_auc": round(roc_auc, 4),
        "eer": round(eer, 4),
        "eer_threshold": round(eer_threshold, 4),
        "far_at_eer": round(far_at_eer, 4),
        "frr_at_eer": round(frr_at_eer, 4),
        "tri_state_coverage": round(float(np.mean(resolved_mask)), 4),
        "tri_state_inconclusive_rate": round(float(np.mean(is_inconclusive)), 4),
        "tri_state_resolved_accuracy": round(resolved_acc, 4),
        "tri_state_far": round(tri_far, 4),
        "tri_state_frr": round(tri_frr, 4),
    }


def calibrate_tri_thresholds(val_dists: np.ndarray, val_labels: np.ndarray) -> tuple[float, float, float]:
    fpr, tpr, thresholds = roc_curve(val_labels, val_dists, pos_label=1)
    far = 1.0 - tpr
    frr = fpr
    eer_idx = int(np.argmin(np.abs(far - frr)))
    tau_eer = float(thresholds[eer_idx])
    gen_dists = val_dists[val_labels == 0]
    forg_dists = val_dists[val_labels == 1]
    spread = float(np.std(val_dists))
    margin = max(0.05, min(0.16, 0.25 * spread))
    tau_genuine = max(0.05, tau_eer - margin)
    tau_forgery = tau_eer + margin
    if len(gen_dists) > 0 and len(forg_dists) > 0:
        # Ensure sensible ordering
        tau_genuine = min(tau_genuine, float(np.percentile(forg_dists, 35)))
        tau_forgery = max(tau_forgery, tau_genuine + 0.06)
    return float(tau_genuine), float(tau_eer), float(tau_forgery)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--train-cap", type=int, default=None, help="Optional balanced cap on train pairs")
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    torch.set_num_threads(min(8, os.cpu_count() or 8))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    prefixes = ["pairs_t0kii", "pairs_sigdetect"]
    train_rows = load_pair_rows(prefixes, "train")
    if args.train_cap is not None and len(train_rows) > args.train_cap:
        rng = random.Random(42)
        t0kii_tr = [r for r in train_rows if r["source_prefix"] == "pairs_t0kii"]
        sdf_tr = [r for r in train_rows if r["source_prefix"] == "pairs_sigdetect"]
        half = args.train_cap // 2
        rng.shuffle(t0kii_tr)
        rng.shuffle(sdf_tr)
        train_rows = t0kii_tr[:half] + sdf_tr[: args.train_cap - len(t0kii_tr[:half])]
    val_rows = load_pair_rows(prefixes, "val")
    test_t0kii_rows = load_pair_rows(["pairs_t0kii"], "test")
    test_sdf_rows = load_pair_rows(["pairs_sigdetect"], "test")
    test_all_rows = test_t0kii_rows + test_sdf_rows

    train_loader = DataLoader(SignaturePairDataset(train_rows, augment=True), batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(SignaturePairDataset(val_rows, augment=False), batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_t0kii_loader = DataLoader(SignaturePairDataset(test_t0kii_rows, augment=False), batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_sdf_loader = DataLoader(SignaturePairDataset(test_sdf_rows, augment=False), batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_all_loader = DataLoader(SignaturePairDataset(test_all_rows, augment=False), batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = SiameseSignatureCNN(embedding_dim=128).to(device)
    criterion = ContrastiveLoss(margin=1.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CKPT_DIR / "siamese_signature.pt"
    best_val_auc = -1.0
    history = []
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        ep_t = time.time()
        model.train()
        total_loss = 0.0
        for x_ref, x_query, y in train_loader:
            x_ref, x_query, y = x_ref.to(device), x_query.to(device), y.to(device)
            optimizer.zero_grad()
            _, _, dists = model(x_ref, x_query)
            loss = criterion(dists, y)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(y)
        scheduler.step()

        val_dists, val_labels = compute_distances(model, val_loader, device)
        val_auc = float(roc_auc_score(val_labels, val_dists))
        tau_g, tau_eer, tau_f = calibrate_tri_thresholds(val_dists, val_labels)
        val_m = compute_verification_metrics(val_dists, val_labels, tau_g, tau_f)
        rec = {
            "epoch": epoch,
            "train_loss": round(total_loss / max(1, len(train_rows)), 4),
            "val_roc_auc": round(val_auc, 4),
            "val_eer": val_m["eer"],
            "seconds": round(time.time() - ep_t, 1),
        }
        history.append(rec)
        print(json.dumps(rec), flush=True)

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            torch.save(
                {
                    "model_name": "SiameseCNN-Contrastive",
                    "model_version": "0.2.0-phase9",
                    "embedding_dim": 128,
                    "state_dict": model.state_dict(),
                    "tau_genuine": tau_g,
                    "tau_eer": tau_eer,
                    "tau_forgery": tau_f,
                    "canvas_size": list(SIGNATURE_MODEL_SIZE),
                },
                ckpt_path,
            )

    saved = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(saved["state_dict"])
    tau_g = float(saved["tau_genuine"])
    tau_f = float(saved["tau_forgery"])

    val_dists, val_labels = compute_distances(model, val_loader, device)
    t0kii_dists, t0kii_labels = compute_distances(model, test_t0kii_loader, device)
    sdf_dists, sdf_labels = compute_distances(model, test_sdf_loader, device)
    all_dists, all_labels = compute_distances(model, test_all_loader, device)

    report = {
        "model_name": "SiameseCNN-Contrastive",
        "model_version": "0.2.0-phase9",
        "device": str(device),
        "train_pairs": len(train_rows),
        "val_pairs": len(val_rows),
        "calibrated_thresholds": {
            "tau_genuine": round(tau_g, 4),
            "tau_eer": round(float(saved["tau_eer"]), 4),
            "tau_forgery": round(tau_f, 4),
        },
        "total_train_seconds": round(time.time() - t0, 1),
        "history": history,
        "val_metrics": compute_verification_metrics(val_dists, val_labels, tau_g, tau_f),
        "test_t0kii_12_unseen_writers": compute_verification_metrics(t0kii_dists, t0kii_labels, tau_g, tau_f),
        "test_sigdetect_2_unseen_clusters": compute_verification_metrics(sdf_dists, sdf_labels, tau_g, tau_f),
        "test_combined": compute_verification_metrics(all_dists, all_labels, tau_g, tau_f),
    }
    (CKPT_DIR / "signature_eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
