"""Fine-tune ConvNeXt-Tiny on prepared writer-disjoint handwriting splits."""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import random
import sys
import time
from pathlib import Path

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
)
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.architectures import build_convnext_handwriting  # noqa: E402
from backend.app.preprocessing import (  # noqa: E402
    HANDWRITING_CANVAS_H,
    HANDWRITING_CANVAS_W,
    extract_handwriting_tile_arrays,
    handwriting_normalized_to_tensor_array,
)

PREP_HW = ROOT / "datasets" / "prepared" / "handwriting"
CKPT_DIR = ROOT / "models" / "checkpoints"


class HandwritingSplitDataset(Dataset):
    def __init__(self, rows: list[dict], augment: bool = False, seed: int = 42) -> None:
        self.rows = rows
        self.augment = augment
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        row = self.rows[idx]
        img_path = PREP_HW / row["rel_path"]
        with Image.open(img_path) as im:
            im.load()
            gray = im.convert("L")
            w, h = gray.size
            if h != HANDWRITING_CANVAS_H:
                nw = max(16, int(round(w * (HANDWRITING_CANVAS_H / max(1, h)))))
                gray = gray.resize((nw, HANDWRITING_CANVAS_H), Image.Resampling.BICUBIC)
                w = nw

            if w > HANDWRITING_CANVAS_W:
                x0 = self.rng.randint(0, w - HANDWRITING_CANVAS_W) if self.augment else (w - HANDWRITING_CANVAS_W) // 2
                crop = gray.crop((x0, 0, x0 + HANDWRITING_CANVAS_W, HANDWRITING_CANVAS_H))
            else:
                crop = Image.new("L", (HANDWRITING_CANVAS_W, HANDWRITING_CANVAS_H), 255)
                ox = self.rng.randint(0, HANDWRITING_CANVAS_W - w) if self.augment else (HANDWRITING_CANVAS_W - w) // 2
                crop.paste(gray, (ox, 0))

            if self.augment:
                arr = np.asarray(crop, dtype=np.float32)
                # Occasional faint notebook horizontal ruling on paper background only
                if self.rng.random() < 0.25:
                    for ry in self.rng.sample(range(24, HANDWRITING_CANVAS_H - 16), k=self.rng.choice([1, 2])):
                        thickness = self.rng.choice([1, 2])
                        line_val = self.rng.uniform(185.0, 222.0)
                        band = arr[ry : ry + thickness, :]
                        arr[ry : ry + thickness, :] = np.where(band > 200.0, line_val, band)

                # Mild brightness/contrast + optional subtle horizontal lighting gradient
                alpha = self.rng.uniform(0.90, 1.10)
                beta = self.rng.uniform(-10.0, 10.0)
                if self.rng.random() < 0.30:
                    xs = np.linspace(
                        self.rng.uniform(0.80, 0.95),
                        self.rng.uniform(0.96, 1.05),
                        HANDWRITING_CANVAS_W,
                        dtype=np.float32,
                    )[None, :]
                    if self.rng.random() < 0.5:
                        xs = xs[:, ::-1]
                    arr = arr * xs
                arr = np.clip(arr * alpha + beta, 0, 255)
                if self.rng.random() < 0.25:
                    noise = np.random.normal(0.0, 2.5, size=arr.shape).astype(np.float32)
                    arr = np.clip(arr + noise, 0, 255)
                crop = Image.fromarray(arr.astype(np.uint8), mode="L")
                if self.rng.random() < 0.18:
                    crop = crop.filter(ImageFilter.GaussianBlur(radius=self.rng.uniform(0.4, 0.8)))
                if self.rng.random() < 0.20:
                    buf = io.BytesIO()
                    crop.save(buf, format="JPEG", quality=self.rng.randint(55, 88))
                    buf.seek(0)
                    with Image.open(buf) as dec:
                        dec.load()
                        crop = dec.convert("L")

            tensor_arr = handwriting_normalized_to_tensor_array(
                crop, target_h=HANDWRITING_CANVAS_H, target_w=HANDWRITING_CANVAS_W
            )
        label = 0 if row["label"] == "human" else 1  # 0=human, 1=synthetic
        return torch.from_numpy(tensor_arr), label


def load_split_rows(split_name: str, max_samples: int | None = None, seed: int = 42) -> list[dict]:
    meta_csv = PREP_HW / "metadata.csv"
    rows = []
    with meta_csv.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["split"] == split_name:
                rows.append(r)
    if max_samples is not None and len(rows) > max_samples:
        rng = random.Random(seed)
        humans = [r for r in rows if r["label"] == "human"]
        synths = [r for r in rows if r["label"] == "synthetic"]
        if humans and synths:
            half = max_samples // 2
            rng.shuffle(humans)
            rng.shuffle(synths)
            rows = humans[:half] + synths[:half]
        else:
            rng.shuffle(rows)
            rows = rows[:max_samples]
    return rows


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        if np.any(mask):
            acc = float(np.mean((probs[mask] >= 0.5) == labels[mask]))
            conf = float(np.mean(np.where(probs[mask] >= 0.5, probs[mask], 1.0 - probs[mask])))
            ece += (np.sum(mask) / n) * abs(acc - conf)
    return float(ece)


@torch.no_grad()
def evaluate_logits_multitile(
    model: nn.Module, rows: list[dict], device: torch.device, tile_batch_size: int = 64
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate lines using deterministic native-scale 128x384 tiles, averaging logits per line."""
    model.eval()
    all_logits = np.zeros((len(rows), 2), dtype=np.float32)
    all_labels = np.array([0 if r["label"] == "human" else 1 for r in rows], dtype=np.int64)

    pending_tensors: list[np.ndarray] = []
    pending_line_idxs: list[int] = []

    def flush() -> None:
        if not pending_tensors:
            return
        x = torch.from_numpy(np.stack(pending_tensors, axis=0)).to(device)
        out = model(x).cpu().numpy()
        counts: dict[int, int] = {}
        for pos, line_i in enumerate(pending_line_idxs):
            all_logits[line_i] += out[pos]
            counts[line_i] = counts.get(line_i, 0) + 1
        for line_i, cnt in counts.items():
            all_logits[line_i] /= float(cnt)
        pending_tensors.clear()
        pending_line_idxs.clear()

    for idx, r in enumerate(rows):
        with Image.open(PREP_HW / r["rel_path"]) as im:
            im.load()
            tiles = extract_handwriting_tile_arrays(
                im, target_h=HANDWRITING_CANVAS_H, target_w=HANDWRITING_CANVAS_W, max_tiles=6
            )
        if pending_tensors and len(pending_tensors) + len(tiles) > tile_batch_size:
            flush()
        for t in tiles:
            pending_tensors.append(t)
            pending_line_idxs.append(idx)
    flush()
    return all_logits, all_labels


def fit_temperature(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    logits_t = torch.tensor(val_logits, dtype=torch.float32)
    labels_t = torch.tensor(val_labels, dtype=torch.long)
    log_temp = nn.Parameter(torch.zeros(1))
    opt = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=50)
    criterion = nn.CrossEntropyLoss()

    def closure():
        opt.zero_grad()
        temp = torch.exp(log_temp).clamp(0.2, 5.0)
        loss = criterion(logits_t / temp, labels_t)
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(log_temp).clamp(0.2, 5.0).item())


def compute_binary_metrics(logits: np.ndarray, labels: np.ndarray, temp: float) -> dict:
    scaled = torch.tensor(logits / temp, dtype=torch.float32)
    probs = torch.softmax(scaled, dim=1)[:, 1].numpy()  # P(synthetic)
    preds = (probs >= 0.5).astype(int)
    metrics = {
        "count": int(len(labels)),
        "accuracy": float(accuracy_score(labels, preds)),
        "precision_synthetic": float(precision_score(labels, preds, zero_division=0)),
        "recall_synthetic": float(recall_score(labels, preds, zero_division=0)),
        "f1_synthetic": float(f1_score(labels, preds, zero_division=0)),
        "ece": compute_ece(probs, labels),
    }
    if len(np.unique(labels)) == 2:
        metrics["roc_auc"] = float(roc_auc_score(labels, probs))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--train-cap", type=int, default=None, help="Optional balanced cap on train samples for CPU runs")
    parser.add_argument("--val-cap", type=int, default=None, help="Optional balanced cap on val samples for CPU runs")
    parser.add_argument("--test-cap", type=int, default=None, help="Optional balanced cap on test/unseen samples for CPU runs")
    parser.add_argument("--unfreeze-from", type=int, default=5, help="ConvNeXt feature block index to unfreeze from (0=all)")
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    torch.set_num_threads(min(8, os.cpu_count() or 8))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_rows = load_split_rows("train", max_samples=args.train_cap)
    val_rows = load_split_rows("val", max_samples=args.val_cap)
    test_rows = load_split_rows("test", max_samples=args.test_cap)
    unseen_penpal_rows = load_split_rows("unseen_source_test", max_samples=args.test_cap)
    # Pair penpal synthetic unseen test against IAM human test for cross-source binary eval
    iam_test_humans = [r for r in test_rows if r["label"] == "human"]
    pair_n = min(len(unseen_penpal_rows), len(iam_test_humans))
    unseen_balanced_rows = iam_test_humans[:pair_n] + unseen_penpal_rows[:pair_n]

    train_loader = DataLoader(HandwritingSplitDataset(train_rows, augment=True), batch_size=args.batch_size, shuffle=True, num_workers=0)

    model = build_convnext_handwriting(num_classes=2, use_imagenet_init=True).to(device)
    for idx, block in enumerate(model.features):
        requires = idx >= args.unfreeze_from
        for p in block.parameters():
            p.requires_grad = requires

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss()

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CKPT_DIR / "convnext_handwriting.pt"
    best_val_auc = -1.0
    history = []
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        ep_start = time.time()
        model.train()
        running_loss = 0.0
        for step, (x, y) in enumerate(train_loader, start=1):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(y)
        scheduler.step()

        train_loss = running_loss / max(1, len(train_rows))
        val_logits, val_labels = evaluate_logits_multitile(model, val_rows, device)
        val_metrics = compute_binary_metrics(val_logits, val_labels, temp=1.0)
        ep_sec = time.time() - ep_start
        ep_record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_accuracy": round(val_metrics["accuracy"], 4),
            "val_f1": round(val_metrics["f1_synthetic"], 4),
            "val_roc_auc": round(val_metrics.get("roc_auc", 0.0), 4),
            "seconds": round(ep_sec, 1),
        }
        history.append(ep_record)
        print(json.dumps(ep_record), flush=True)

        if val_metrics.get("roc_auc", 0.0) > best_val_auc:
            best_val_auc = val_metrics.get("roc_auc", 0.0)
            torch.save(
                {
                    "model_name": "ConvNeXt-Tiny-Handwriting",
                    "model_version": "0.2.0-phase9",
                    "state_dict": model.state_dict(),
                    "unfreeze_from": args.unfreeze_from,
                    "canvas_h": HANDWRITING_CANVAS_H,
                    "canvas_w": HANDWRITING_CANVAS_W,
                    "labels": {0: "human_written", 1: "synthetic_ai"},
                },
                ckpt_path,
            )

    # Load best checkpoint, fit temperature on val, evaluate test + unseen_source_test
    saved = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(saved["state_dict"])

    val_logits, val_labels = evaluate_logits_multitile(model, val_rows, device)
    temperature = fit_temperature(val_logits, val_labels)
    saved["temperature"] = temperature
    torch.save(saved, ckpt_path)

    test_logits, test_labels = evaluate_logits_multitile(model, test_rows, device)
    unseen_logits, unseen_labels = evaluate_logits_multitile(model, unseen_balanced_rows, device)

    report = {
        "model_name": "ConvNeXt-Tiny-Handwriting",
        "model_version": "0.2.0-phase9",
        "device": str(device),
        "train_samples": len(train_rows),
        "val_samples": len(val_rows),
        "test_samples": len(test_rows),
        "unseen_penpal_balanced_samples": len(unseen_balanced_rows),
        "unfreeze_from_block": args.unfreeze_from,
        "epochs_completed": args.epochs,
        "total_train_seconds": round(time.time() - start_time, 1),
        "calibrated_temperature": round(temperature, 4),
        "history": history,
        "val_metrics_calibrated": compute_binary_metrics(val_logits, val_labels, temp=temperature),
        "test_metrics_calibrated": compute_binary_metrics(test_logits, test_labels, temp=temperature),
        "unseen_penpal_vs_iam_test_metrics": compute_binary_metrics(unseen_logits, unseen_labels, temp=temperature),
    }
    (CKPT_DIR / "handwriting_eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
