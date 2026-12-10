"""Phase 3: Train and compare signature-only v2 models strictly on train/val,
then calibrate and set operating thresholds strictly on the calibration split.

Key findings from shortcut audit applied here:
- soft_gray leaked CEDAR L-vs-P scanner intensity differences (0.8225 val ROC-AUC from
  4 scalar summary stats alone) and is therefore excluded from model training.
- otsu_binary eliminates background/tonal mode shortcuts (0.5694 scalar val ROC-AUC)
  while preserving stroke geometry, curvature, aspect, and connectivity.

Strict split discipline:
- Reads datasets/prepared/signatures_single_v2/manifest.csv.
- NEVER accesses split == 'test' (asserted before loading).
- Preserves all existing checkpoints and writes only to models/experiments/signature_v2/.
- Selects winning architecture strictly on split == 'val' (6 signers, 288 imgs).
- Fits calibration temperature & EER threshold strictly on split == 'calibration' (6 signers, 288 imgs).
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.models as tv_models
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.signature_v2_preprocessing import (  # noqa: E402
    SIGNATURE_V2_CANVAS_SIZE,
    normalize_signature_both_224,
    signature_canvas_to_tensor_array,
)

MANIFEST_PATH = ROOT / "datasets" / "prepared" / "signatures_single_v2" / "manifest.csv"
CACHE_ROOT = ROOT / "datasets" / "prepared" / "signatures_single_v2"
EXP_DIR = ROOT / "models" / "experiments" / "signature_v2"
SEED = 42


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _valid_png(p: Path) -> bool:
    if not p.exists() or p.stat().st_size == 0:
        return False
    try:
        with Image.open(p) as im:
            im.load()
        return im.size == SIGNATURE_V2_CANVAS_SIZE
    except Exception:
        return False


def ensure_precomputed_caches(rows: list[dict]) -> dict[str, Path]:
    """Pre-render 224x224 normalized PNGs ONLY for train, val, and calibration."""
    soft_dir = CACHE_ROOT / "cache_softgray_224"
    otsu_dir = CACHE_ROOT / "cache_otsu_224"
    soft_dir.mkdir(parents=True, exist_ok=True)
    otsu_dir.mkdir(parents=True, exist_ok=True)

    todo = []
    for r in rows:
        assert r["split"] in ("train", "val", "calibration"), f"Forbidden split in Phase 3: {r['split']}"
        if not (_valid_png(soft_dir / f"{r['sample_id']}.png") and _valid_png(otsu_dir / f"{r['sample_id']}.png")):
            todo.append(r)

    if todo:
        print(f"Pre-caching {len(todo)}/{len(rows)} train/val/cal images across 6 threads...", flush=True)
        t0 = time.time()

        def _process(r: dict) -> None:
            with Image.open(ROOT / r["image_path"]) as im:
                im.load()
                soft_im, otsu_im = normalize_signature_both_224(im, target_size=SIGNATURE_V2_CANVAS_SIZE)
            soft_im.save(soft_dir / f"{r['sample_id']}.png", format="PNG")
            otsu_im.save(otsu_dir / f"{r['sample_id']}.png", format="PNG")

        with ThreadPoolExecutor(max_workers=6) as ex:
            list(ex.map(_process, todo))
        print(f"Cache ready in {time.time() - t0:.1f}s.", flush=True)
    return {"soft_gray": soft_dir, "otsu_binary": otsu_dir}


def shortcut_audit_on_cache(rows: list[dict], cache_dir: Path, mode_name: str) -> dict:
    """Verify simple pixel summary stats cannot trivially predict genuine vs forged."""
    feats, ys, splits = [], [], []
    for r in rows:
        arr = np.asarray(Image.open(cache_dir / f"{r['sample_id']}.png").convert("L"), dtype=np.float32)
        fg = arr[arr < 245]
        bg = arr[arr >= 245]
        feats.append(
            [
                float(len(fg) / arr.size),
                float(np.mean(fg)) if len(fg) else 255.0,
                float(np.std(fg)) if len(fg) else 0.0,
                float(np.mean(bg)) if len(bg) else 255.0,
            ]
        )
        ys.append(int(r["y"]))
        splits.append(r["split"])
    X = np.asarray(feats, dtype=np.float32)
    y = np.asarray(ys, dtype=np.int64)
    sp = np.asarray(splits)
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X[sp == "train"])
    X_va = scaler.transform(X[sp == "val"])
    clf = LogisticRegression(C=1.0, random_state=SEED)
    clf.fit(X_tr, y[sp == "train"])
    p_va = clf.predict_proba(X_va)[:, 1]
    return {
        "mode": mode_name,
        "scalar_feature_names": ["ink_cov", "ink_mean", "ink_std", "bg_mean"],
        "val_roc_auc_scalar_shortcut_check": round(float(roc_auc_score(y[sp == "val"], p_va)), 4),
    }


class CachedOtsuSignatureDataset(Dataset):
    """Cached 224x224 Otsu-binary dataset with stroke-consistent geometric augmentations."""

    def __init__(self, rows: list[dict], cache_dir: Path, augment: bool = False, seed: int = SEED) -> None:
        self.rows = rows
        self.augment = augment
        self.rng = random.Random(seed)
        self.images: list[Image.Image] = []
        for r in rows:
            with Image.open(cache_dir / f"{r['sample_id']}.png") as im:
                self.images.append(im.convert("L").copy())

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        im = self.images[idx]
        if self.augment:
            angle = self.rng.uniform(-6.0, 6.0)
            tx = self.rng.randint(-6, 6)
            ty = self.rng.randint(-6, 6)
            im = im.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=255, translate=(tx, ty))
            if self.rng.random() < 0.20:
                arr_u8 = np.asarray(im, dtype=np.uint8)
                fg = (arr_u8 < 128).astype(np.uint8) * 255
                k = np.ones((2, 2), dtype=np.uint8)
                fg = cv2.dilate(fg, k, iterations=1) if self.rng.random() < 0.5 else cv2.erode(fg, k, iterations=1)
                im = Image.fromarray(255 - fg, mode="L")
        arr = signature_canvas_to_tensor_array(im, SIGNATURE_V2_CANVAS_SIZE)
        return torch.from_numpy(arr), int(self.rows[idx]["y"])


def build_candidate_model(arch: str, dropout: float = 0.45) -> nn.Module:
    if arch == "convnext_tiny_linear":
        model = tv_models.convnext_tiny(weights=tv_models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        in_f = model.classifier[2].in_features
        model.classifier[2] = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(in_f, 2))
        for p in model.parameters():
            p.requires_grad = False
        for p in model.classifier[2].parameters():
            p.requires_grad = True
        return model

    if arch == "resnet34_linear":
        model = tv_models.resnet34(weights=tv_models.ResNet34_Weights.IMAGENET1K_V1)
        in_f = model.fc.in_features
        model.fc = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(in_f, 2))
        for p in model.parameters():
            p.requires_grad = False
        for p in model.fc.parameters():
            p.requires_grad = True
        return model

    if arch == "efficientnet_b0_linear":
        model = tv_models.efficientnet_b0(weights=tv_models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        in_f = model.classifier[1].in_features
        model.classifier = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(in_f, 2))
        for p in model.parameters():
            p.requires_grad = False
        for p in model.classifier.parameters():
            p.requires_grad = True
        return model

    if arch == "efficientnet_b0":
        model = tv_models.efficientnet_b0(weights=tv_models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        in_f = model.classifier[1].in_features
        model.classifier = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(in_f, 2))
        for p in model.parameters():
            p.requires_grad = False
        for block in list(model.features[5:]):
            for p in block.parameters():
                p.requires_grad = True
        for p in model.classifier.parameters():
            p.requires_grad = True
        return model

    if arch == "resnet34":
        model = tv_models.resnet34(weights=tv_models.ResNet34_Weights.IMAGENET1K_V1)
        in_f = model.fc.in_features
        model.fc = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(in_f, 2))
        for p in model.parameters():
            p.requires_grad = False
        for p in model.layer4.parameters():
            p.requires_grad = True
        for p in model.fc.parameters():
            p.requires_grad = True
        return model

    if arch == "convnext_tiny":
        model = tv_models.convnext_tiny(weights=tv_models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        in_f = model.classifier[2].in_features
        model.classifier[2] = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(in_f, 2))
        for p in model.parameters():
            p.requires_grad = False
        for block in list(model.features[6:]):
            for p in block.parameters():
                p.requires_grad = True
        for p in model.classifier.parameters():
            p.requires_grad = True
        return model

    raise ValueError(f"Unknown arch: {arch}")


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
    brier = float(brier_score_loss(labels, probs)) if n > 0 else 0.0
    return round(float(ece), 4), round(float(brier), 4), rel_bins


@torch.no_grad()
def predict_logits(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits_l, labels_l = [], []
    for x, y in loader:
        logits_l.append(model(x.to(device)).cpu().numpy())
        labels_l.append(y.numpy())
    return np.concatenate(logits_l, axis=0), np.concatenate(labels_l, axis=0)


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    logits_t = torch.tensor(logits, dtype=torch.float32)
    labels_t = torch.tensor(labels, dtype=torch.long)
    log_temp = nn.Parameter(torch.zeros(1))
    opt = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=80)
    crit = nn.CrossEntropyLoss()

    def closure():
        opt.zero_grad()
        t = torch.exp(log_temp).clamp(0.25, 6.0)
        loss = crit(logits_t / t, labels_t)
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(log_temp).clamp(0.25, 6.0).item())


def compute_split_metrics(logits: np.ndarray, labels: np.ndarray, temp: float = 1.0) -> dict:
    scaled = torch.tensor(logits / temp, dtype=torch.float32)
    probs = torch.softmax(scaled, dim=1)[:, 1].numpy()
    ece, brier, rel_bins = compute_ece(probs, labels)
    nll = float(log_loss(labels, np.clip(probs, 1e-6, 1 - 1e-6)))
    roc_auc = float(roc_auc_score(labels, probs))
    fpr, tpr, thresholds = roc_curve(labels, probs, pos_label=1)
    fnr = 1.0 - tpr
    eer_idx = int(np.argmin(np.abs(fpr - fnr)))
    tau_eer = float(thresholds[eer_idx])
    eer = float((fpr[eer_idx] + fnr[eer_idx]) / 2.0)
    preds_05 = (probs >= 0.5).astype(int)
    preds_tau = (probs >= tau_eer).astype(int)
    return {
        "count": int(len(labels)),
        "roc_auc": round(roc_auc, 4),
        "nll": round(nll, 4),
        "brier": brier,
        "ece": ece,
        "eer": round(eer, 4),
        "tau_eer": round(tau_eer, 4),
        "acc_at_0_5": round(float(accuracy_score(labels, preds_05)), 4),
        "f1_at_0_5": round(float(f1_score(labels, preds_05, zero_division=0)), 4),
        "acc_at_tau_eer": round(float(accuracy_score(labels, preds_tau)), 4),
        "reliability_bins": rel_bins,
    }


def load_existing_candidate_if_present(candidate_id: str) -> dict | None:
    ckpt_path = EXP_DIR / f"{candidate_id}.pt"
    if not ckpt_path.exists():
        return None
    meta_path = EXP_DIR / f"{candidate_id}.json"
    if meta_path.exists():
        return json.loads(meta_path.read_text(encoding="utf-8"))
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    vm = ckpt["val_metrics_uncalibrated"]
    summary = {
        "candidate_id": candidate_id,
        "arch": ckpt["arch"],
        "preprocessing_mode": ckpt["preprocessing_mode"],
        "hyperparams": {"best_epoch": ckpt["best_epoch"], "dropout": ckpt["dropout"]},
        "ckpt_path": ckpt_path.relative_to(ROOT).as_posix(),
        "ckpt_sha256": sha256_file(ckpt_path),
        "val_roc_auc": vm["roc_auc"],
        "val_nll": vm["nll"],
        "val_brier": vm["brier"],
        "val_ece": vm["ece"],
        "val_eer": vm["eer"],
        "val_acc_at_0_5": vm["acc_at_0_5"],
        "val_acc_at_tau_eer": vm["acc_at_tau_eer"],
        "resumed_from_checkpoint": True,
    }
    meta_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def train_frozen_linear_candidate(
    candidate_id: str,
    arch: str,
    train_rows: list[dict],
    val_rows: list[dict],
    cache_dir: Path,
    device: torch.device,
) -> dict:
    existing = load_existing_candidate_if_present(candidate_id)
    if existing is not None:
        print(f"[{candidate_id}] loaded existing checkpoint val_auc={existing['val_roc_auc']}", flush=True)
        return existing

    t0 = time.time()
    backbone = build_candidate_model(arch, dropout=0.0).to(device)
    backbone.eval()

    def extract_and_head(sub_rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
        ds = CachedOtsuSignatureDataset(sub_rows, cache_dir, augment=False, seed=SEED)
        dl = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
        feats, ys = [], []
        with torch.no_grad():
            for x, y in dl:
                x = x.to(device)
                if arch == "convnext_tiny_linear":
                    f = backbone.classifier[1](backbone.classifier[0](backbone.avgpool(backbone.features(x))))
                elif arch == "resnet34_linear":
                    h = backbone.conv1(x)
                    h = backbone.bn1(h)
                    h = backbone.relu(h)
                    h = backbone.maxpool(h)
                    h = backbone.layer1(h)
                    h = backbone.layer2(h)
                    h = backbone.layer3(h)
                    h = backbone.layer4(h)
                    f = torch.flatten(backbone.avgpool(h), 1)
                elif arch == "efficientnet_b0_linear":
                    f = torch.flatten(backbone.avgpool(backbone.features(x)), 1)
                else:
                    raise ValueError(arch)
                feats.append(f.cpu().numpy())
                ys.append(y.numpy())
        return np.concatenate(feats, axis=0), np.concatenate(ys, axis=0)

    X_tr, y_tr = extract_and_head(train_rows)
    X_va, y_va = extract_and_head(val_rows)

    best_c, best_auc, best_brier, best_clf = 0.05, -1.0, 999.0, None
    for c in (0.002, 0.01, 0.05, 0.2, 1.0):
        clf = LogisticRegression(C=c, max_iter=1500, random_state=SEED)
        clf.fit(X_tr, y_tr)
        p = clf.predict_proba(X_va)[:, 1]
        auc = float(roc_auc_score(y_va, p))
        brier = float(brier_score_loss(y_va, p))
        if (auc > best_auc + 1e-4) or (abs(auc - best_auc) <= 1e-4 and brier < best_brier):
            best_auc, best_brier, best_c, best_clf = auc, brier, c, clf

    w = best_clf.coef_[0].astype(np.float32)
    b = float(best_clf.intercept_[0])
    if arch == "convnext_tiny_linear":
        linear_layer: nn.Linear = backbone.classifier[2][1]
    elif arch == "resnet34_linear":
        linear_layer = backbone.fc[1]
    else:
        linear_layer = backbone.classifier[1]

    with torch.no_grad():
        linear_layer.weight[0].copy_(torch.from_numpy(-0.5 * w))
        linear_layer.weight[1].copy_(torch.from_numpy(+0.5 * w))
        linear_layer.bias[0] = -0.5 * b
        linear_layer.bias[1] = +0.5 * b

    val_ds = CachedOtsuSignatureDataset(val_rows, cache_dir, augment=False, seed=SEED)
    val_logits, val_labels = predict_logits(backbone, DataLoader(val_ds, batch_size=32, shuffle=False), device)
    vm = compute_split_metrics(val_logits, val_labels, temp=1.0)

    ckpt_path = EXP_DIR / f"{candidate_id}.pt"
    torch.save(
        {
            "candidate_id": candidate_id,
            "arch": arch,
            "preprocessing_mode": "otsu_binary",
            "dropout": 0.0,
            "best_epoch": 1,
            "model_state_dict": backbone.state_dict(),
            "val_metrics_uncalibrated": vm,
            "labels": {0: "genuine", 1: "forged"},
            "seed": SEED,
        },
        ckpt_path,
    )
    summary = {
        "candidate_id": candidate_id,
        "arch": arch,
        "preprocessing_mode": "otsu_binary",
        "hyperparams": {"C": best_c, "epochs_run": 1, "best_epoch": 1},
        "ckpt_path": ckpt_path.relative_to(ROOT).as_posix(),
        "ckpt_sha256": sha256_file(ckpt_path),
        "val_roc_auc": vm["roc_auc"],
        "val_nll": vm["nll"],
        "val_brier": vm["brier"],
        "val_ece": vm["ece"],
        "val_eer": vm["eer"],
        "val_acc_at_0_5": vm["acc_at_0_5"],
        "val_acc_at_tau_eer": vm["acc_at_tau_eer"],
        "total_seconds": round(time.time() - t0, 1),
    }
    (EXP_DIR / f"{candidate_id}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[{candidate_id}] best_C={best_c} val_auc={vm['roc_auc']} val_brier={vm['brier']} val_acc={vm['acc_at_0_5']} ({summary['total_seconds']}s)", flush=True)
    return summary


def train_cnn_candidate(
    candidate_id: str,
    arch: str,
    cache_dir: Path,
    train_rows: list[dict],
    val_rows: list[dict],
    lr: float,
    weight_decay: float,
    dropout: float,
    epochs: int,
    patience: int,
    device: torch.device,
) -> dict:
    existing = load_existing_candidate_if_present(candidate_id)
    if existing is not None:
        print(f"[{candidate_id}] loaded existing checkpoint val_auc={existing['val_roc_auc']}", flush=True)
        return existing

    seed_everything(SEED)
    t_start = time.time()
    train_ds = CachedOtsuSignatureDataset(train_rows, cache_dir, augment=True, seed=SEED)
    val_ds = CachedOtsuSignatureDataset(val_rows, cache_dir, augment=False, seed=SEED)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)

    model = build_candidate_model(arch, dropout=dropout).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.1)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_auc, best_brier, best_epoch = -1.0, 999.0, 0
    best_state, best_val_metrics = None, None
    history = []
    no_improve = 0

    for ep in range(1, epochs + 1):
        ep_t0 = time.time()
        model.train()
        total_loss, n_samp = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 2.0)
            opt.step()
            total_loss += float(loss.item()) * len(y)
            n_samp += len(y)
        sched.step()

        val_logits, val_labels = predict_logits(model, val_loader, device)
        vm = compute_split_metrics(val_logits, val_labels, temp=1.0)
        ep_sec = round(time.time() - ep_t0, 1)
        row_hist = {
            "epoch": ep,
            "train_loss": round(total_loss / max(1, n_samp), 4),
            "val_roc_auc": vm["roc_auc"],
            "val_nll": vm["nll"],
            "val_brier": vm["brier"],
            "val_acc_0_5": vm["acc_at_0_5"],
            "val_eer": vm["eer"],
            "seconds": ep_sec,
        }
        history.append(row_hist)
        print(
            f"[{candidate_id}] ep={ep}/{epochs} tr_loss={row_hist['train_loss']} "
            f"val_auc={vm['roc_auc']} val_brier={vm['brier']} val_acc={vm['acc_at_0_5']} ({ep_sec}s)",
            flush=True,
        )

        if (vm["roc_auc"] > best_auc + 1e-4) or (abs(vm["roc_auc"] - best_auc) <= 1e-4 and vm["brier"] < best_brier):
            best_auc, best_brier, best_epoch = vm["roc_auc"], vm["brier"], ep
            best_val_metrics = vm
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"[{candidate_id}] early stopping at ep={ep} (best_ep={best_epoch})", flush=True)
                break

    ckpt_path = EXP_DIR / f"{candidate_id}.pt"
    torch.save(
        {
            "candidate_id": candidate_id,
            "arch": arch,
            "preprocessing_mode": "otsu_binary",
            "dropout": dropout,
            "best_epoch": best_epoch,
            "model_state_dict": best_state,
            "val_metrics_uncalibrated": best_val_metrics,
            "labels": {0: "genuine", 1: "forged"},
            "seed": SEED,
        },
        ckpt_path,
    )
    summary = {
        "candidate_id": candidate_id,
        "arch": arch,
        "preprocessing_mode": "otsu_binary",
        "hyperparams": {"lr": lr, "weight_decay": weight_decay, "dropout": dropout, "epochs_run": len(history), "best_epoch": best_epoch},
        "ckpt_path": ckpt_path.relative_to(ROOT).as_posix(),
        "ckpt_sha256": sha256_file(ckpt_path),
        "val_roc_auc": best_val_metrics["roc_auc"],
        "val_nll": best_val_metrics["nll"],
        "val_brier": best_val_metrics["brier"],
        "val_ece": best_val_metrics["ece"],
        "val_eer": best_val_metrics["eer"],
        "val_acc_at_0_5": best_val_metrics["acc_at_0_5"],
        "val_acc_at_tau_eer": best_val_metrics["acc_at_tau_eer"],
        "history": history,
        "total_seconds": round(time.time() - t_start, 1),
    }
    (EXP_DIR / f"{candidate_id}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    seed_everything(SEED)
    torch.set_num_threads(min(8, os.cpu_count() or 8))
    device = torch.device("cpu")
    EXP_DIR.mkdir(parents=True, exist_ok=True)

    with MANIFEST_PATH.open("r", encoding="utf-8") as f:
        all_rows = list(csv.DictReader(f))

    train_rows = [r for r in all_rows if r["split"] == "train"]
    val_rows = [r for r in all_rows if r["split"] == "val"]
    cal_rows = [r for r in all_rows if r["split"] == "calibration"]
    non_test_rows = train_rows + val_rows + cal_rows
    assert all(r["split"] != "test" for r in non_test_rows)

    caches = ensure_precomputed_caches(non_test_rows)
    shortcut_soft = shortcut_audit_on_cache(non_test_rows, caches["soft_gray"], "soft_gray")
    shortcut_otsu = shortcut_audit_on_cache(non_test_rows, caches["otsu_binary"], "otsu_binary")
    assert shortcut_otsu["val_roc_auc_scalar_shortcut_check"] <= 0.65, f"Unexpected shortcut on otsu_binary: {shortcut_otsu}"
    print("Shortcut checks:", json.dumps([shortcut_soft, shortcut_otsu]), flush=True)

    candidates: list[dict] = []
    # 1. Fast frozen-backbone regularized linear probes across 3 distinct architectures
    for cid, arch in (
        ("convnext_tiny_linear__otsu_binary", "convnext_tiny_linear"),
        ("resnet34_linear__otsu_binary", "resnet34_linear"),
        ("efficientnet_b0_linear__otsu_binary", "efficientnet_b0_linear"),
    ):
        candidates.append(train_frozen_linear_candidate(cid, arch, train_rows, val_rows, caches["otsu_binary"], device))

    # 2. Fine-tuned CNN candidates (resuming already completed checkpoints when present)
    cnn_specs = [
        ("efficientnet_b0__otsu_binary", "efficientnet_b0", 2e-4, 5e-2, 0.45, 6, 3),
        ("resnet34__otsu_binary", "resnet34", 2e-4, 5e-2, 0.45, 4, 2),
        ("convnext_tiny__otsu_binary", "convnext_tiny", 1.5e-4, 5e-2, 0.45, 4, 2),
    ]
    for cid, arch, lr, wd, dp, ep, pat in cnn_specs:
        candidates.append(train_cnn_candidate(cid, arch, caches["otsu_binary"], train_rows, val_rows, lr, wd, dp, ep, pat, device))

    # Select winner purely on validation split (ROC-AUC, tie-break lowest Brier)
    winner = max(candidates, key=lambda r: (r["val_roc_auc"], -r["val_brier"]))
    print(f"Selected winner strictly on val: {winner['candidate_id']} (val_auc={winner['val_roc_auc']})", flush=True)

    # Calibrate & pick operating threshold ONLY on dedicated held-out 'calibration' split (6 unseen signers)
    win_ckpt = torch.load(ROOT / winner["ckpt_path"], map_location="cpu", weights_only=False)
    win_model = build_candidate_model(winner["arch"], dropout=win_ckpt["dropout"]).to(device)
    win_model.load_state_dict(win_ckpt["model_state_dict"])

    cal_ds = CachedOtsuSignatureDataset(cal_rows, caches["otsu_binary"], augment=False, seed=SEED)
    cal_loader = DataLoader(cal_ds, batch_size=32, shuffle=False, num_workers=0)
    cal_logits, cal_labels = predict_logits(win_model, cal_loader, device)

    cal_uncal = compute_split_metrics(cal_logits, cal_labels, temp=1.0)
    temp = fit_temperature(cal_logits, cal_labels)
    cal_temp = compute_split_metrics(cal_logits, cal_labels, temp=temp)

    cal_signers = sorted({r["signer_id"] for r in cal_rows})
    cal_signer_arr = np.array([r["signer_id"] for r in cal_rows])
    loocv_probs = np.zeros(len(cal_rows), dtype=np.float32)
    for sig in cal_signers:
        hold_mask = cal_signer_arr == sig
        fit_mask = ~hold_mask
        t_fold = fit_temperature(cal_logits[fit_mask], cal_labels[fit_mask])
        loocv_probs[hold_mask] = torch.softmax(torch.tensor(cal_logits[hold_mask] / t_fold, dtype=torch.float32), dim=1)[:, 1].numpy()
    loocv_ece, loocv_brier, _ = compute_ece(loocv_probs, cal_labels)

    best_ckpt_out = EXP_DIR / "best_signature_v2.pt"
    torch.save(
        {
            "model_name": f"{winner['arch']}-SingleSignature-V2",
            "model_version": "0.2.0-sig-v2",
            "candidate_id": winner["candidate_id"],
            "arch": winner["arch"],
            "preprocessing_mode": "otsu_binary",
            "canvas_size": list(SIGNATURE_V2_CANVAS_SIZE),
            "dropout": win_ckpt["dropout"],
            "best_epoch": winner["hyperparams"]["best_epoch"],
            "labels": {0: "genuine", 1: "forged"},
            "temperature": float(temp),
            "cal_tau_eer": float(cal_temp["tau_eer"]),
            "inconclusive_band": 0.12,
            "calibration_metrics_in_sample": cal_temp,
            "calibration_loocv_ece": loocv_ece,
            "calibration_loocv_brier": loocv_brier,
            "manifest_sha256": sha256_file(MANIFEST_PATH),
            "seed": SEED,
            "torch_version": torch.__version__,
            "torchvision_version": torchvision.__version__,
            "model_state_dict": win_ckpt["model_state_dict"],
        },
        best_ckpt_out,
    )

    report = {
        "seed": SEED,
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "manifest_path": MANIFEST_PATH.relative_to(ROOT).as_posix(),
        "manifest_sha256": sha256_file(MANIFEST_PATH),
        "test_set_untouched": True,
        "split_sizes_used": {"train": len(train_rows), "val": len(val_rows), "calibration": len(cal_rows)},
        "shortcut_checks": [shortcut_soft, shortcut_otsu],
        "rejected_preprocessing": {
            "mode": "soft_gray",
            "reason": f"Rejected because scalar intensity summary stats yielded val ROC-AUC {shortcut_soft['val_roc_auc_scalar_shortcut_check']} (CEDAR L-vs-P scanner artifact).",
        },
        "candidates": candidates,
        "selected_winner_on_val": winner["candidate_id"],
        "winner_checkpoint": best_ckpt_out.relative_to(ROOT).as_posix(),
        "winner_checkpoint_sha256": sha256_file(best_ckpt_out),
        "calibration_split_assessment": {
            "uncalibrated": cal_uncal,
            "temperature_scaled": {"temperature": round(temp, 4), **cal_temp},
            "loocv_6signer_ece": loocv_ece,
            "loocv_6signer_brier": loocv_brier,
        },
    }
    report_path = EXP_DIR / "training_comparison_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"DONE. Winner={winner['candidate_id']} val_auc={winner['val_roc_auc']} "
        f"T={round(temp, 4)} cal_tau_eer={cal_temp['tau_eer']} cal_loocv_ece={loocv_ece}",
        flush=True,
    )


if __name__ == "__main__":
    main()
