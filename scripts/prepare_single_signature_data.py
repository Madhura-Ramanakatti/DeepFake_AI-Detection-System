"""Phase 2: Prepare strictly signer-disjoint single-image signature splits from T0KII/CEDAR.

Uses ONLY local datasets/raw/t0kii_signatures/ (2,640 images across 55 signers).
Splits by signer ID BEFORE any preprocessing, normalizes deterministically to
224x224 grayscale PNGs via backend.app.preprocessing.normalize_signature_image
(neutralizing raw PIL 'P' vs 'L' vs 'RGBA' mode shortcuts), and verifies zero
signer, exact-hash, or near-duplicate leakage across train/val/test.
"""

from __future__ import annotations

import csv
import json
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.preprocessing import (  # noqa: E402
    SIGNATURE_CANVAS_SIZE,
    image_pixel_sha256,
    normalize_signature_image,
    sha256_bytes,
)

RAW_DIR = ROOT / "datasets" / "raw" / "t0kii_signatures"
OUT_DIR = ROOT / "datasets" / "prepared" / "signatures_single"
SEED = 42


def dhash16(img: Image.Image) -> int:
    g = img.convert("L").resize((17, 16), Image.Resampling.BILINEAR)
    arr = np.asarray(g, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = 0
    for v in diff.ravel():
        bits = (bits << 1) | int(bool(v))
    return bits


def hamming256(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def main() -> None:
    pat = re.compile(r"^(original|forgeries)_(\d+)_(\d+)\.png$", re.IGNORECASE)
    by_writer: dict[int, list[tuple[str, int, Path]]] = defaultdict(list)

    for p in sorted(RAW_DIR.glob("*.png")):
        m = pat.match(p.name)
        if not m:
            continue
        cls_raw = m.group(1).lower()
        wid = int(m.group(2))
        sidx = int(m.group(3))
        label = "genuine" if cls_raw == "original" else "forged"
        by_writer[wid].append((label, sidx, p))

    # 1. Define strict signer-disjoint split BEFORE touching/fitting preprocessing
    writers = sorted(by_writer.keys())
    rng = random.Random(SEED)
    rng.shuffle(writers)

    split_writers = {
        "train": sorted(writers[:35]),
        "val": sorted(writers[35:43]),
        "test": sorted(writers[43:]),
    }

    assert not (set(split_writers["train"]) & set(split_writers["val"]))
    assert not (set(split_writers["train"]) & set(split_writers["test"]))
    assert not (set(split_writers["val"]) & set(split_writers["test"]))

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    meta_rows: list[dict] = []
    removed_unusable: list[dict] = []
    raw_hashes_by_split: dict[str, set[str]] = defaultdict(set)
    norm_hashes_by_split: dict[str, set[str]] = defaultdict(set)
    dhashes_by_split: dict[str, list[tuple[str, int, str, int]]] = defaultdict(list)
    counts = defaultdict(lambda: Counter())

    for split_name, wlist in split_writers.items():
        for lbl in ("genuine", "forged"):
            (OUT_DIR / split_name / lbl).mkdir(parents=True, exist_ok=True)

        for wid in wlist:
            for label, sidx, raw_p in sorted(by_writer[wid], key=lambda x: (x[0], x[1])):
                raw_bytes = raw_p.read_bytes()
                r_sha = sha256_bytes(raw_bytes)
                try:
                    with Image.open(raw_p) as im:
                        im.load()
                        raw_w, raw_h = im.size
                        raw_mode = im.mode
                        gray_raw = np.asarray(im.convert("L"), dtype=np.float32)
                        raw_blur = float(np.var(cv2.Laplacian(gray_raw, cv2.CV_32F)))
                        norm_im = normalize_signature_image(im, target_size=SIGNATURE_CANVAS_SIZE)
                except Exception as exc:
                    removed_unusable.append({"file": raw_p.name, "error": str(exc)})
                    continue

                n_sha = image_pixel_sha256(norm_im)
                dh = dhash16(norm_im)
                norm_arr = np.asarray(norm_im, dtype=np.uint8)
                ink_cov = float(np.mean(norm_arr < 128))

                out_name = f"w{wid:02d}_{label}_{sidx:02d}.png"
                rel_path = f"{split_name}/{label}/{out_name}"
                norm_im.save(OUT_DIR / rel_path, format="PNG")

                raw_hashes_by_split[split_name].add(r_sha)
                norm_hashes_by_split[split_name].add(n_sha)
                dhashes_by_split[split_name].append((out_name, wid, label, dh))
                counts[split_name][label] += 1

                meta_rows.append(
                    {
                        "sample_id": f"cedar_w{wid:02d}_{label}_{sidx:02d}",
                        "signer_id": f"cedar_w{wid:02d}",
                        "split": split_name,
                        "label": label,
                        "y": 0 if label == "genuine" else 1,
                        "source_dataset": "T0KII/signatures-dataset",
                        "raw_file": raw_p.name,
                        "raw_mode": raw_mode,
                        "raw_width": raw_w,
                        "raw_height": raw_h,
                        "raw_blur_var": round(raw_blur, 2),
                        "norm_ink_cov": round(ink_cov, 5),
                        "raw_sha256": r_sha,
                        "norm_sha256": n_sha,
                        "rel_path": rel_path,
                    }
                )

    # Check exact & near-duplicate overlap across splits
    cross_split_raw_overlap = {
        "train_val": len(raw_hashes_by_split["train"] & raw_hashes_by_split["val"]),
        "train_test": len(raw_hashes_by_split["train"] & raw_hashes_by_split["test"]),
        "val_test": len(raw_hashes_by_split["val"] & raw_hashes_by_split["test"]),
    }
    cross_split_norm_overlap = {
        "train_val": len(norm_hashes_by_split["train"] & norm_hashes_by_split["val"]),
        "train_test": len(norm_hashes_by_split["train"] & norm_hashes_by_split["test"]),
        "val_test": len(norm_hashes_by_split["val"] & norm_hashes_by_split["test"]),
    }

    near_dups_cross_split = []
    splits = ("train", "val", "test")
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            s1, s2 = splits[i], splits[j]
            for n1, w1, l1, h1 in dhashes_by_split[s1]:
                for n2, w2, l2, h2 in dhashes_by_split[s2]:
                    dist = hamming256(h1, h2)
                    if dist <= 8:
                        near_dups_cross_split.append(
                            {
                                "split_a": s1,
                                "file_a": n1,
                                "split_b": s2,
                                "file_b": n2,
                                "dhash_hamming": dist,
                            }
                        )

    # Write metadata CSV
    meta_csv = OUT_DIR / "metadata.csv"
    with meta_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(meta_rows[0].keys()))
        writer.writeheader()
        writer.writerows(meta_rows)

    summary = {
        "seed": SEED,
        "source_dataset": "T0KII/signatures-dataset (datasets/raw/t0kii_signatures)",
        "total_images": len(meta_rows),
        "removed_or_unusable_count": len(removed_unusable),
        "removed_or_unusable": removed_unusable,
        "signers_per_split": {k: len(v) for k, v in split_writers.items()},
        "signer_ids_by_split": {k: [f"cedar_w{w:02d}" for w in v] for k, v in split_writers.items()},
        "counts_by_split_and_class": {k: dict(v) for k, v in counts.items()},
        "cross_split_signer_overlap": 0,
        "cross_split_raw_sha256_overlap": cross_split_raw_overlap,
        "cross_split_norm_sha256_overlap": cross_split_norm_overlap,
        "cross_split_norm_dhash_le8_count": len(near_dups_cross_split),
        "cross_split_norm_dhash_le8_examples": near_dups_cross_split[:10],
        "unique_norm_hashes": len({r["norm_sha256"] for r in meta_rows}),
    }
    (OUT_DIR / "preparation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
