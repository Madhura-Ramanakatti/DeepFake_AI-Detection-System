"""Phase 2 (v2): Verify signature datasets and build a 4-way signer-disjoint manifest.

Audits local signature sources (`datasets/raw/t0kii_signatures` and
`datasets/raw/sigdetect_verify_flow`) without downloading extra data, without
modifying handwriting files, and without touching existing checkpoints.

Creates `datasets/prepared/signatures_single_v2/manifest.csv` and
`datasets/prepared/signatures_single_v2/preparation_summary.json` with strictly
signer-disjoint train / val / calibration / test splits and exhaustive pre-split
exact and near-duplicate verification.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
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

RAW_TOKII_DIR = ROOT / "datasets" / "raw" / "t0kii_signatures"
RAW_SIGDETECT_DIR = ROOT / "datasets" / "raw" / "sigdetect_verify_flow" / "data"
OUT_DIR = ROOT / "datasets" / "prepared" / "signatures_single_v2"
SEED = 42
NEAR_DUP_DHASH_THRESHOLD = 8


def safe_resolve_gray_l(img: Image.Image) -> Image.Image:
    """Resolve palette ('P') and alpha ('RGBA'/'LA'/'P+transparency') safely to L."""
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(bg, rgba).convert("L")
    return img.convert("L")


def dhash256_words(img_l: Image.Image) -> tuple[int, np.ndarray]:
    """Compute a 256-bit (17x16) gradient dHash and 4 uint64 words for fast Hamming checks."""
    g = img_l.resize((17, 16), Image.Resampling.BILINEAR)
    arr = np.asarray(g, dtype=np.int16)
    bits_bool = (arr[:, 1:] > arr[:, :-1]).ravel()  # 256 bits
    packed = np.packbits(bits_bool.astype(np.uint8), bitorder="big")
    words = np.frombuffer(packed.tobytes(), dtype=">u8").astype(np.uint64)
    full_int = int.from_bytes(packed.tobytes(), "big")
    return full_int, words


def find_near_dups(records: list[dict], word_key: str, threshold: int = 8) -> list[dict]:
    """Exhaustively check all N*(N-1)/2 pairs for dHash Hamming distance <= threshold."""
    n = len(records)
    words = np.stack([r[word_key] for r in records], axis=0)  # (N, 4) uint64
    hits: list[dict] = []
    # Vectorized popcount via byte LUT
    lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    for i in range(n - 1):
        xor_bytes = np.bitwise_xor(words[i], words[i + 1 :]).view(np.uint8).reshape(-1, 32)
        dists = lut[xor_bytes].sum(axis=1)
        idxs = np.where(dists <= threshold)[0]
        for offset in idxs:
            j = i + 1 + int(offset)
            hits.append(
                {
                    "a_sample_id": records[i]["sample_id"],
                    "a_signer_id": records[i]["signer_id"],
                    "a_label": records[i]["label"],
                    "b_sample_id": records[j]["sample_id"],
                    "b_signer_id": records[j]["signer_id"],
                    "b_label": records[j]["label"],
                    "hamming_dist": int(dists[offset]),
                }
            )
    return hits


def audit_sigdetect_exclusion() -> dict:
    """Verify why Mels22/SigDetectVerifyFlow is excluded from single-image classification."""
    parquets = sorted(RAW_SIGDETECT_DIR.glob("*.parquet"))
    if not parquets:
        return {"present": False, "excluded": True, "reason": "No parquet files found locally."}

    total_rows = 0
    bytes_roles: dict[str, set[int]] = defaultdict(set)
    label_counts = Counter()
    all_columns: set[str] = set()

    for pq_path in parquets:
        table = pq.read_table(pq_path, columns=["to_verify_signature", "sample_signature", "label"])
        all_columns.update(pq.ParquetFile(pq_path).schema_arrow.names)
        ver_col = table["to_verify_signature"].to_pylist()
        smp_col = table["sample_signature"].to_pylist()
        lbl_col = table["label"].to_pylist()
        total_rows += len(lbl_col)
        for v, s, lbl in zip(ver_col, smp_col, lbl_col):
            label_counts[int(lbl)] += 1
            for item in (v, s):
                b = item["bytes"] if isinstance(item, dict) else item
                h = sha256_bytes(b)
                bytes_roles[h].add(int(lbl))

    both_labels = sum(1 for roles in bytes_roles.values() if len(roles) > 1)
    only_0 = sum(1 for roles in bytes_roles.values() if roles == {0})
    only_1 = sum(1 for roles in bytes_roles.values() if roles == {1})

    return {
        "dataset_id": "Mels22/SigDetectVerifyFlow",
        "local_path": str(RAW_SIGDETECT_DIR),
        "parquet_files": [p.name for p in parquets],
        "schema_columns": sorted(all_columns),
        "total_pair_rows": total_rows,
        "pair_label_counts": {str(k): int(v) for k, v in sorted(label_counts.items())},
        "unique_signature_images": len(bytes_roles),
        "images_appearing_in_both_genuine_and_forged_pairs": both_labels,
        "images_only_in_genuine_pairs_label0": only_0,
        "images_only_in_forged_pairs_label1": only_1,
        "has_signer_ids": False,
        "has_single_image_genuine_forged_labels": False,
        "excluded": True,
        "exclusion_reason": (
            "Dataset provides verification pairs only without signer_id metadata; "
            f"{both_labels} of {len(bytes_roles)} unique images appear in both label=0 and label=1 pairs, "
            "making single-image genuine/forged labels undefined without inventing labels."
        ),
    }


def main() -> None:
    pat = re.compile(r"^(original|forgeries)_(\d+)_(\d+)\.png$", re.IGNORECASE)
    pngs = sorted(RAW_TOKII_DIR.glob("*.png"))
    non_pngs = sorted([p.name for p in RAW_TOKII_DIR.iterdir() if p.is_file() and p.suffix.lower() != ".png"])

    unmatched: list[str] = []
    unusable: list[dict] = []
    records: list[dict] = []
    raw_mode_counts = Counter()

    for p in pngs:
        m = pat.match(p.name)
        if not m:
            unmatched.append(p.name)
            continue
        cls_raw = m.group(1).lower()
        wid = int(m.group(2))
        sidx = int(m.group(3))
        label = "genuine" if cls_raw == "original" else "forged"
        y = 0 if label == "genuine" else 1
        signer_id = f"cedar_w{wid:02d}"
        sample_id = f"cedar_w{wid:02d}_{label}_{sidx:02d}"

        raw_bytes = p.read_bytes()
        r_sha = sha256_bytes(raw_bytes)
        try:
            with Image.open(p) as im:
                im.load()
                raw_w, raw_h = im.size
                raw_mode = im.mode
                gray_l = safe_resolve_gray_l(im)
                raw_gray_sha = hashlib.sha256(gray_l.tobytes()).hexdigest()
                raw_dh_int, raw_dh_words = dhash256_words(gray_l)
                norm_im = normalize_signature_image(im, target_size=SIGNATURE_CANVAS_SIZE)
                norm_sha = image_pixel_sha256(norm_im)
                norm_dh_int, norm_dh_words = dhash256_words(norm_im)
        except Exception as exc:
            unusable.append({"file": p.name, "error": str(exc)})
            continue

        raw_mode_counts[f"{label}|{raw_mode}"] += 1
        records.append(
            {
                "sample_id": sample_id,
                "image_path": p.relative_to(ROOT).as_posix(),
                "label": label,
                "y": y,
                "signer_id": signer_id,
                "writer_num": wid,
                "sample_idx": sidx,
                "source": "T0KII/signatures-dataset",
                "raw_file": p.name,
                "raw_pil_mode": raw_mode,
                "raw_width": raw_w,
                "raw_height": raw_h,
                "raw_sha256": r_sha,
                "raw_gray_sha256": raw_gray_sha,
                "norm_sha256": norm_sha,
                "raw_dhash_hex": f"{raw_dh_int:064x}",
                "norm_dhash_hex": f"{norm_dh_int:064x}",
                "_raw_words": raw_dh_words,
                "_norm_words": norm_dh_words,
            }
        )

    # 1. Pre-split exact & near-duplicate audit across all valid records
    by_raw_sha = defaultdict(list)
    by_raw_gray_sha = defaultdict(list)
    by_norm_sha = defaultdict(list)
    for r in records:
        by_raw_sha[r["raw_sha256"]].append(r)
        by_raw_gray_sha[r["raw_gray_sha256"]].append(r)
        by_norm_sha[r["norm_sha256"]].append(r)

    exact_raw_dup_groups = [[x["sample_id"] for x in grp] for grp in by_raw_sha.values() if len(grp) > 1]
    exact_gray_dup_groups = [[x["sample_id"] for x in grp] for grp in by_raw_gray_sha.values() if len(grp) > 1]
    exact_norm_dup_groups = [[x["sample_id"] for x in grp] for grp in by_norm_sha.values() if len(grp) > 1]

    raw_near_dups = find_near_dups(records, "_raw_words", threshold=NEAR_DUP_DHASH_THRESHOLD)
    norm_near_dups = find_near_dups(records, "_norm_words", threshold=NEAR_DUP_DHASH_THRESHOLD)

    cross_signer_raw_near = [h for h in raw_near_dups if h["a_signer_id"] != h["b_signer_id"]]
    cross_signer_norm_near = [h for h in norm_near_dups if h["a_signer_id"] != h["b_signer_id"]]

    # If any cross-signer near-dups existed, we'd cluster writers; verify none exist here
    assert len(cross_signer_raw_near) == 0, f"Unexpected cross-signer raw near-dups: {cross_signer_raw_near[:3]}"
    assert len(cross_signer_norm_near) == 0, f"Unexpected cross-signer norm near-dups: {cross_signer_norm_near[:3]}"

    # 2. Build 4-way strictly signer-disjoint split (seed=42)
    # Note: seed=42 order preserves the exact 12-writer sealed test set (writers[43:])
    # while dividing writers[:43] cleanly into 31 train / 6 val / 6 calibration.
    writers = sorted({r["writer_num"] for r in records})
    rng = random.Random(SEED)
    rng.shuffle(writers)

    split_writers = {
        "train": sorted(writers[:31]),
        "val": sorted(writers[31:37]),
        "calibration": sorted(writers[37:43]),
        "test": sorted(writers[43:]),
    }

    writer_to_split = {}
    for sp, wlist in split_writers.items():
        for w in wlist:
            writer_to_split[w] = sp

    for r in records:
        r["split"] = writer_to_split[r["writer_num"]]

    # 3. Verify zero cross-split leakage across all 6 split pairs
    split_names = ("train", "val", "calibration", "test")
    cross_split_checks: dict[str, dict[str, int]] = {}
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            s1, s2 = split_names[i], split_names[j]
            r1 = [r for r in records if r["split"] == s1]
            r2 = [r for r in records if r["split"] == s2]
            cross_split_checks[f"{s1}__{s2}"] = {
                "signer_overlap": len({r["signer_id"] for r in r1} & {r["signer_id"] for r in r2}),
                "raw_sha256_overlap": len({r["raw_sha256"] for r in r1} & {r["raw_sha256"] for r in r2}),
                "raw_gray_sha256_overlap": len({r["raw_gray_sha256"] for r in r1} & {r["raw_gray_sha256"] for r in r2}),
                "norm_sha256_overlap": len({r["norm_sha256"] for r in r1} & {r["norm_sha256"] for r in r2}),
                "raw_dhash_le8_overlap": sum(
                    1
                    for h in raw_near_dups
                    if {writer_to_split[int(h["a_signer_id"].split("w")[1])], writer_to_split[int(h["b_signer_id"].split("w")[1])]}
                    == {s1, s2}
                ),
                "norm_dhash_le8_overlap": sum(
                    1
                    for h in norm_near_dups
                    if {writer_to_split[int(h["a_signer_id"].split("w")[1])], writer_to_split[int(h["b_signer_id"].split("w")[1])]}
                    == {s1, s2}
                ),
            }

    # Counts by split, class, signer, source
    counts_by_split_class = {sp: Counter() for sp in split_names}
    signers_per_split_counts: dict[str, dict[str, dict[str, int]]] = {sp: {} for sp in split_names}
    for r in records:
        sp = r["split"]
        lbl = r["label"]
        sig = r["signer_id"]
        counts_by_split_class[sp][lbl] += 1
        if sig not in signers_per_split_counts[sp]:
            signers_per_split_counts[sp][sig] = {"genuine": 0, "forged": 0, "total": 0}
        signers_per_split_counts[sp][sig][lbl] += 1
        signers_per_split_counts[sp][sig]["total"] += 1

    # Write manifest.csv and preparation_summary.json
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT_DIR / "manifest.csv"
    fieldnames = [
        "sample_id",
        "image_path",
        "label",
        "y",
        "signer_id",
        "source",
        "split",
        "raw_file",
        "raw_pil_mode",
        "raw_width",
        "raw_height",
        "raw_sha256",
        "raw_gray_sha256",
        "norm_sha256",
        "raw_dhash_hex",
        "norm_dhash_hex",
    ]
    sorted_records = sorted(
        records, key=lambda r: (split_names.index(r["split"]), r["writer_num"], r["y"], r["sample_idx"])
    )
    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in sorted_records:
            writer.writerow({k: r[k] for k in fieldnames})

    excluded_info = audit_sigdetect_exclusion()

    summary = {
        "seed": SEED,
        "manifest_path": manifest_path.relative_to(ROOT).as_posix(),
        "sources_included": [
            {
                "dataset_id": "T0KII/signatures-dataset",
                "local_path": RAW_TOKII_DIR.relative_to(ROOT).as_posix(),
                "total_pngs": len(pngs),
                "non_png_files": non_pngs,
                "unmatched_pngs": unmatched,
                "unusable_or_corrupt": unusable,
                "valid_records": len(records),
                "unique_signers": len(writers),
                "raw_pil_mode_by_class": {k: int(v) for k, v in sorted(raw_mode_counts.items())},
                "ai_generated_signatures_present": False,
                "forgery_type": "human skilled forgery (CEDAR)",
            }
        ],
        "sources_excluded": [excluded_info],
        "split_strategy": {
            "method": "Strictly signer-disjoint 4-way split (train / val / calibration / test), seed=42",
            "signers_per_split": {sp: len(split_writers[sp]) for sp in split_names},
            "signer_ids_by_split": {sp: [f"cedar_w{w:02d}" for w in split_writers[sp]] for sp in split_names},
            "test_set_sealed": True,
        },
        "counts_by_split_and_class": {
            sp: {
                "genuine": int(counts_by_split_class[sp]["genuine"]),
                "forged": int(counts_by_split_class[sp]["forged"]),
                "total": int(counts_by_split_class[sp]["genuine"] + counts_by_split_class[sp]["forged"]),
            }
            for sp in split_names
        },
        "per_signer_balance_summary": {
            sp: {
                "num_signers": len(signers_per_split_counts[sp]),
                "min_images_per_signer": min(v["total"] for v in signers_per_split_counts[sp].values()),
                "max_images_per_signer": max(v["total"] for v in signers_per_split_counts[sp].values()),
                "all_24_genuine_24_forged": all(
                    v["genuine"] == 24 and v["forged"] == 24 for v in signers_per_split_counts[sp].values()
                ),
            }
            for sp in split_names
        },
        "duplicate_and_near_duplicate_audit_pre_split": {
            "exact_raw_sha256_duplicate_groups": exact_raw_dup_groups,
            "exact_raw_gray_sha256_duplicate_groups": exact_gray_dup_groups,
            "exact_norm_sha256_duplicate_groups": exact_norm_dup_groups,
            "raw_dhash_le8_pairs_total": len(raw_near_dups),
            "raw_dhash_le8_cross_signer_pairs": len(cross_signer_raw_near),
            "norm_dhash_le8_pairs_total": len(norm_near_dups),
            "norm_dhash_le8_cross_signer_pairs": len(cross_signer_norm_near),
            "within_split_norm_near_dups_or_exact_norm": norm_near_dups,
            "within_split_raw_near_dups": raw_near_dups,
        },
        "cross_split_leakage_verification": cross_split_checks,
        "manifest_size_bytes": manifest_path.stat().st_size,
    }

    summary_path = OUT_DIR / "preparation_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps({k: v for k, v in summary.items() if k != "sources_excluded"}, indent=2))
    print("SigDetect excluded:", excluded_info["exclusion_reason"])


if __name__ == "__main__":
    main()
