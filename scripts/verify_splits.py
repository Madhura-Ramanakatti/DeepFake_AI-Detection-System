"""Verify writer/signer mutual exclusivity and duplicate isolation across splits."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PREP_DIR = ROOT / "datasets" / "prepared"


def verify_handwriting() -> dict:
    meta_path = PREP_DIR / "handwriting" / "metadata.csv"
    writers_by_split: dict[str, set[str]] = defaultdict(set)
    hashes_by_split: dict[str, set[str]] = defaultdict(set)
    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    with meta_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sp = row["split"]
            lbl = row["label"]
            counts[sp][lbl] += 1
            writers_by_split[sp].add(row["writer_id"])
            hashes_by_split[sp].add(row["norm_sha256"])

    ohs_train = {w for w in writers_by_split["train"] if w.startswith("ohs_")}
    ohs_val = {w for w in writers_by_split["val"] if w.startswith("ohs_")}
    ohs_test = {w for w in writers_by_split["test"] if w.startswith("ohs_")}

    assert not (ohs_train & ohs_val), "OpenHand writer leakage: train & val"
    assert not (ohs_train & ohs_test), "OpenHand writer leakage: train & test"
    assert not (ohs_val & ohs_test), "OpenHand writer leakage: val & test"

    penpal_in_tvt = any(
        w.startswith("penpal_")
        for sp in ("train", "val", "test")
        for w in writers_by_split[sp]
    )
    assert not penpal_in_tvt, "Penpal leaked into train/val/test"

    return {
        "counts_by_split_and_label": {k: dict(v) for k, v in counts.items()},
        "ohs_writer_overlap_train_val": len(ohs_train & ohs_val),
        "ohs_writer_overlap_train_test": len(ohs_train & ohs_test),
        "ohs_writer_overlap_val_test": len(ohs_val & ohs_test),
        "cross_split_norm_hash_overlap_train_test": len(
            hashes_by_split["train"] & hashes_by_split["test"]
        ),
    }


def verify_signature_csv(prefix: str, id_col: str) -> dict:
    sig_dir = PREP_DIR / "signatures"
    ids_by_split: dict[str, set[str]] = defaultdict(set)
    paths_by_split: dict[str, set[str]] = defaultdict(set)
    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for sp in ("train", "val", "test"):
        p = sig_dir / f"{prefix}_{sp}.csv"
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                ids_by_split[sp].add(row[id_col])
                paths_by_split[sp].add(row["ref_path"])
                paths_by_split[sp].add(row["query_path"])
                lbl = "genuine" if row["is_forgery"] == "0" else "forged"
                counts[sp][lbl] += 1

    assert not (ids_by_split["train"] & ids_by_split["val"]), f"{prefix} id leak train-val"
    assert not (ids_by_split["train"] & ids_by_split["test"]), f"{prefix} id leak train-test"
    assert not (ids_by_split["val"] & ids_by_split["test"]), f"{prefix} id leak val-test"
    assert not (paths_by_split["train"] & paths_by_split["val"]), f"{prefix} path leak train-val"
    assert not (paths_by_split["train"] & paths_by_split["test"]), f"{prefix} path leak train-test"
    assert not (paths_by_split["val"] & paths_by_split["test"]), f"{prefix} path leak val-test"

    return {
        "counts_by_split": {k: dict(v) for k, v in counts.items()},
        "unique_ids_per_split": {k: len(v) for k, v in ids_by_split.items()},
        "unique_images_per_split": {k: len(v) for k, v in paths_by_split.items()},
        "cross_split_image_overlap": 0,
    }


def main() -> None:
    report = {
        "handwriting": verify_handwriting(),
        "t0kii_signatures": verify_signature_csv("pairs_t0kii", "writer_id"),
        "sigdetect_signatures": verify_signature_csv("pairs_sigdetect", "cluster_id"),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
