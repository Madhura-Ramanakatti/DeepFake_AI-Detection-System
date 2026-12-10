"""Download and prepare approved Phase 5 datasets with strict identity splits.

Approved datasets:
- Teklia/IAM-line (human handwriting; built-in RWTH writer-disjoint splits)
- to-be/OpenHand-Synth (synthetic handwriting; streamed, English single-line, re-split by writer_id)
- breitburg/penpal (synthetic handwriting; streamed, reserved 100% for unseen_source_test)
- T0KII/signatures-dataset (CEDAR signatures; split strictly by writer_id 1..55)
- Mels22/SigDetectVerifyFlow (signature pairs; column-projected/streamed, deduplicated, cluster-split)

Excluded datasets (not downloaded):
- hsinmin/HanSig (missing explicit open-source license file)
- 570Www/AI-Generated-Handwriting-Detection (unverified URL/terms)
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from PIL import Image

from preprocessing_utils import (
    dir_size_bytes,
    image_pixel_sha256,
    normalize_handwriting_image,
    normalize_signature_image,
    sha256_bytes,
)

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "datasets" / "raw"
PREP_DIR = ROOT / "datasets" / "prepared"
SEED = 42


def get_repo_revisions(repos: list[str]) -> dict[str, str]:
    api = HfApi()
    revisions: dict[str, str] = {}
    for repo in repos:
        info = api.dataset_info(repo)
        revisions[repo] = info.sha or "unknown"
    return revisions


def prepare_handwriting(revisions: dict[str, str]) -> dict:
    hw_dir = PREP_DIR / "handwriting"
    hw_dir.mkdir(parents=True, exist_ok=True)
    rows_meta: list[dict] = []
    seen_norm_hashes: dict[str, set[str]] = defaultdict(set)
    dedup_counts = defaultdict(int)

    # 1. Teklia/IAM-line (full download ~266 MB; already RWTH writer-disjoint)
    iam_cache = RAW_DIR / "iam_line"
    iam_cache.mkdir(parents=True, exist_ok=True)
    iam_ds = load_dataset("Teklia/IAM-line", cache_dir=str(iam_cache))
    iam_split_map = {"train": "train", "validation": "val", "test": "test"}
    iam_counts = {}

    for hf_split, target_split in iam_split_map.items():
        out_dir = hw_dir / target_split / "human"
        out_dir.mkdir(parents=True, exist_ok=True)
        count = 0
        for idx, ex in enumerate(iam_ds[hf_split]):
            norm_img = normalize_handwriting_image(ex["image"], target_height=128)
            nhash = image_pixel_sha256(norm_img)
            if nhash in seen_norm_hashes[f"iam_{target_split}"]:
                dedup_counts["iam_line_dups"] += 1
                continue
            seen_norm_hashes[f"iam_{target_split}"].add(nhash)
            fname = f"iam_{target_split}_{idx:05d}.png"
            norm_img.save(out_dir / fname, format="PNG")
            rows_meta.append(
                {
                    "sample_id": f"iam_{target_split}_{idx:05d}",
                    "split": target_split,
                    "label": "human",
                    "source_dataset": "Teklia/IAM-line",
                    "revision": revisions["Teklia/IAM-line"],
                    "writer_id": f"iam_rwth_{target_split}",
                    "text_sha256": sha256_bytes(ex["text"].encode("utf-8")),
                    "norm_sha256": nhash,
                    "width": norm_img.width,
                    "height": norm_img.height,
                    "rel_path": f"{target_split}/human/{fname}",
                }
            )
            count += 1
        iam_counts[target_split] = count

    # 2. to-be/OpenHand-Synth (streamed, English single-line only, re-split by writer_id)
    ohs_raw_dir = RAW_DIR / "openhand_synth"
    ohs_raw_dir.mkdir(parents=True, exist_ok=True)
    ohs_candidates_by_writer: dict[int, list[dict]] = defaultdict(list)
    ohs_stream_checked = 0
    ohs_kept = 0
    seen_ohs_text = set()

    for hf_split in ("train", "validation", "test"):
        stream = load_dataset(
            "to-be/OpenHand-Synth", split=hf_split, streaming=True
        )
        for ex in stream:
            ohs_stream_checked += 1
            text = (ex.get("text") or "").strip()
            if ex.get("language") != "eng" or not text or "\n" in text:
                continue
            tkey = (ex.get("writer_id"), text)
            if tkey in seen_ohs_text:
                dedup_counts["openhand_dups"] += 1
                continue
            seen_ohs_text.add(tkey)
            # Store normalized PNG bytes in memory up to 14,000 candidates
            norm_img = normalize_handwriting_image(ex["image"], target_height=128)
            buf = io.BytesIO()
            norm_img.save(buf, format="PNG")
            wid = int(ex["writer_id"])
            ohs_candidates_by_writer[wid].append(
                {
                    "png_bytes": buf.getvalue(),
                    "width": norm_img.width,
                    "height": norm_img.height,
                    "norm_sha256": image_pixel_sha256(norm_img),
                    "text_sha256": sha256_bytes(text.encode("utf-8")),
                    "writer_id": f"ohs_w{wid}",
                }
            )
            ohs_kept += 1
            if ohs_kept >= 14000:
                break
        if ohs_kept >= 14000:
            break

    # Partition OpenHand-Synth writers strictly mutually exclusively (62.5% / 9.5% / 28%)
    rng = random.Random(SEED)
    ohs_writers = sorted(ohs_candidates_by_writer.keys())
    rng.shuffle(ohs_writers)
    n_w = len(ohs_writers)
    n_train_w = max(1, int(round(n_w * 0.625)))
    n_val_w = max(1, int(round(n_w * 0.095)))
    writer_split_map = {}
    for w in ohs_writers[:n_train_w]:
        writer_split_map[w] = "train"
    for w in ohs_writers[n_train_w : n_train_w + n_val_w]:
        writer_split_map[w] = "val"
    for w in ohs_writers[n_train_w + n_val_w :]:
        writer_split_map[w] = "test"

    ohs_by_split: dict[str, list[dict]] = defaultdict(list)
    for wid, items in ohs_candidates_by_writer.items():
        ohs_by_split[writer_split_map[wid]].extend(items)

    ohs_counts = {}
    ohs_writers_per_split = {}
    for split_name in ("train", "val", "test"):
        target_cap = iam_counts[split_name]
        pool = ohs_by_split[split_name]
        rng.shuffle(pool)
        selected = pool[:target_cap]
        out_dir = hw_dir / split_name / "synthetic"
        out_dir.mkdir(parents=True, exist_ok=True)
        used_writers = set()
        for idx, item in enumerate(selected):
            fname = f"ohs_{split_name}_{idx:05d}.png"
            (out_dir / fname).write_bytes(item["png_bytes"])
            used_writers.add(item["writer_id"])
            rows_meta.append(
                {
                    "sample_id": f"ohs_{split_name}_{idx:05d}",
                    "split": split_name,
                    "label": "synthetic",
                    "source_dataset": "to-be/OpenHand-Synth",
                    "revision": revisions["to-be/OpenHand-Synth"],
                    "writer_id": item["writer_id"],
                    "text_sha256": item["text_sha256"],
                    "norm_sha256": item["norm_sha256"],
                    "width": item["width"],
                    "height": item["height"],
                    "rel_path": f"{split_name}/synthetic/{fname}",
                }
            )
        ohs_counts[split_name] = len(selected)
        ohs_writers_per_split[split_name] = len(used_writers)

    # Save streamed manifest note in raw folder
    (ohs_raw_dir / "stream_summary.json").write_text(
        json.dumps(
            {
                "stream_rows_checked": ohs_stream_checked,
                "english_single_line_collected": ohs_kept,
                "unique_writers_collected": n_w,
                "selected_balanced_counts": ohs_counts,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # 3. breitburg/penpal (streamed 3,000 rows -> strictly unseen_source_test)
    penpal_raw_dir = RAW_DIR / "penpal"
    penpal_raw_dir.mkdir(parents=True, exist_ok=True)
    penpal_out = hw_dir / "unseen_source_test" / "synthetic"
    penpal_out.mkdir(parents=True, exist_ok=True)
    penpal_stream = load_dataset("breitburg/penpal", split="train", streaming=True)
    penpal_count = 0
    penpal_authors = set()
    seen_penpal_files = set()

    for idx, ex in enumerate(penpal_stream):
        if penpal_count >= 3000:
            break
        fhash = ex.get("file") or sha256_bytes((ex.get("text") or "").encode("utf-8"))
        if fhash in seen_penpal_files:
            dedup_counts["penpal_dups"] += 1
            continue
        seen_penpal_files.add(fhash)
        norm_img = normalize_handwriting_image(ex["preview"], target_height=128)
        fname = f"penpal_unseen_{penpal_count:05d}.png"
        norm_img.save(penpal_out / fname, format="PNG")
        aid = int(ex["author"])
        penpal_authors.add(aid)
        rows_meta.append(
            {
                "sample_id": f"penpal_unseen_{penpal_count:05d}",
                "split": "unseen_source_test",
                "label": "synthetic",
                "source_dataset": "breitburg/penpal",
                "revision": revisions["breitburg/penpal"],
                "writer_id": f"penpal_a{aid}",
                "text_sha256": fhash,
                "norm_sha256": image_pixel_sha256(norm_img),
                "width": norm_img.width,
                "height": norm_img.height,
                "rel_path": f"unseen_source_test/synthetic/{fname}",
            }
        )
        penpal_count += 1

    (penpal_raw_dir / "stream_summary.json").write_text(
        json.dumps(
            {
                "streamed_rows_saved": penpal_count,
                "authors_covered": sorted(penpal_authors),
                "split_role": "unseen_source_test_only",
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Write handwriting metadata CSV
    meta_csv = hw_dir / "metadata.csv"
    with meta_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows_meta[0].keys()))
        writer.writeheader()
        writer.writerows(rows_meta)

    return {
        "iam_line_counts": iam_counts,
        "openhand_synth_counts": ohs_counts,
        "openhand_synth_writers_per_split": ohs_writers_per_split,
        "openhand_total_writers_collected": n_w,
        "penpal_unseen_source_count": penpal_count,
        "penpal_authors_count": len(penpal_authors),
        "dedup_counts": dict(dedup_counts),
    }


def prepare_signatures(revisions: dict[str, str]) -> dict:
    sig_dir = PREP_DIR / "signatures"
    sig_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)

    # 1. T0KII/signatures-dataset (CEDAR layout: 55 writers, 2,640 images)
    t0kii_raw = RAW_DIR / "t0kii_signatures"
    if not list(t0kii_raw.glob("*.png")):
        snapshot_download(
            repo_id="T0KII/signatures-dataset",
            repo_type="dataset",
            local_dir=str(t0kii_raw),
            allow_patterns=["*.png", "Readme.txt", "README.md"],
        )

    pat = re.compile(r"^(original|forgeries)_(\d+)_(\d+)\.png$", re.IGNORECASE)
    by_writer: dict[int, dict[str, list[Path]]] = defaultdict(lambda: {"original": [], "forgeries": []})
    for p in sorted(t0kii_raw.glob("*.png")):
        m = pat.match(p.name)
        if m:
            cls = m.group(1).lower()
            wid = int(m.group(2))
            by_writer[wid][cls].append(p)

    writers = sorted(by_writer.keys())
    rng.shuffle(writers)
    # 35 train / 8 val / 12 test (mutually exclusive)
    t0kii_split_writers = {
        "train": set(writers[:35]),
        "val": set(writers[35:43]),
        "test": set(writers[43:]),
    }

    t0kii_norm_dir = sig_dir / "t0kii_normalized"
    if t0kii_norm_dir.exists():
        shutil.rmtree(t0kii_norm_dir)
    t0kii_raw_hashes = set()
    t0kii_norm_hashes = set()
    t0kii_image_counts = defaultdict(lambda: {"genuine": 0, "forged": 0})
    t0kii_pair_counts = {}

    for split_name, wset in t0kii_split_writers.items():
        split_img_dir = t0kii_norm_dir / split_name
        split_img_dir.mkdir(parents=True, exist_ok=True)
        pair_rows = []
        ordered_writers = sorted(wset)

        for wid in ordered_writers:
            gen_paths: list[str] = []
            forg_paths: list[str] = []
            for p in by_writer[wid]["original"]:
                t0kii_raw_hashes.add(sha256_bytes(p.read_bytes()))
                with Image.open(p) as im:
                    norm = normalize_signature_image(im)
                t0kii_norm_hashes.add(image_pixel_sha256(norm))
                out_name = f"w{wid:02d}_orig_{p.stem.split('_')[-1]}.png"
                norm.save(split_img_dir / out_name, format="PNG")
                gen_paths.append(f"t0kii_normalized/{split_name}/{out_name}")
                t0kii_image_counts[split_name]["genuine"] += 1

            for p in by_writer[wid]["forgeries"]:
                t0kii_raw_hashes.add(sha256_bytes(p.read_bytes()))
                with Image.open(p) as im:
                    norm = normalize_signature_image(im)
                t0kii_norm_hashes.add(image_pixel_sha256(norm))
                out_name = f"w{wid:02d}_forg_{p.stem.split('_')[-1]}.png"
                norm.save(split_img_dir / out_name, format="PNG")
                forg_paths.append(f"t0kii_normalized/{split_name}/{out_name}")
                t0kii_image_counts[split_name]["forged"] += 1

            # Construct balanced intra-writer genuine-genuine and genuine-forged pairs (24 each per writer)
            for i in range(len(gen_paths)):
                j = (i + 1) % len(gen_paths)
                pair_rows.append(
                    {
                        "writer_id": f"cedar_w{wid:02d}",
                        "ref_path": gen_paths[i],
                        "query_path": gen_paths[j],
                        "is_forgery": 0,
                        "pair_type": "genuine_pair",
                    }
                )
                if i < len(forg_paths):
                    pair_rows.append(
                        {
                            "writer_id": f"cedar_w{wid:02d}",
                            "ref_path": gen_paths[i],
                            "query_path": forg_paths[i],
                            "is_forgery": 1,
                            "pair_type": "skilled_forgery",
                        }
                    )

        pair_csv = sig_dir / f"pairs_t0kii_{split_name}.csv"
        with pair_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(pair_rows[0].keys()))
            writer.writeheader()
            writer.writerows(pair_rows)
        t0kii_pair_counts[split_name] = len(pair_rows)

    # 2. Mels22/SigDetectVerifyFlow (download 1 train shard + 1 test shard, read ONLY signature + label columns)
    sdf_raw = RAW_DIR / "sigdetect_verify_flow"
    sdf_raw.mkdir(parents=True, exist_ok=True)
    shard_files = [
        ("train", "data/train-00000-of-00007.parquet"),
        ("test", "data/test-00000-of-00002.parquet"),
    ]
    sdf_norm_dir = sig_dir / "sigdetect_normalized"
    if sdf_norm_dir.exists():
        shutil.rmtree(sdf_norm_dir)
    sdf_norm_dir.mkdir(parents=True, exist_ok=True)

    raw_rows_read = 0
    exact_pair_dups = 0
    cedar_overlap_norm_hits = 0
    seen_pair_keys = set()
    unique_records: list[dict] = []
    saved_hash_paths: dict[str, str] = {}

    for origin_split, repo_path in shard_files:
        local_pq_candidate = sdf_raw / repo_path
        local_pq = (
            str(local_pq_candidate)
            if local_pq_candidate.exists()
            else hf_hub_download(
                repo_id="Mels22/SigDetectVerifyFlow",
                repo_type="dataset",
                filename=repo_path,
                local_dir=str(sdf_raw),
            )
        )
        table = pq.read_table(
            local_pq,
            columns=["to_verify_signature", "sample_signature", "label"],
        )
        col_query = table["to_verify_signature"].to_pylist()
        col_ref = table["sample_signature"].to_pylist()
        col_label = table["label"].to_pylist()

        for q_dict, r_dict, lbl in zip(col_query, col_ref, col_label):
            raw_rows_read += 1
            q_bytes = q_dict["bytes"]
            r_bytes = r_dict["bytes"]
            with Image.open(io.BytesIO(q_bytes)) as q_im:
                q_norm = normalize_signature_image(q_im)
            with Image.open(io.BytesIO(r_bytes)) as r_im:
                r_norm = normalize_signature_image(r_im)

            q_hash = image_pixel_sha256(q_norm)
            r_hash = image_pixel_sha256(r_norm)
            if q_hash in t0kii_norm_hashes or r_hash in t0kii_norm_hashes:
                cedar_overlap_norm_hits += 1

            # Deduplicate symmetric unordered pairs {ref_hash, query_hash} cleanly
            pair_key = (min(r_hash, q_hash), max(r_hash, q_hash), int(lbl))
            if pair_key in seen_pair_keys:
                exact_pair_dups += 1
                continue
            seen_pair_keys.add(pair_key)

            for h, im_obj in ((r_hash, r_norm), (q_hash, q_norm)):
                if h not in saved_hash_paths:
                    out_p = sdf_norm_dir / f"{h[:16]}.png"
                    im_obj.save(out_p, format="PNG")
                    saved_hash_paths[h] = f"sigdetect_normalized/{h[:16]}.png"

            unique_records.append(
                {
                    "ref_hash": r_hash,
                    "query_hash": q_hash,
                    "ref_path": saved_hash_paths[r_hash],
                    "query_path": saved_hash_paths[q_hash],
                    "is_forgery": int(lbl),
                    "origin_shard": origin_split,
                }
            )

    # Cluster connected image hashes (Union-Find) so no signature image crosses splits
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for rec in unique_records:
        union(rec["ref_hash"], rec["query_hash"])

    clusters: dict[str, list[dict]] = defaultdict(list)
    for rec in unique_records:
        clusters[find(rec["ref_hash"])].append(rec)

    cluster_keys = list(clusters.keys())
    rng.shuffle(cluster_keys)
    n_c = len(cluster_keys)
    n_c_train = max(1, int(round(n_c * 0.70)))
    n_c_val = max(1, int(round(n_c * 0.15)))
    sdf_split_clusters = {
        "train": cluster_keys[:n_c_train],
        "val": cluster_keys[n_c_train : n_c_train + n_c_val],
        "test": cluster_keys[n_c_train + n_c_val :],
    }

    sdf_split_stats = {}
    for split_name, ckeys in sdf_split_clusters.items():
        split_rows = []
        gen_c = 0
        forg_c = 0
        for cid_idx, ck in enumerate(ckeys):
            for rec in clusters[ck]:
                if rec["is_forgery"] == 0:
                    gen_c += 1
                else:
                    forg_c += 1
                split_rows.append(
                    {
                        "cluster_id": f"sdf_{split_name}_c{cid_idx:04d}",
                        "ref_path": rec["ref_path"],
                        "query_path": rec["query_path"],
                        "is_forgery": rec["is_forgery"],
                        "pair_type": "genuine_pair" if rec["is_forgery"] == 0 else "forged_pair",
                    }
                )
        out_csv = sig_dir / f"pairs_sigdetect_{split_name}.csv"
        if split_rows:
            with out_csv.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(split_rows[0].keys()))
                writer.writeheader()
                writer.writerows(split_rows)
        sdf_split_stats[split_name] = {
            "clusters": len(ckeys),
            "pairs": len(split_rows),
            "genuine": gen_c,
            "forged": forg_c,
        }

    return {
        "t0kii_writers_per_split": {k: len(v) for k, v in t0kii_split_writers.items()},
        "t0kii_image_counts": {k: dict(v) for k, v in t0kii_image_counts.items()},
        "t0kii_pair_counts": t0kii_pair_counts,
        "sigdetect_raw_rows_read": raw_rows_read,
        "sigdetect_exact_pair_duplicates_removed": exact_pair_dups,
        "sigdetect_unique_pairs": len(unique_records),
        "sigdetect_unique_normalized_images": len(saved_hash_paths),
        "sigdetect_pseudo_signer_clusters": n_c,
        "sigdetect_cedar_norm_hash_overlap_hits": cedar_overlap_norm_hits,
        "sigdetect_splits": sdf_split_stats,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--signatures-only", action="store_true", help="Re-prepare signatures using existing handwriting summary.")
    parser.add_argument("--offline", action="store_true", help="Use cached revisions in preparation_summary.json without HF API calls.")
    args = parser.parse_args()

    repos = [
        "Teklia/IAM-line",
        "to-be/OpenHand-Synth",
        "breitburg/penpal",
        "T0KII/signatures-dataset",
        "Mels22/SigDetectVerifyFlow",
    ]
    summary_path = PREP_DIR / "preparation_summary.json"
    existing_summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}

    revisions = existing_summary.get("revisions") if args.offline and existing_summary.get("revisions") else get_repo_revisions(repos)
    hw_summary = (
        existing_summary["handwriting"]
        if args.signatures_only and "handwriting" in existing_summary
        else prepare_handwriting(revisions)
    )
    sig_summary = prepare_signatures(revisions)

    storage = {
        "datasets_raw_bytes": dir_size_bytes(RAW_DIR),
        "datasets_prepared_bytes": dir_size_bytes(PREP_DIR),
        "datasets_total_bytes": dir_size_bytes(ROOT / "datasets"),
    }
    summary = {
        "revisions": revisions,
        "handwriting": hw_summary,
        "signatures": sig_summary,
        "storage": storage,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
