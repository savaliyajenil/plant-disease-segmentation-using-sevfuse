"""Verify Dataset_final file integrity and split separation using the retained manifest."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from PIL import Image
import imagehash


def audit(dataset_root: Path, threshold: int = 5) -> dict:
    manifest_path = dataset_root / "manifest.csv"
    with manifest_path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    required = {"split", "source", "image", "annotation", "classes", "rgb_md5", "phash"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"Manifest is empty or lacks columns: {sorted(required - set(rows[0] if rows else []))}")

    split_counts = Counter(row["split"] for row in rows)
    source_counts = Counter(row["source"] for row in rows)
    class_ids = sorted({int(token) for row in rows for token in row["classes"].split("|") if token})
    md5_splits: dict[str, set[str]] = defaultdict(set)
    md5_records: dict[str, list[tuple[str, str]]] = defaultdict(list)
    phashes: list[tuple[int, str, str]] = []
    missing: list[str] = []
    md5_mismatch: list[str] = []
    phash_mismatch: list[str] = []

    for row in rows:
        split = row["split"]
        image_path = dataset_root / "img_dir" / split / row["image"]
        annotation_path = dataset_root / "ann_dir" / split / row["annotation"]
        if not image_path.is_file() or not annotation_path.is_file():
            missing.append(f"{split}/{row['image']} | {split}/{row['annotation']}")
            continue
        with Image.open(image_path) as image:
            rgb = image.convert("RGB")
            digest = hashlib.md5(rgb.tobytes()).hexdigest()
            perceptual = imagehash.phash(rgb, hash_size=8)
        stored_phash = row["phash"].strip().lower()
        if digest != row["rgb_md5"].strip().lower():
            md5_mismatch.append(f"{split}/{row['image']}")
        if str(perceptual).lower() != stored_phash:
            phash_mismatch.append(f"{split}/{row['image']}")
        md5_splits[digest].add(split)
        md5_records[digest].append((split, row["image"]))
        phashes.append((int(str(perceptual), 16), split, row["image"]))

    exact_cross = [items for items in md5_records.values() if len({s for s, _ in items}) > 1]
    exact_within = [items for items in md5_records.values() if len(items) > 1 and len({s for s, _ in items}) == 1]
    near_cross = []
    for i, (left_hash, left_split, left_name) in enumerate(phashes):
        for right_hash, right_split, right_name in phashes[i + 1:]:
            distance = (left_hash ^ right_hash).bit_count()
            if left_split != right_split and distance <= threshold:
                near_cross.append({"image_a": left_name, "split_a": left_split,
                                   "image_b": right_name, "split_b": right_split,
                                   "hamming_distance": distance})

    result = {
        "manifest_records": len(rows),
        "verified_image_annotation_pairs": len(phashes),
        "split_counts": dict(sorted(split_counts.items())),
        "source_counts": dict(sorted(source_counts.items())),
        "disease_class_ids_present": class_ids,
        "missing_pairs": missing,
        "decoded_rgb_md5_mismatches": md5_mismatch,
        "phash_mismatches": phash_mismatch,
        "exact_duplicate_hashes_within_split": exact_within,
        "exact_duplicate_hashes_across_splits": exact_cross,
        "cross_split_phash_matches_within_threshold": near_cross,
        "phash_hamming_threshold": threshold,
    }
    return result


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    default_root = Path(os.environ.get("SEVFUSE_DATA_ROOT", project_root / "SegNeXt" / "data" / "Dataset_final"))
    parser = argparse.ArgumentParser(description="Audit the Dataset_final manifest, hashes, and split leakage.")
    parser.add_argument("--dataset-root", type=Path, default=default_root)
    parser.add_argument("--hamming-threshold", type=int, default=5)
    parser.add_argument("--output", type=Path, default=None, help="Optional path for the JSON audit report.")
    args = parser.parse_args()
    result = audit(args.dataset_root.resolve(), args.hamming_threshold)
    print(json.dumps(result, indent=2))
    failures = any(result[key] for key in (
        "missing_pairs", "decoded_rgb_md5_mismatches", "phash_mismatches",
        "exact_duplicate_hashes_within_split", "exact_duplicate_hashes_across_splits",
        "cross_split_phash_matches_within_threshold"))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if failures:
        raise SystemExit("Dataset manifest integrity audit failed.")


if __name__ == "__main__":
    main()
