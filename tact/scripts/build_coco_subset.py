"""Copy the 1,000-image COCO sample into data/coco and rebuild ground truth.

Images come from efficient-semantic-filtering's image_repo. Categories and counts
are rebuilt from COCO instances_val2017.json. Per-query 0/1 columns follow
docs/coco-fsc147-plan.md §3.1.

    python scripts/build_coco_subset.py
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PRIOR = REPO_ROOT.parent / "efficient-semantic-filtering"

DEFAULT_SRC_IMAGES = PRIOR / "Benchmarks" / "COCO" / "image_repo"
DEFAULT_OLD_GT = PRIOR / "Benchmarks" / "COCO" / "data" / "ground_truth.csv"
DEFAULT_INSTANCES = PRIOR / "Benchmarks" / "content" / "annotations" / "instances_val2017.json"
DEFAULT_OUT = REPO_ROOT / "data" / "coco"

VEHICLE = frozenset({
    "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
})
ANIMAL = frozenset({
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe",
})

EXPECTED_POSITIVES = {
    "q1": 34, "q2": 110, "q3": 37, "q4": 68, "q5": 128,
    "q6": 136, "q7": 217, "q8": 130, "q9": 459,
}


def _parse_categories(raw: str) -> set[str]:
    return {c.strip() for c in (raw or "").split(";") if c.strip()}


def query_flags(categories: set[str]) -> dict[str, int]:
    return {
        "q1": int("dog" in categories),
        "q2": int("car" in categories),
        "q3": int("pizza" in categories),
        "q4": int(bool(categories & {"cat", "dog"})),
        "q5": int(bool(categories & {"car", "truck"})),
        "q6": int(bool(categories & {"dining table", "sports ball"})),
        "q7": int(bool(categories & VEHICLE) and "motorcycle" not in categories),
        "q8": int(bool(categories & ANIMAL) and "person" not in categories),
        "q9": int("person" not in categories),
    }


def load_old_mapping(old_gt_path: Path) -> list[dict]:
    with open(old_gt_path, newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 1000:
        raise SystemExit(f"Expected 1000 rows in {old_gt_path}, got {len(rows)}")
    return rows


def rebuild_from_instances(instances_path: Path, file_names: set[str]) -> dict[str, dict]:
    """Map COCO file_name -> {categories, counts} using all annotations including iscrowd."""
    with open(instances_path) as f:
        data = json.load(f)
    id_to_name = {c["id"]: c["name"] for c in data["categories"]}
    wanted = {img["file_name"]: img["id"] for img in data["images"] if img["file_name"] in file_names}
    missing = file_names - set(wanted)
    if missing:
        raise SystemExit(f"{len(missing)} file_names missing from instances JSON, e.g. {sorted(missing)[:3]}")

    counts: dict[int, Counter] = {img_id: Counter() for img_id in wanted.values()}
    for ann in data["annotations"]:
        img_id = ann["image_id"]
        if img_id not in counts:
            continue
        name = id_to_name[ann["category_id"]]
        counts[img_id][name] += 1

    by_file = {}
    for file_name, img_id in wanted.items():
        cat_counts = dict(counts[img_id])
        categories = sorted(cat_counts)
        by_file[file_name] = {
            "categories": categories,
            "counts": cat_counts,
        }
    return by_file


def build(src_images: Path, old_gt_path: Path, instances_path: Path, out_dir: Path, *, check: bool) -> None:
    rows = load_old_mapping(old_gt_path)
    file_names = {r["file_name"] for r in rows}
    rebuilt = rebuild_from_instances(instances_path, file_names)

    out_dir.mkdir(parents=True, exist_ok=True)
    labels_path = out_dir / "labels.csv"
    gt_path = out_dir / "ground_truth.csv"

    label_fields = ["image_path", "original_name", "categories", "counts_json"]
    gt_fields = ["image_path", "q1", "q2", "q3", "q4", "q5", "q6", "q7", "q8", "q9"]
    positives = Counter()

    with open(labels_path, "w", newline="") as lf, open(gt_path, "w", newline="") as gf:
        label_w = csv.DictWriter(lf, fieldnames=label_fields)
        gt_w = csv.DictWriter(gf, fieldnames=gt_fields)
        label_w.writeheader()
        gt_w.writeheader()

        for index, row in enumerate(rows):
            image_path = f"img{index}.jpg"
            src = src_images / image_path
            if not src.is_file():
                raise SystemExit(f"Missing source image {src}")
            dst = out_dir / image_path
            if not dst.exists() or dst.stat().st_size != src.stat().st_size:
                shutil.copy2(src, dst)

            info = rebuilt[row["file_name"]]
            categories = set(info["categories"])
            old_cats = _parse_categories(row["categories"])
            if check and categories != old_cats:
                raise SystemExit(
                    f"Category mismatch for {image_path} ({row['file_name']}): "
                    f"rebuilt={sorted(categories)} old={sorted(old_cats)}"
                )

            label_w.writerow({
                "image_path": image_path,
                "original_name": row["file_name"],
                "categories": ";".join(info["categories"]),
                "counts_json": json.dumps(info["counts"], sort_keys=True),
            })
            flags = query_flags(categories)
            for key, value in flags.items():
                positives[key] += value
            gt_w.writerow({"image_path": image_path, **flags})

    print(f"Wrote {out_dir} ({len(rows)} images)")
    print(f"  labels: {labels_path}")
    print(f"  ground_truth: {gt_path}")
    for key in gt_fields[1:]:
        expected = EXPECTED_POSITIVES[key]
        got = positives[key]
        mark = "ok" if got == expected else f"EXPECTED {expected}"
        print(f"  {key}: {got}/1000 ({mark})")
        if got != expected:
            raise SystemExit(f"Unexpected prevalence for {key}: {got} != {expected}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src-images", type=Path, default=DEFAULT_SRC_IMAGES)
    parser.add_argument("--old-gt", type=Path, default=DEFAULT_OLD_GT)
    parser.add_argument("--instances", type=Path, default=DEFAULT_INSTANCES)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--no-check", action="store_true", help="Skip agreement with old GT categories")
    args = parser.parse_args(argv)
    for path in (args.src_images, args.old_gt, args.instances):
        if not path.exists():
            raise SystemExit(f"Missing input: {path}")
    build(args.src_images, args.old_gt, args.instances, args.out, check=not args.no_check)


if __name__ == "__main__":
    main(sys.argv[1:])
