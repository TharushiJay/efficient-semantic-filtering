"""Copy the 1,000-image FSC147 sample into data/fsc147 and rebuild ground truth.

Images come from efficient-semantic-filtering's fsc147_subset. Counts are
recomputed from annotation_FSC147_384.json when that file is present; otherwise
the checked subset CSV is used. Per-query 0/1 columns follow
docs/coco-fsc147-plan.md §3.2.

    python scripts/build_fsc147_subset.py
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
PRIOR_FSC = PRIOR / "Benchmarks" / "FSC147"

DEFAULT_SRC_IMAGES = PRIOR_FSC / "fsc147_subset" / "images"
DEFAULT_SUBSET_GT = PRIOR_FSC / "fsc147_subset" / "ground_truth.csv"
DEFAULT_ANNOT = PRIOR_FSC / "FSC147" / "FSC147" / "annotation_FSC147_384.json"
DEFAULT_CLASSES = PRIOR_FSC / "FSC147" / "FSC147" / "ImageClasses_FSC147.txt"
DEFAULT_OUT = REPO_ROOT / "data" / "fsc147"

BIRD_CLASSES = frozenset({
    "geese", "flamingos", "cranes", "pigeons", "seagulls", "crows", "birds", "penguins",
})

EXPECTED_POSITIVES = {
    "q1": 46, "q2": 29, "q3": 35, "q4": 66, "q5": 56,
    "q6": 96, "q7": 102, "q8": 19, "q9": 852,
}


def query_flags(class_name: str, gt_count: int) -> dict[str, int]:
    return {
        "q1": int(class_name == "geese"),
        "q2": int(class_name == "apples"),
        "q3": int(class_name == "candles"),
        "q4": int(class_name in {"geese", "pigeons"}),
        "q5": int(class_name in {"apples", "tomatoes"}),
        "q6": int(class_name in {"beads", "geese"}),
        "q7": int(class_name in BIRD_CLASSES and class_name != "geese"),
        "q8": int(class_name == "geese" and gt_count <= 10),
        "q9": int(class_name not in BIRD_CLASSES),
    }


def load_subset_gt(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 1000:
        raise SystemExit(f"Expected 1000 rows in {path}, got {len(rows)}")
    return rows


def recompute_from_annotations(
    annot_path: Path, class_path: Path, filenames: set[str],
) -> dict[str, tuple[str, int]]:
    with open(annot_path) as f:
        annotations = json.load(f)
    image_to_class = {}
    with open(class_path) as f:
        for line in f:
            parts = line.strip().split(maxsplit=1)
            if len(parts) == 2:
                image_to_class[parts[0]] = parts[1]

    out = {}
    missing = []
    for name in filenames:
        if name not in annotations:
            missing.append(name)
            continue
        out[name] = (image_to_class[name], len(annotations[name]["points"]))
    if missing:
        raise SystemExit(f"{len(missing)} filenames missing from annotations, e.g. {missing[:3]}")
    return out


def build(
    src_images: Path,
    subset_gt_path: Path,
    out_dir: Path,
    annot_path: Path | None,
    class_path: Path | None,
) -> None:
    rows = load_subset_gt(subset_gt_path)
    filenames = {r["filename"] for r in rows}

    if annot_path is not None and class_path is not None and annot_path.is_file() and class_path.is_file():
        print(f"Recomputing counts from {annot_path}")
        recomputed = recompute_from_annotations(annot_path, class_path, filenames)
        source = "annotations"
    else:
        print(
            "annotation_FSC147_384.json not found; using subset ground_truth.csv "
            f"({subset_gt_path})"
        )
        recomputed = {
            r["filename"]: (r["class"], int(r["gt_count"])) for r in rows
        }
        source = "subset_csv"

    out_dir.mkdir(parents=True, exist_ok=True)
    labels_path = out_dir / "labels.csv"
    gt_path = out_dir / "ground_truth.csv"
    label_fields = ["image_path", "class", "gt_count"]
    gt_fields = ["image_path", "q1", "q2", "q3", "q4", "q5", "q6", "q7", "q8", "q9"]
    positives = Counter()
    mismatches = 0

    with open(labels_path, "w", newline="") as lf, open(gt_path, "w", newline="") as gf:
        label_w = csv.DictWriter(lf, fieldnames=label_fields)
        gt_w = csv.DictWriter(gf, fieldnames=gt_fields)
        label_w.writeheader()
        gt_w.writeheader()

        for row in rows:
            name = row["filename"]
            src = src_images / name
            if not src.is_file():
                raise SystemExit(f"Missing source image {src}")
            dst = out_dir / name
            if not dst.exists() or dst.stat().st_size != src.stat().st_size:
                shutil.copy2(src, dst)

            class_name, gt_count = recomputed[name]
            if class_name != row["class"] or gt_count != int(row["gt_count"]):
                mismatches += 1
                if source == "annotations":
                    raise SystemExit(
                        f"Mismatch for {name}: annotations=({class_name}, {gt_count}) "
                        f"subset=({row['class']}, {row['gt_count']})"
                    )

            label_w.writerow({
                "image_path": name,
                "class": class_name,
                "gt_count": gt_count,
            })
            flags = query_flags(class_name, gt_count)
            for key, value in flags.items():
                positives[key] += value
            gt_w.writerow({"image_path": name, **flags})

    print(f"Wrote {out_dir} ({len(rows)} images, labels from {source})")
    print(f"  labels: {labels_path}")
    print(f"  ground_truth: {gt_path}")
    if mismatches and source == "subset_csv":
        print(f"  note: {mismatches} rows differ from annotations (annotations unavailable)")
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
    parser.add_argument("--subset-gt", type=Path, default=DEFAULT_SUBSET_GT)
    parser.add_argument("--annotations", type=Path, default=DEFAULT_ANNOT)
    parser.add_argument("--classes", type=Path, default=DEFAULT_CLASSES)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    for path in (args.src_images, args.subset_gt):
        if not path.exists():
            raise SystemExit(f"Missing input: {path}")
    build(args.src_images, args.subset_gt, args.out, args.annotations, args.classes)


if __name__ == "__main__":
    main(sys.argv[1:])
