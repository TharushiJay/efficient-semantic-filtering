"""Place the benchmark images into data/<dataset>/ so they match the shipped labels.

The repository ships labels (labels.csv, ground_truth.csv) and SHA-256 checksums
(images.sha256) for each 1,000-image subset, but not the COCO and FSC-147 images
themselves. This script fetches or copies them, renames them to the file names the
labels use, and verifies every file against its checksum.

    python scripts/prepare_data.py coco
        Downloads the 1,000 images from images.cocodataset.org (val2017).
        With --source DIR, copies them from an extracted val2017/ folder instead.

    python scripts/prepare_data.py fsc147 --source DIR
        FSC-147 is distributed through Google Drive only
        (https://github.com/cvlab-stonybrook/LearningToCountEverything).
        Download FSC147_384_V2, extract it, and pass its images_384_VarV2/ folder.

    python scripts/prepare_data.py stl10
        STL-10 images ship with the repository; this only checks that they are present.

Files that already exist with the right checksum are skipped, so the script can be
rerun after an interrupted download.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA = REPO_ROOT / "data"
COCO_URL = "http://images.cocodataset.org/val2017/{name}"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest(dataset: str) -> dict[str, str]:
    """image file name -> expected SHA-256."""
    manifest = {}
    with open(DATA / dataset / "images.sha256") as f:
        for line in f:
            digest, name = line.split()
            manifest[name] = digest
    return manifest


def is_valid(path: Path, digest: str) -> bool:
    return path.is_file() and sha256(path) == digest


def download(url: str, dst: Path, retries: int = 3) -> None:
    tmp = dst.with_suffix(dst.suffix + ".part")
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=60) as resp, open(tmp, "wb") as out:
                shutil.copyfileobj(resp, out)
            tmp.replace(dst)
            return
        except OSError:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)


def prepare_coco(source: Path | None, workers: int) -> list[str]:
    out = DATA / "coco"
    manifest = load_manifest("coco")
    with open(out / "labels.csv", newline="") as f:
        original = {r["image_path"]: r["original_name"] for r in csv.DictReader(f)}

    def fetch(name: str) -> str | None:
        dst = out / name
        if is_valid(dst, manifest[name]):
            return None
        if source is not None:
            shutil.copyfile(source / original[name], dst)
        else:
            download(COCO_URL.format(name=original[name]), dst)
        return None if is_valid(dst, manifest[name]) else name

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return [bad for bad in pool.map(fetch, sorted(manifest)) if bad]


def prepare_fsc147(source: Path) -> list[str]:
    out = DATA / "fsc147"
    manifest = load_manifest("fsc147")
    failed = []
    for name, digest in sorted(manifest.items()):
        dst = out / name
        if is_valid(dst, digest):
            continue
        src = source / name
        if not src.is_file():
            failed.append(name)
            continue
        shutil.copyfile(src, dst)
        if not is_valid(dst, digest):
            failed.append(name)
    return failed


def check_stl10() -> list[str]:
    out = DATA / "stl10"
    with open(out / "ground_truth.csv", newline="") as f:
        names = [r["image_path"] for r in csv.DictReader(f)]
    return [n for n in names if not (out / n).is_file()]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", choices=["coco", "fsc147", "stl10"])
    parser.add_argument("--source", type=Path, help="Local folder with the original images.")
    parser.add_argument("--workers", type=int, default=8, help="Parallel COCO downloads.")
    args = parser.parse_args(argv)

    if args.source is not None and not args.source.is_dir():
        raise SystemExit(f"--source is not a directory: {args.source}")
    if args.dataset == "coco":
        failed = prepare_coco(args.source, args.workers)
    elif args.dataset == "fsc147":
        if args.source is None:
            raise SystemExit("fsc147 needs --source pointing to FSC147_384_V2/images_384_VarV2")
        failed = prepare_fsc147(args.source)
    else:
        failed = check_stl10()

    if failed:
        raise SystemExit(f"{len(failed)} images missing or failed verification, e.g. {failed[:5]}")
    print(f"data/{args.dataset}: all 1000 images present and verified.")


if __name__ == "__main__":
    main(sys.argv[1:])
