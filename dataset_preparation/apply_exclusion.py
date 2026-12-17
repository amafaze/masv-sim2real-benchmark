"""Move the seven approved near-duplicate test images to image_dataset/excluded/.

Reversible: originals of every rewritten manifest are copied byte-for-byte to
excluded/test/original_manifests/ before any change, and files are moved (not
deleted). `--restore` undoes everything.

Touches:
  image_dataset/test/{images,panoptic_masks,colored_labels,annotations/panoptic_masks}
  image_dataset/test/metadata.csv
  image_dataset/test/annotations/panoptic_test.json
  models/training/derived_data/test/{semantic_masks,instances_test.json}

Usage:
  python apply_exclusion.py            # dry run
  python apply_exclusion.py --apply
  python apply_exclusion.py --restore
"""
import argparse
import csv
import datetime as dt
import json
import shutil
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
DS = PROJECT / "image_dataset"
TEST = DS / "test"
DERIVED = PROJECT / "models" / "training" / "derived_data" / "test"
EXCL = DS / "excluded" / "test"
DERIVED_EXCL = PROJECT / "models" / "training" / "derived_data" / "excluded" / "test"

PAIRS = [  # (excluded, retained near-duplicate, SSIM reported in prior analysis)
    ("capture_013206", "capture_013207", 0.994),
    ("capture_012915", "capture_012916", 0.982),
    ("capture_006025", "capture_006026", 0.975),
    ("capture_012946", "capture_012947", 0.970),
    ("capture_012944", "capture_012945", 0.968),
    ("capture_009261", "capture_009262", 0.968),
    ("capture_003989", "capture_003990", 0.967),
]
STEMS = [p[0] for p in PAIRS]
EXPECTED_BEFORE, EXPECTED_AFTER = 2257, 2250


def file_moves(stem):
    """(source, destination) for every per-image file."""
    rel = [
        Path("images") / f"{stem}_rgb.png",
        Path("panoptic_masks") / f"{stem}_panoptic.png",
        Path("colored_labels") / f"{stem}_colored.png",
        Path("annotations") / "panoptic_masks" / f"{stem}_panoptic.png",
    ]
    moves = [(TEST / r, EXCL / r) for r in rel]
    moves.append((DERIVED / "semantic_masks" / f"{stem}_rgb.png",
                  DERIVED_EXCL / "semantic_masks" / f"{stem}_rgb.png"))
    return moves


MANIFESTS = {  # live path -> backup path
    TEST / "metadata.csv": EXCL / "original_manifests" / "metadata.csv",
    TEST / "annotations" / "panoptic_test.json": EXCL / "original_manifests" / "panoptic_test.json",
    DERIVED / "instances_test.json": DERIVED_EXCL / "original_manifests" / "instances_test.json",
}


def dump(obj, path):
    # Match the original compact single-line encoding.
    path.write_text(json.dumps(obj, separators=(",", ":")), encoding="utf-8")


def filter_coco(path, is_panoptic):
    d = json.loads(path.read_text(encoding="utf-8"))
    names = {f"{s}_rgb.png" for s in STEMS}
    drop_ids = {im["id"] for im in d["images"] if im["file_name"] in names}
    assert len(drop_ids) == len(STEMS), (path, len(drop_ids))
    kept_imgs = [im for im in d["images"] if im["id"] not in drop_ids]
    kept_anns = [a for a in d["annotations"] if a["image_id"] not in drop_ids]
    removed = {"images": [im for im in d["images"] if im["id"] in drop_ids],
               "annotations": [a for a in d["annotations"] if a["image_id"] in drop_ids]}
    d["images"], d["annotations"] = kept_imgs, kept_anns
    if is_panoptic:
        assert len(kept_anns) == len(kept_imgs)
    return d, removed


def filter_csv(path):
    raw = path.read_bytes()
    lines = raw.split(b"\r\n") if b"\r\n" in raw else raw.split(b"\n")
    sep = b"\r\n" if b"\r\n" in raw else b"\n"
    keep = [ln for ln in lines if not any(f"{s}_rgb.png".encode() in ln for s in STEMS)]
    assert len(lines) - len(keep) == len(STEMS)
    return sep.join(keep)


def count_images():
    return len(list((TEST / "images").glob("*_rgb.png")))


def apply(dry):
    n = count_images()
    if n != EXPECTED_BEFORE:
        raise SystemExit(f"test/images has {n} files, expected {EXPECTED_BEFORE}; aborting")
    for stem in STEMS:
        for src, dst in file_moves(stem):
            if not src.exists() or dst.exists():
                raise SystemExit(f"precondition failed: {src} exists={src.exists()} {dst} exists={dst.exists()}")
    for live, bak in MANIFESTS.items():
        if bak.exists():
            raise SystemExit(f"backup already exists: {bak}; aborting")

    pan, pan_removed = filter_coco(TEST / "annotations" / "panoptic_test.json", True)
    inst, inst_removed = filter_coco(DERIVED / "instances_test.json", False)
    csv_bytes = filter_csv(TEST / "metadata.csv")
    print(f"panoptic_test.json: {len(pan['images'])} images after; "
          f"instances_test.json: {len(inst['images'])} images, "
          f"{len(inst_removed['annotations'])} instance annotations removed")
    for stem in STEMS:
        for src, dst in file_moves(stem):
            print(f"move {src.relative_to(PROJECT)} -> {dst.relative_to(PROJECT)}")
    if dry:
        print("\nDry run only. Re-run with --apply.")
        return

    for live, bak in MANIFESTS.items():
        bak.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(live, bak)
    for stem in STEMS:
        for src, dst in file_moves(stem):
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
    dump(pan, TEST / "annotations" / "panoptic_test.json")
    dump(inst, DERIVED / "instances_test.json")
    (TEST / "metadata.csv").write_bytes(csv_bytes)
    dump(pan_removed, EXCL / "panoptic_test_excluded_entries.json")
    dump(inst_removed, DERIVED_EXCL / "instances_test_excluded_entries.json")

    with open(EXCL / "exclusion_manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["excluded_image", "retained_near_duplicate", "prior_ssim", "split",
                    "reason", "date_utc"])
        now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
        for ex, keep, ssim in PAIRS:
            w.writerow([f"{ex}_rgb.png", f"{keep}_rgb.png", ssim, "test",
                        "near-duplicate of adjacent capture in same grid cell "
                        "(SSIM, mask agreement, identical class set); approved by author", now])
    n = count_images()
    print(f"\nDone. test/images now has {n} files.")
    assert n == EXPECTED_AFTER


def restore():
    for live, bak in MANIFESTS.items():
        if not bak.exists():
            raise SystemExit(f"no backup at {bak}; nothing to restore")
    for stem in STEMS:
        for src, dst in file_moves(stem):
            if dst.exists() and not src.exists():
                shutil.move(str(dst), str(src))
    for live, bak in MANIFESTS.items():
        shutil.copy2(bak, live)
        bak.unlink()
    print(f"Restored. test/images has {count_images()} files.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--apply", action="store_true")
    g.add_argument("--restore", action="store_true")
    a = ap.parse_args()
    restore() if a.restore else apply(dry=not a.apply)
