#!/usr/bin/env python3
"""Create the visibility-cleaned label set v2 (decision 2026-11-23).

The original dataset (image_dataset/) is READ ONLY here. Output is a separate
label tree with the same layout:

  image_dataset_labels_v2/<split>/annotations/panoptic_<split>.json
  image_dataset_labels_v2/<split>/annotations/panoptic_masks/*.png
  image_dataset_labels_v2/MANIFEST.json   rule, inputs, counts, sha256 of every file

Rule (fitted to the blind human audit of 235 training segments,
dataset_preparation/visibility_audit/, balanced agreement 0.884, 10-fold CV 0.884):
  a segment is IGNORED (void) if  area < 15 px  OR  (area < 100 px AND contrast dE < 10)
where contrast dE is CIE76 Delta E between the segment's mean Lab colour and a
4-px ring around it in the RGB image (dataset_preparation/visibility_census.py).

Ignored segments: their pixels are set to id 0 (void) in the panoptic PNG and
they are removed from segments_info; each annotation lists them under
"visibility_ignored" for transparency. Void pixels are ignored by the
official panopticapi evaluation and by every model's target builder.
Applied identically to train, val and test. The real-image test set is not changed.

  python3 make_labels_v2.py            # writes the tree (refuses to overwrite)
  python3 make_labels_v2.py --verify   # re-check every sha256 in MANIFEST.json
"""
import argparse
import csv
import hashlib
import json
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "image_dataset"
OUT = ROOT / "image_dataset_labels_v2"
CENSUS = ROOT / "dataset_preparation" / "reports" / "visibility_census.csv"
AUDIT = ROOT / "dataset_preparation" / "visibility_audit" / "visibility_audit_answers.json"
RULE = dict(min_area_px=15, small_area_px=100, low_contrast_de=10.0)
SPLITS = ("train", "val", "test")


def ignored(area, de):
    return area < RULE["min_area_px"] or (area < RULE["small_area_px"] and de < RULE["low_contrast_de"])


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def verify():
    m = json.loads((OUT / "MANIFEST.json").read_text())
    bad = [k for k, v in m["files_sha256"].items() if sha256(OUT / k) != v]
    print(f"{len(m['files_sha256'])} files checked, {len(bad)} mismatches")
    for k in bad[:20]:
        print("MISMATCH", k)
    return not bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    if a.verify:
        sys.exit(0 if verify() else 1)
    if OUT.exists():
        sys.exit(f"{OUT} exists; refusing to overwrite (move it aside first).")

    flags = {}
    for r in csv.DictReader(open(CENSUS)):
        de = float(r["contrast_de"]) if r["contrast_de"] not in ("", "nan") else float("inf")
        flags[(r["split"], r["image"], int(r["segment_id"]))] = ignored(int(r["area_px"]), de)
    cats = {c["id"]: c["name"] for c in json.loads((SRC / "classes.json").read_text())["categories"]}

    tmp = OUT.with_name(OUT.name + ".partial")
    if tmp.exists():
        shutil.rmtree(tmp)
    counts = {}
    for split in SPLITS:
        src_ann = SRC / split / "annotations"
        dst_ann = tmp / split / "annotations"
        (dst_ann / "panoptic_masks").mkdir(parents=True)
        d = json.loads((src_ann / f"panoptic_{split}.json").read_text())
        names = {im["id"]: im["file_name"] for im in d["images"]}
        kept, ign, ign_px, imgs_changed = Counter(), Counter(), Counter(), 0
        for ann in d["annotations"]:
            rgb = names[ann["image_id"]]
            drop = [s for s in ann["segments_info"] if flags[(split, rgb, s["id"])]]
            keep = [s for s in ann["segments_info"] if not flags[(split, rgb, s["id"])]]
            src_png, dst_png = src_ann / "panoptic_masks" / ann["file_name"], dst_ann / "panoptic_masks" / ann["file_name"]
            if drop:
                arr = np.array(Image.open(src_png).convert("RGB"))
                ids = arr[..., 0].astype(np.int64) + 256 * arr[..., 1] + 65536 * arr[..., 2]
                void = np.isin(ids, [s["id"] for s in drop])
                assert void.sum() == sum(s["area"] for s in drop), (split, rgb)
                arr[void] = 0
                Image.fromarray(arr).save(dst_png)
                imgs_changed += 1
            else:
                shutil.copy2(src_png, dst_png)
            for s in keep:
                kept[cats[s["category_id"]]] += 1
            for s in drop:
                ign[cats[s["category_id"]]] += 1
                ign_px[cats[s["category_id"]]] += s["area"]
            ann["segments_info"] = keep
            ann["visibility_ignored"] = [dict(id=s["id"], category_id=s["category_id"], area=s["area"]) for s in drop]
        d.setdefault("info", {})
        d["info"] = dict(d["info"], label_version="v2_visibility",
                         visibility_rule=RULE, derived_from=f"image_dataset/{split}/annotations/panoptic_{split}.json")
        (dst_ann / f"panoptic_{split}.json").write_text(json.dumps(d))
        counts[split] = dict(images=len(d["annotations"]), images_changed=imgs_changed,
                             kept=dict(kept), ignored=dict(ign), ignored_pixels=dict(ign_px))
        print(f"{split}: {len(d['annotations'])} images, {imgs_changed} changed, {sum(ign.values())} segments ignored")

    files = {str(p.relative_to(tmp)): sha256(p) for p in sorted(tmp.rglob("*")) if p.is_file()}
    manifest = dict(
        created=datetime.now(timezone.utc).isoformat(timespec="seconds"), label_version="v2_visibility",
        rule=RULE, rule_text="ignore if area < 15 px, or area < 100 px and contrast dE < 10",
        audit=dict(file=str(AUDIT.relative_to(ROOT)), sha256=sha256(AUDIT), items=235,
                   balanced_agreement=0.884, cv10_balanced_agreement=0.884),
        census=dict(file=str(CENSUS.relative_to(ROOT)), sha256=sha256(CENSUS)),
        source_json_sha256={s: sha256(SRC / s / "annotations" / f"panoptic_{s}.json") for s in SPLITS},
        counts=counts, files_sha256=files)
    (tmp / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))
    tmp.rename(OUT)
    print(f"wrote {OUT} ({len(files)} files)")


if __name__ == "__main__":
    main()
