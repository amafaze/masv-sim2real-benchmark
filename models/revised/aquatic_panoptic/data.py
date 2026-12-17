"""Dataset registration and the shared training augmentation (D4).

Two registrations per split:
- "aquatic_<split>_panoptic": unified 11-class space (Panoptic-DeepLab,
  MaskFormer, Mask2Former).
- "aquatic_<split>": thing instances + semantic stuff (Panoptic FPN), using the
  derived targets in models/training/derived_data.
Both evaluate against the same COCO-panoptic ground truth.
"""
import json
from pathlib import Path

from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.data import transforms as T
from detectron2.data.datasets import load_coco_json

from .paths import DATASET, DERIVED, LABELS, label_root

SPLITS = ("train", "val", "test", "real_image_test")


def categories():
    return json.loads((DATASET / "classes.json").read_text())["categories"]


def _panoptic_meta(cats):
    names = [c["name"] for c in cats]
    colors = [c["color"] for c in cats]
    return dict(
        thing_classes=names, thing_colors=colors,
        stuff_classes=names, stuff_colors=colors,
        thing_dataset_id_to_contiguous_id={c["id"]: c["id"] for c in cats if c["isthing"]},
        stuff_dataset_id_to_contiguous_id={c["id"]: c["id"] for c in cats if not c["isthing"]},
    )


def _separated_meta(cats):
    thing = [c for c in cats if c["isthing"]]
    stuff = [c for c in cats if not c["isthing"]]
    return dict(
        thing_classes=[c["name"] for c in thing],
        thing_colors=[c["color"] for c in thing],
        thing_dataset_id_to_contiguous_id={c["id"]: i for i, c in enumerate(thing)},
        stuff_classes=["things"] + [c["name"] for c in stuff],
        stuff_colors=[[82, 18, 128]] + [c["color"] for c in stuff],
        stuff_dataset_id_to_contiguous_id={c["id"]: i + 1 for i, c in enumerate(stuff)},
    )


def _load_panoptic(split, meta, limit=None, names=None):
    root, lroot = DATASET / split, label_root(split)
    data = json.loads((lroot / "annotations" / f"panoptic_{split}.json").read_text())
    images = {im["id"]: im for im in data["images"]}
    records = []
    for ann in sorted(data["annotations"], key=lambda a: a["file_name"]):
        im = images[ann["image_id"]]
        if names is not None and im["file_name"] not in names:
            continue
        segs = []
        for s in ann["segments_info"]:
            s = dict(s)
            cid = s["category_id"]
            if cid in meta["thing_dataset_id_to_contiguous_id"]:
                s["category_id"] = meta["thing_dataset_id_to_contiguous_id"][cid]
                s["isthing"] = True
            else:
                s["category_id"] = meta["stuff_dataset_id_to_contiguous_id"][cid]
                s["isthing"] = False
            segs.append(s)
        records.append(dict(
            file_name=str(root / "images" / im["file_name"]),
            image_id=im["id"], height=im["height"], width=im["width"],
            pan_seg_file_name=str(lroot / "annotations" / "panoptic_masks" / ann["file_name"]),
            segments_info=segs))
    return records[:limit] if limit else records


def _load_separated(split, name, limit=None, names=None):
    recs = load_coco_json(str(DERIVED / split / f"instances_{split}.json"),
                          str(DATASET / split / "images"), name)
    out = []
    for r in sorted(recs, key=lambda r: r["file_name"]):
        if names is not None and Path(r["file_name"]).name not in names:
            continue
        r["sem_seg_file_name"] = str(DERIVED / split / "semantic_masks" /
                                     Path(r["file_name"]).with_suffix(".png").name)
        out.append(r)
    return out[:limit] if limit else out


def register_all(subset_limit=None):
    """Register every split. With subset_limit, also register '<name>_subset'
    datasets holding N evenly spaced images (used only by smoke tests)."""
    cats = categories()
    pmeta, smeta = _panoptic_meta(cats), _separated_meta(cats)
    for split in SPLITS:
        root, lroot = DATASET / split, label_root(split)
        common = dict(
            evaluator_type="coco_panoptic_seg",
            image_root=str(root / "images"),
            panoptic_root=str(lroot / "annotations" / "panoptic_masks"),
            panoptic_json=str(lroot / "annotations" / f"panoptic_{split}.json"),
            label_version=LABELS,
            ignore_label=255,
        )
        variants = [("", None)]
        if subset_limit:
            variants.append(("_subset", subset_limit))
        for suffix, limit in variants:
            pname, sname = f"aquatic_{split}_panoptic{suffix}", f"aquatic_{split}{suffix}"
            if pname in DatasetCatalog.list():
                continue
            meta = dict(common)
            if limit:
                meta["panoptic_json"] = str(_subset_gt_json(split, limit))
            names = subset_names(split, limit) if limit else None
            DatasetCatalog.register(pname, lambda s=split, n=names: _load_panoptic(s, pmeta, names=n))
            MetadataCatalog.get(pname).set(label_divisor=1000, **meta, **pmeta)
            DatasetCatalog.register(sname, lambda s=split, d=sname, n=names: _load_separated(s, d, names=n))
            MetadataCatalog.get(sname).set(
                sem_seg_root=str(DERIVED / split / "semantic_masks"),
                json_file=str(DERIVED / split / f"instances_{split}.json"),
                **meta, **smeta)


def subset_names(split, limit):
    """`limit` image file names evenly spaced over the split (smoke tests)."""
    d = json.loads((label_root(split) / "annotations" / f"panoptic_{split}.json").read_text())
    names = sorted(im["file_name"] for im in d["images"])
    step = max(1, len(names) // limit)
    return set(names[::step][:limit])


def _subset_gt_json(split, limit):
    """Ground-truth JSON restricted to the subset images, so the official
    evaluator sees exactly the images that are predicted."""
    from .paths import REVISED
    out = REVISED / "runs_smoke" / "_subset_gt" / f"panoptic_{split}_spaced{limit}_{LABELS}.json"
    if not out.exists():
        d = json.loads((label_root(split) / "annotations" / f"panoptic_{split}.json").read_text())
        keep = subset_names(split, limit)
        ids = {im["id"] for im in d["images"] if im["file_name"] in keep}
        anns = [a for a in d["annotations"] if a["image_id"] in ids]
        d["annotations"] = anns
        d["images"] = [im for im in d["images"] if im["id"] in ids]
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(d))
    return out


def shared_augmentations(aug_cfg):
    """D4 geometric policy, identical for all five models.

    ResizeScale -> random scale of the 480x640 frame; FixedSizeCrop -> random
    480x640 crop, padding image with pad_value and masks with 255 (ignore/void);
    RandomFlip -> horizontal flip. Detectron2 applies the same transform to the
    image and every mask (masks use nearest-neighbour)."""
    h, w = aug_cfg["crop_height"], aug_cfg["crop_width"]
    augs = [
        T.ResizeScale(min_scale=aug_cfg["min_scale"], max_scale=aug_cfg["max_scale"],
                      target_height=h, target_width=w),
        T.FixedSizeCrop(crop_size=(h, w), pad=True,
                        pad_value=float(aug_cfg["image_pad_value"]), seg_pad_value=255),
    ]
    if aug_cfg.get("horizontal_flip", True):
        augs.append(T.RandomFlip(horizontal=True))
    return augs
