#!/usr/bin/env python3
"""Real-data reference for all 5 architectures: official COCO-panoptic weights, mapped to our classes.

    ./run.sh panoptic_fpn_r50 reference_coco_5models.py --model coco_panoptic_fpn_r50
    (first argument = the benchmark model with the same environment, see configs/coco_reference_5models.yaml)

Writes runs_reference/<model>/seed0/predictions/<split>/ in the same format as predict.py
(pngs + predictions.json + provenance.json), so evaluate.py / extra_metrics.py score it unchanged.
Inference only, official COCO test size, the class mapping is read unchanged from
configs/coco_reference.yaml. Each architecture reports its class ids differently; every one is
converted back to the COCO category NAME first, then mapped by name:
  - MaskFormer / Mask2Former: category_id = index into COCO_CATEGORIES (joint 133-class space)
  - Panoptic FPN: separate thing / stuff contiguous ids (SEPARATED metadata) -> COCO dataset id -> name
  - Panoptic-DeepLab: one map of category*label_divisor + instance (void = -1); category is joint.
Unmapped categories and void become "no prediction" (id 0).
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from PIL import Image  # noqa: E402

from aquatic_panoptic import paths  # noqa: E402

SRC = {"panoptic_core": "core", "mask2former": "mask2"}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def id2rgb(ids):
    rgb = np.zeros(ids.shape + (3,), dtype=np.uint8)
    for i in range(3):
        rgb[..., i] = ids % 256
        ids = ids // 256
    return rgb


def build(m):
    from detectron2.checkpoint import DetectionCheckpointer
    from detectron2.config import get_cfg
    from detectron2.modeling import build_model
    from detectron2.projects.deeplab import add_deeplab_config

    root = paths.SOURCES / SRC[m["env"]]
    cfg = get_cfg()
    kind = m["kind"]
    if kind == "panoptic_deeplab":
        sys.path.insert(0, str(root / "detectron2" / "projects" / "Panoptic-DeepLab"))
        from detectron2.projects.panoptic_deeplab import add_panoptic_deeplab_config
        add_deeplab_config(cfg)
        add_panoptic_deeplab_config(cfg)
    elif kind == "maskformer":
        sys.path.insert(0, str(root / "MaskFormer"))
        from mask_former import add_mask_former_config
        add_deeplab_config(cfg)
        add_mask_former_config(cfg)
    elif kind == "mask2former":
        sys.path.insert(0, str(root / "Mask2Former"))
        from mask2former import add_maskformer2_config
        from mask2former.maskformer_model import MaskFormer  # noqa: F401
        add_deeplab_config(cfg)
        add_maskformer2_config(cfg)
    cfg.merge_from_file(str(root / m["config"]))
    cfg.MODEL.WEIGHTS = str(HERE / m["weights"])
    if kind == "mask2former":
        cfg.MODEL.MASK_FORMER.TEST.PANOPTIC_ON = True
        cfg.MODEL.MASK_FORMER.TEST.SEMANTIC_ON = False
        cfg.MODEL.MASK_FORMER.TEST.INSTANCE_ON = False
    cfg.freeze()
    model = build_model(cfg)
    DetectionCheckpointer(model).load(cfg.MODEL.WEIGHTS)
    model.eval()
    return cfg, model


def segments(kind, out, names):
    """-> (int64 HxW segment-id map with 0 = no prediction, [(id, coco_name)])."""
    if kind == "panoptic_deeplab":
        from detectron2.data import MetadataCatalog
        img = out["panoptic_seg"][0].cpu().numpy().astype(np.int64)
        div = segments.div
        pan = np.zeros_like(img)
        segs = []
        for k, v in enumerate(v for v in np.unique(img) if v >= 0):
            pan[img == v] = k + 1
            segs.append((k + 1, names[int(v) // div]))
        return pan, segs
    pan, info = out["panoptic_seg"]
    pan = pan.cpu().numpy().astype(np.int64)
    if kind == "panoptic_fpn":
        # separated metadata uses SHORT stuff names ("sky", "tree", "water"), not the COCO panoptic
        # names; convert contiguous id -> COCO dataset id -> COCO panoptic name instead.
        thing_inv, stuff_inv, id2name = segments.sep
        segs = [(int(s["id"]), id2name[(thing_inv if s["isthing"] else stuff_inv)[int(s["category_id"])]])
                for s in info]
    else:
        segs = [(int(s["id"]), names[int(s["category_id"])]) for s in info]
    return pan, segs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--split", default="real_image_test", choices=("real_image_test",))
    ap.add_argument("--show", type=int, default=3, help="print COCO names found + mapping for the first N images")
    a = ap.parse_args()
    m = yaml.safe_load((paths.CONFIGS / "coco_reference_5models.yaml").read_text())["models"][a.model]
    mapping = yaml.safe_load((paths.CONFIGS / "coco_reference.yaml").read_text())["mapping"]
    if sha256(HERE / m["weights"]) != m["weights_sha256"]:
        raise SystemExit("reference weights do not match the recorded SHA-256")

    import torch
    from detectron2.data import MetadataCatalog
    from detectron2.data import transforms as T
    from detectron2.data.datasets.builtin_meta import COCO_CATEGORIES

    names = [c["name"] for c in COCO_CATEGORIES]
    if set(mapping) - set(names):
        raise SystemExit(f"mapping names not in COCO panoptic: {set(mapping) - set(names)}")
    cfg, model = build(m)
    if m["kind"] == "panoptic_deeplab":
        meta = MetadataCatalog.get(cfg.DATASETS.TRAIN[0])
        assert list(meta.stuff_classes) == names, "Panoptic-DeepLab metadata is not the joint COCO space"
        segments.div = meta.label_divisor
    if m["kind"] == "panoptic_fpn":
        sep = MetadataCatalog.get("coco_2017_val_panoptic_separated")
        segments.sep = ({v: k for k, v in sep.thing_dataset_id_to_contiguous_id.items()},
                        {v: k for k, v in sep.stuff_dataset_id_to_contiguous_id.items()},
                        {c["id"]: c["name"] for c in COCO_CATEGORIES})
    aug = T.ResizeShortestEdge([cfg.INPUT.MIN_SIZE_TEST, cfg.INPUT.MIN_SIZE_TEST], cfg.INPUT.MAX_SIZE_TEST)

    lroot = paths.label_root(a.split)
    gt_json = lroot / "annotations" / f"panoptic_{a.split}.json"
    gt = json.loads(gt_json.read_text())
    images = {im["id"]: im for im in gt["images"]}
    out_dir = paths.REVISED / "runs_reference" / a.model / "seed0" / "predictions" / a.split
    if (out_dir / "provenance.json").exists():
        raise SystemExit(f"already done: {out_dir}")
    (out_dir / "pngs").mkdir(parents=True, exist_ok=True)
    anns, kept, dropped, void_px, tot_px = [], 0, 0, 0, 0
    found = {}
    for n, ann in enumerate(sorted(gt["annotations"], key=lambda x: x["file_name"])):
        im = images[ann["image_id"]]
        bgr = np.asarray(Image.open(paths.DATASET / a.split / "images" / im["file_name"]).convert("RGB"))[:, :, ::-1]
        h, w = bgr.shape[:2]
        inp = aug.get_transform(bgr).apply_image(bgr)
        x = torch.as_tensor(np.ascontiguousarray(inp.transpose(2, 0, 1)))
        if cfg.INPUT.FORMAT == "RGB":
            x = x.flip(0)
        with torch.no_grad():
            out = model([{"image": x.to(cfg.MODEL.DEVICE), "height": h, "width": w}])[0]
        pan, segs = segments(m["kind"], out, names)
        assert pan.shape == (h, w), (pan.shape, h, w)
        info, shown = [], []
        for sid, name in segs:
            c = mapping.get(name)
            found[name] = found.get(name, 0) + 1
            shown.append(f"{name}->{c}")
            if c is None:
                pan[pan == sid] = 0
                dropped += 1
                continue
            info.append(dict(id=sid, category_id=int(c), iscrowd=0, area=int((pan == sid).sum()), coco_category=name))
            kept += 1
        if n < a.show:
            print(f"{im['file_name']}: {', '.join(shown)}")
        void_px += int((pan == 0).sum()); tot_px += pan.size
        Image.fromarray(id2rgb(pan)).save(out_dir / "pngs" / ann["file_name"])
        anns.append(dict(image_id=ann["image_id"], file_name=ann["file_name"], segments_info=info))
    gt["annotations"] = anns
    (out_dir / "predictions.json").write_text(json.dumps(gt))
    (out_dir / "provenance.json").write_text(json.dumps(dict(
        model=a.model, kind=m["kind"], config=m["config"], weights=str(HERE / m["weights"]),
        weights_url=m["weights_url"], weights_sha256=m["weights_sha256"], split=a.split,
        mapping_source="configs/coco_reference.yaml", mapping=mapping,
        test_size=[cfg.INPUT.MIN_SIZE_TEST, cfg.INPUT.MAX_SIZE_TEST], gt_json=str(gt_json),
        gt_dir=str(lroot / "annotations" / "panoptic_masks"), images=len(anns), segments_kept=kept,
        segments_dropped_unmapped=dropped, no_prediction_pixel_fraction=void_px / tot_px,
        coco_categories_found=dict(sorted(found.items(), key=lambda kv: -kv[1]))), indent=2))
    print(f"{len(anns)} images -> {out_dir}  kept {kept}, unmapped dropped {dropped}, "
          f"no-prediction pixels {100 * void_px / tot_px:.1f}%")


if __name__ == "__main__":
    main()
