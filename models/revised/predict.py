#!/usr/bin/env python3
"""Run a trained checkpoint on a split and save COCO-panoptic predictions.

  ./run.sh MODEL predict.py MODEL --seed 42 --split test
  ./run.sh MODEL predict.py MODEL --seed 42 --split real_image_test   # needs lock

Writes runs/<model>/seed<seed>/predictions/<split>/{pngs/, predictions.json,
provenance.json}. Images are processed at native 640x480, batch 1, no TTA.

Real images are protected: inference on real_image_test is refused unless
runs/selection_lock.json exists (written by lock_selection.py after all 15
runs are selected on synthetic validation) and the checkpoint's SHA-256 is
listed in it. This enforces "real images only after all decisions".
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from aquatic_panoptic import paths  # noqa: E402

SPLITS = ("train", "val", "test", "real_image_test")   # train: overfit checks only (--subset)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--split", choices=SPLITS, required=True)
    ap.add_argument("--checkpoint", default="model_best.pth")
    ap.add_argument("--run-dir", type=Path)
    ap.add_argument("--subset", type=int, help="testing only: first N evenly spaced images")
    a = ap.parse_args()

    if a.split == "train" and not a.subset:
        raise SystemExit("--split train is only for overfit checks and requires --subset.")
    run = a.run_dir or paths.RUNS / a.model / f"seed{a.seed}"
    ckpt = run / a.checkpoint
    if not ckpt.exists():
        raise SystemExit(f"Checkpoint not found: {ckpt}")
    digest = sha256(ckpt)
    if a.split == "real_image_test":
        lock = paths.RUNS / "selection_lock.json"
        if not lock.exists():
            raise SystemExit("Refusing real-image inference: runs/selection_lock.json does not exist. "
                             "Finish all training and run lock_selection.py first.")
        allowed = {r["sha256"] for r in json.loads(lock.read_text())["runs"]}
        if digest not in allowed:
            raise SystemExit(f"Refusing real-image inference: {ckpt} is not in the selection lock.")

    import torch
    from detectron2.checkpoint import DetectionCheckpointer
    from detectron2.data import MetadataCatalog
    from detectron2.evaluation import COCOPanopticEvaluator, inference_on_dataset

    from aquatic_panoptic.build import build
    from aquatic_panoptic.data import register_all

    register_all(subset_limit=a.subset)
    out = run / "predictions" / (a.split + (f"_subset{a.subset}" if a.subset else ""))
    cfg, Trainer, entry, _ = build(a.model, a.seed, run, num_workers=2,
                                   val_set=f"aquatic_{a.split}" + ("_subset" if a.subset else ""))
    ds = cfg.DATASETS.TEST[0]
    model = Trainer.build_model(cfg)
    DetectionCheckpointer(model).load(str(ckpt))
    model.eval()

    class SavingEvaluator(COCOPanopticEvaluator):
        """Official prediction conversion; writes PNGs + JSON instead of a temp dir."""

        def evaluate(self):
            (out / "pngs").mkdir(parents=True, exist_ok=True)
            for p in self._predictions:
                with open(out / "pngs" / p["file_name"], "wb") as f:
                    f.write(p.pop("png_string"))
            gt = json.loads(Path(MetadataCatalog.get(ds).panoptic_json).read_text())
            gt["annotations"] = self._predictions
            (out / "predictions.json").write_text(json.dumps(gt))
            return {}

    loader = Trainer.build_test_loader(cfg, ds)
    with torch.no_grad():
        inference_on_dataset(model, loader, SavingEvaluator(ds, str(out)))
    (out / "provenance.json").write_text(json.dumps(dict(
        model=a.model, seed=a.seed, split=a.split, checkpoint=str(ckpt), checkpoint_sha256=digest,
        dataset=ds, gt_json=MetadataCatalog.get(ds).panoptic_json,
        gt_dir=MetadataCatalog.get(ds).panoptic_root, images=len(loader.dataset)), indent=2))
    print(f"Saved predictions for {len(loader.dataset)} images to {out}")


if __name__ == "__main__":
    main()
