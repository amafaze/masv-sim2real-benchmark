#!/usr/bin/env python3
"""Hardware-independent compute cost per image (user-approved 2026-12-03).

Counts operations of the model's own inference forward pass at the native 640x480 input, batch 1,
with detectron2's FlopCountAnalysis (fvcore). fvcore counts one fused multiply-add as one "flop",
so the reported GFLOPs are billions of multiply-accumulates (the convention of the Detectron2,
MaskFormer and Mask2Former papers). The count is averaged over N test images because the panoptic
post-processing (and the number of kept segments) can depend on the image; operators fvcore cannot
count are listed in the output.

  ./run.sh MODEL flops.py MODEL --seed 42 [--run-dir DIR] [--images 20]
Writes results/flops_<model>.json.
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from aquatic_panoptic import paths  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--checkpoint", default="model_best.pth")
    ap.add_argument("--run-dir", type=Path)
    ap.add_argument("--images", type=int, default=20)
    a = ap.parse_args()

    import torch
    from detectron2.checkpoint import DetectionCheckpointer
    from detectron2.utils.analysis import FlopCountAnalysis

    from aquatic_panoptic.build import build
    from aquatic_panoptic.data import register_all

    run = a.run_dir or paths.RUNS / a.model / f"seed{a.seed}"
    register_all()
    cfg, Trainer, entry, _ = build(a.model, a.seed, run, num_workers=0)
    model = Trainer.build_model(cfg)
    DetectionCheckpointer(model).load(str(run / a.checkpoint))
    model.eval()
    data = Trainer.build_test_loader(cfg, cfg.DATASETS.TEST[0]).dataset
    totals, by_module, unsupported = [], None, {}
    with torch.no_grad():
        for i in range(a.images):
            fa = FlopCountAnalysis(model, [data[i]])
            fa.unsupported_ops_warnings(False).uncalled_modules_warnings(False)
            totals.append(fa.total() / 1e9)
            if by_module is None:
                by_module = {k: v / 1e9 for k, v in fa.by_module().items() if k.count(".") == 0 and k}
            for k, v in fa.unsupported_ops().items():
                unsupported[k] = unsupported.get(k, 0) + v
    res = dict(model=a.model, seed=a.seed, checkpoint=str(run / a.checkpoint), resolution=[640, 480],
               batch_size=1, images=a.images, counter="detectron2 FlopCountAnalysis (fvcore; 1 multiply-add = 1 flop)",
               gflops_mean=statistics.mean(totals), gflops_min=min(totals), gflops_max=max(totals),
               gflops_by_top_module=by_module, unsupported_ops=unsupported,
               parameters_m=sum(p.numel() for p in model.parameters()) / 1e6)
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    (out / f"flops_{a.model}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "unsupported_ops"}, indent=2))


if __name__ == "__main__":
    main()
