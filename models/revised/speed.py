#!/usr/bin/env python3
"""Inference speed on the fixed comparison device: one NVIDIA A100 of the
training server (decision 2026-11-28; replaces the earlier laptop plan).
Run only after all training has finished, on an otherwise idle GPU: the
script refuses to start if another process is using the selected GPU.

Batch 1, native 640x480, the model's own inference path including panoptic
post-processing, images pre-loaded (disk I/O excluded), CUDA synchronised
around each forward pass. FP32 unless --amp. Reported as relative speed
between models; no claim about the robot's onboard computer.
--tag (added 2026-12-03, user-approved): repeat the timing on a second device (the laptop's RTX 4070
Laptop GPU) without overwriting the A100 results.

  CUDA_VISIBLE_DEVICES=0 ./run.sh MODEL speed.py MODEL --seed 42 [--warmup 50 --timed 500]
Writes results/speed_<model>_seed<seed>.json.
"""
import os
import subprocess
import argparse
import json
import platform
import statistics
import sys
import time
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
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--timed", type=int, default=500)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--tag", default="", help="output suffix for a second device, e.g. laptop_rtx4070 (2026-12-03)")
    ap.add_argument("--allow-busy-gpu", action="store_true", help="skip the idle-GPU check (not for paper numbers)")
    a = ap.parse_args()

    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    if not a.allow_busy_gpu:
        busy = subprocess.run(["nvidia-smi", "-i", gpu, "--query-compute-apps=pid", "--format=csv,noheader"],
                              capture_output=True, text=True, check=True).stdout.split()
        if busy:
            raise SystemExit(f"GPU {gpu} is in use by PIDs {busy}; speed must be timed on an idle GPU.")

    import torch
    from detectron2.checkpoint import DetectionCheckpointer
    from detectron2.data import DatasetCatalog

    from aquatic_panoptic.build import build
    from aquatic_panoptic.data import register_all

    run = a.run_dir or paths.RUNS / a.model / f"seed{a.seed}"
    register_all()
    cfg, Trainer, entry, _ = build(a.model, a.seed, run, num_workers=0)
    model = Trainer.build_model(cfg)
    DetectionCheckpointer(model).load(str(run / a.checkpoint))
    model.eval()
    mapper_test = Trainer.build_test_loader(cfg, cfg.DATASETS.TEST[0]).dataset
    n = a.warmup + a.timed
    inputs = [mapper_test[i % len(mapper_test)] for i in range(min(n, len(mapper_test)))]
    times = []
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad(), torch.autocast("cuda", enabled=a.amp):
        for i in range(n):
            x = [inputs[i % len(inputs)]]
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            model(x)
            torch.cuda.synchronize()
            if i >= a.warmup:
                times.append(time.perf_counter() - t0)
    ms = [t * 1000 for t in times]
    res = dict(model=a.model, seed=a.seed, gpu=torch.cuda.get_device_name(0), gpu_index=gpu,
               gpu_idle_checked=not a.allow_busy_gpu, torch=torch.__version__, host=platform.node(),
               precision="amp-fp16" if a.amp else "fp32", batch_size=1, resolution=[640, 480],
               warmup=a.warmup, timed=a.timed, latency_ms_mean=statistics.mean(ms),
               latency_ms_median=statistics.median(ms), latency_ms_p95=sorted(ms)[int(0.95 * len(ms)) - 1],
               fps_mean=1000 / statistics.mean(ms), peak_vram_gib=torch.cuda.max_memory_allocated() / 2**30,
               parameters_m=sum(p.numel() for p in model.parameters()) / 1e6)
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    (out / f"speed_{a.model}_seed{a.seed}{'_' + a.tag if a.tag else ''}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
