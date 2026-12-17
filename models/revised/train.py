#!/usr/bin/env python3
"""Train one (model, seed) run of the revised study.

Full run (server):   python train.py MODEL --seed 42
Resume:              python train.py MODEL --seed 42 --resume
Config check only:   python train.py MODEL --seed 42 --check
Smoke test (laptop): python train.py MODEL --seed 42 --smoke

Outputs: runs/<model>/seed<seed>/ (or runs_smoke/ for --smoke):
  config.yaml, run_manifest.json, weight_load_report.json, log.txt,
  metrics.json, model_best.pth, best_metric.json, model_final.pth,
  periodic checkpoints (last 2), run_state.json
"""
import argparse
import hashlib
import json
import os
import platform
import random
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from aquatic_panoptic import paths  # noqa: E402


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit(path):
    try:
        return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"],
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def update_state(path, **kw):
    s = json.loads(path.read_text()) if path.exists() else {}
    s.update(kw)
    path.write_text(json.dumps(s, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--check", action="store_true", help="build config + verify weights, no training")
    ap.add_argument("--smoke", action="store_true", help="short laptop test (not a training run)")
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--epochs", type=float)
    ap.add_argument("--max-iter", type=int)
    ap.add_argument("--eval-period", type=int)
    ap.add_argument("--checkpoint-period", type=int)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("AQUATIC_WORKERS", 8)))
    ap.add_argument("--output", type=Path)
    ap.add_argument("--stop-at-iter", type=int, help="testing only: simulate a crash at this iteration")
    ap.add_argument("--overfit", action="store_true",
                    help="testing only: train and validate on the same 16 training images")
    ap.add_argument("--benchmark", action="store_true",
                    help="timing only: no validation, no best checkpoint (output runs_bench/)")
    ap.add_argument("--base-lr", type=float,
                    help="testing only (smoke/overfit/benchmark): override the official base LR, e.g. "
                         "to scale SGD for batch 2 on the laptop. Refused for real training runs.")
    a = ap.parse_args()
    if a.overfit:
        a.smoke = True
    if a.base_lr is not None and not (a.smoke or a.benchmark or a.check):
        raise SystemExit("--base-lr is only allowed for test runs; study runs use the official learning rate.")

    import numpy as np
    import torch
    from detectron2.utils import comm
    from detectron2.utils.env import seed_all_rng
    from detectron2.utils.logger import setup_logger

    from aquatic_panoptic.build import backbone_load_report, build
    from aquatic_panoptic.data import register_all

    if a.smoke:
        # small but complete: train, validate on 16 images, checkpoint, select best
        a.batch_size = a.batch_size or 2
        a.max_iter = a.max_iter or 60
        a.eval_period = a.eval_period or 30
        a.checkpoint_period = a.checkpoint_period or 20
        a.workers = min(a.workers, 2)
    base = (paths.REVISED / "runs_smoke" if a.smoke else paths.REVISED / "runs_check" if a.check
            else paths.REVISED / "runs_bench" if a.benchmark else paths.RUNS)
    out = a.output or base / a.model / (f"overfit_seed{a.seed}" if a.overfit else f"seed{a.seed}")

    if (out / "last_checkpoint").exists() and not (a.resume or a.check):
        raise SystemExit(f"{out} already has checkpoints; use --resume (refusing to overwrite).")
    if a.resume and not (out / "last_checkpoint").exists():
        raise SystemExit(f"Nothing to resume in {out}.")

    register_all(subset_limit=16 if a.smoke else None)
    cfg, Trainer, entry, study = build(
        a.model, a.seed, out, batch_size=a.batch_size, epochs=a.epochs, max_iter=a.max_iter,
        eval_period=a.eval_period, checkpoint_period=a.checkpoint_period, num_workers=a.workers,
        train_set="aquatic_train_subset" if a.overfit else "aquatic_train",
        val_set="aquatic_train_subset" if a.overfit else "aquatic_val_subset" if a.smoke else "aquatic_val",
        no_eval=a.benchmark)
    if a.base_lr is not None:
        cfg.defrost()
        cfg.SOLVER.BASE_LR = a.base_lr
        cfg.freeze()

    if out.exists() and not (a.resume or a.check):
        # A fresh start after an attempt that failed before its first checkpoint:
        # move the leftovers aside so metrics.json is not appended to.
        leftovers = [p for p in out.iterdir() if p.name not in ("previous_attempts", "console.log")]
        if leftovers:
            dest = out / "previous_attempts" / datetime.now().strftime("%Y%m%d_%H%M%S")
            dest.mkdir(parents=True)
            for p in leftovers:
                shutil.move(str(p), str(dest / p.name))
    if a.resume and (out / "config.yaml").exists():
        # Refuse to resume with different settings (worker count may differ).
        # Compare parsed values, not text: tuples and lists serialise differently.
        import yaml
        old = yaml.safe_load((out / "config.yaml").read_text())
        new = yaml.safe_load(cfg.dump())
        old["DATALOADER"]["NUM_WORKERS"] = new["DATALOADER"]["NUM_WORKERS"]
        old["AQUATIC"].setdefault("LABELS", "v1")      # runs started before label versions existed
        if new != old:
            raise SystemExit(f"Configuration differs from the one this run started with ({out / 'config.yaml'}); "
                             "refusing to resume.")

    out.mkdir(parents=True, exist_ok=True)
    setup_logger(output=str(out / "log.txt"), distributed_rank=comm.get_rank(), name="detectron2")
    setup_logger(output=str(out / "log.txt"), distributed_rank=comm.get_rank(), name="fvcore")
    logger = setup_logger(output=str(out / "log.txt"), name="aquatic")

    # Seed everything (Python, NumPy, torch, CUDA). Data order and dataloader
    # workers derive from cfg.SEED inside Detectron2.
    seed_all_rng(cfg.SEED)
    random.seed(cfg.SEED)
    np.random.seed(cfg.SEED)
    torch.manual_seed(cfg.SEED)
    torch.cuda.manual_seed_all(cfg.SEED)
    torch.backends.cudnn.benchmark = False

    (out / "config.yaml").write_text(cfg.dump())
    report = backbone_load_report(cfg, Trainer, entry)
    (out / "weight_load_report.json").write_text(json.dumps(report, indent=2))
    logger.info("Backbone load: %s loaded / %s backbone tensors; %s non-backbone tensors newly "
                "initialised; ok=%s", report["backbone_loaded_tensors"], report["backbone_tensors"],
                report["non_backbone_tensors"], report["ok"])
    if not report["ok"]:
        raise SystemExit(f"Weight-loading check FAILED; see {out / 'weight_load_report.json'}")

    src_key = {"panoptic_core": "core", "mask2former": "mask2"}[entry["environment"]]
    manifest = dict(
        model=a.model, display_name=entry["display_name"], seed=a.seed, smoke=a.smoke,
        created=now(), host=platform.node(), python=platform.python_version(),
        torch=torch.__version__, cuda_runtime=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        official_config=entry["config"], imagenet_weights=entry["imagenet_weights"],
        imagenet_weights_sha256=sha256(cfg.MODEL.WEIGHTS),
        batch_size=cfg.SOLVER.IMS_PER_BATCH, max_iter=cfg.SOLVER.MAX_ITER,
        iterations_per_epoch=cfg.AQUATIC.ITERATIONS_PER_EPOCH,
        epochs=cfg.SOLVER.MAX_ITER / cfg.AQUATIC.ITERATIONS_PER_EPOCH,
        optimizer=cfg.SOLVER.get("OPTIMIZER", "SGD"), base_lr=cfg.SOLVER.BASE_LR,
        lr_scheduler=cfg.SOLVER.LR_SCHEDULER_NAME, steps=list(cfg.SOLVER.STEPS),
        weight_decay=cfg.SOLVER.WEIGHT_DECAY, warmup_iters=cfg.SOLVER.WARMUP_ITERS,
        warmup_factor=cfg.SOLVER.WARMUP_FACTOR, amp=cfg.SOLVER.AMP.ENABLED,
        clip_gradients=dict(cfg.SOLVER.CLIP_GRADIENTS),
        backbone_multiplier=cfg.SOLVER.get("BACKBONE_MULTIPLIER", 1.0),
        augmentation=dict(cfg.AQUATIC.AUGMENTATION),
        train_set=cfg.DATASETS.TRAIN[0], selection_set=cfg.DATASETS.TEST[0],
        selection_metric=cfg.AQUATIC.SELECTION_METRIC,
        source_commits={d.name: git_commit(d) for d in (paths.SOURCES / src_key).iterdir() if d.is_dir()},
        split_lists_sha256={s: sha256(paths.FROZEN / f"split_{s}.txt") for s in ("train", "val")},
        label_version=paths.LABELS,
        label_json_sha256={s: sha256(paths.label_root(s) / "annotations" / f"panoptic_{s}.json")
                           for s in ("train", "val")},
        test_only_base_lr_override=a.base_lr,
    )
    if not (a.resume and (out / "run_manifest.json").exists()):   # keep the original record on resume
        (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2))
    if a.check:
        print(json.dumps({k: manifest[k] for k in (
            "model", "batch_size", "max_iter", "epochs", "optimizer", "base_lr", "lr_scheduler",
            "steps", "weight_decay", "warmup_iters", "warmup_factor", "clip_gradients",
            "backbone_multiplier", "amp")}, indent=2))
        print("weight check ok:", report["ok"])
        return

    state = out / "run_state.json"
    if a.resume and state.exists():
        prev = json.loads(state.read_text())
        resumes = prev.get("resumes", []) + [dict(time=now(), host=manifest["host"], gpu=manifest["gpu"],
                                                  previous_status=prev.get("status"),
                                                  previous_last_iter=prev.get("last_iter"))]
        update_state(state, status="running", resumed=True, resumes=resumes)
    else:
        update_state(state, status="running", started=now(), resumed=False, gpu=manifest["gpu"])
    trainer = Trainer(cfg)
    trainer.resume_or_load(resume=a.resume)
    if a.stop_at_iter:
        from detectron2.engine import HookBase

        class Crash(HookBase):
            def after_step(self):
                if self.trainer.iter + 1 >= a.stop_at_iter:
                    raise RuntimeError(f"simulated crash at iteration {self.trainer.iter + 1}")
        trainer.register_hooks([Crash()])
    t0 = time.time()
    try:
        trainer.train()
    except BaseException as e:
        update_state(state, status="interrupted" if isinstance(e, KeyboardInterrupt) else "failed",
                     stopped=now(), last_iter=trainer.iter, error=repr(e),
                     wall_seconds=round(time.time() - t0, 1))
        raise
    best = json.loads((out / "best_metric.json").read_text()) if (out / "best_metric.json").exists() else None
    update_state(state, status="completed", completed=now(), last_iter=cfg.SOLVER.MAX_ITER,
                 wall_seconds=round(time.time() - t0, 1), best=best,
                 peak_vram_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    logger.info("Completed %s seed %s; best %s", a.model, a.seed, best)


if __name__ == "__main__":
    main()
