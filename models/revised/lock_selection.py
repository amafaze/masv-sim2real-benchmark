#!/usr/bin/env python3
"""Freeze checkpoint selection for all 15 runs before any real-image use.

Requires every (model, seed) run to be completed with model_best.pth selected
on synthetic validation PQ. Writes runs/selection_lock.json with the SHA-256
of each selected checkpoint, its validation PQ and iteration. After this file
exists, no training or selection decision may change; predict.py only allows
real-image inference for checkpoints listed here.
"""
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from aquatic_panoptic import paths  # noqa: E402


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def amend(model, reason):
    """Replace the entries of ONE retrained model in an existing lock (2026-12-01: Panoptic FPN
    retrained after the padding fix). Every other entry must still match its file exactly."""
    lock = paths.RUNS / "selection_lock.json"
    old = json.loads(lock.read_text())
    keep = [r for r in old["runs"] if r["model"] != model]
    bad = [r["checkpoint"] for r in keep if sha256(paths.RUNS / r["checkpoint"]) != r["sha256"]]
    if bad:
        raise SystemExit(f"Other locked checkpoints changed; refusing: {bad}")
    seeds = yaml.safe_load((paths.CONFIGS / "study.yaml").read_text())["seeds"]
    new = []
    for s in seeds:
        run = paths.RUNS / model / f"seed{s}"
        state = json.loads((run / "run_state.json").read_text())
        b = json.loads((run / "best_metric.json").read_text())
        if state.get("status") != "completed":
            raise SystemExit(f"{model} seed {s} not completed")
        ck = run / "model_best.pth"
        new.append(dict(model=model, seed=s, checkpoint=str(ck.relative_to(paths.RUNS)), sha256=sha256(ck),
                        val_metric=b["metric"], val_value=b["best_metric"],
                        val_iter=min(b["best_iter"] + 1, state.get("last_iter") or b["best_iter"] + 1),
                        max_iter=state.get("last_iter")))
    backup = lock.with_name(f"selection_lock_before_amend_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    backup.write_text(lock.read_text())
    order = list(yaml.safe_load((paths.CONFIGS / "models.yaml").read_text())["models"])
    rows = sorted(keep + new, key=lambda r: (order.index(r["model"]), r["seed"]))
    amendments = old.get("amendments", []) + [dict(
        time=datetime.now(timezone.utc).isoformat(timespec="seconds"), model=model, reason=reason,
        previous_lock=backup.name)]
    lock.write_text(json.dumps(dict(created=old["created"], rule=old["rule"], amendments=amendments, runs=rows), indent=2))
    print(f"Amended {model} ({len(new)} runs) in {lock}; previous version saved as {backup.name}")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--amend":
        return amend(sys.argv[2], " ".join(sys.argv[3:]) or "retrained")
    models = list(yaml.safe_load((paths.CONFIGS / "models.yaml").read_text())["models"])
    seeds = yaml.safe_load((paths.CONFIGS / "study.yaml").read_text())["seeds"]
    lock = paths.RUNS / "selection_lock.json"
    if lock.exists():
        raise SystemExit(f"{lock} already exists; selection is frozen.")
    rows, problems = [], []
    for m in models:
        for s in seeds:
            run = paths.RUNS / m / f"seed{s}"
            state = json.loads((run / "run_state.json").read_text()) if (run / "run_state.json").exists() else {}
            best = run / "best_metric.json"
            ck = run / "model_best.pth"
            if state.get("status") != "completed" or not best.exists() or not ck.exists():
                problems.append(f"{m} seed {s}: status={state.get('status')}, best={best.exists()}, ckpt={ck.exists()}")
                continue
            b = json.loads(best.read_text())
            rows.append(dict(model=m, seed=s, checkpoint=str(ck.relative_to(paths.RUNS)), sha256=sha256(ck),
                             # periodic evals record the 0-based iteration; the final eval records max_iter
                             val_metric=b["metric"], val_value=b["best_metric"],
                             val_iter=min(b["best_iter"] + 1, state.get("last_iter") or b["best_iter"] + 1),
                             max_iter=state.get("last_iter")))
    if problems:
        raise SystemExit("Cannot lock selection:\n  " + "\n  ".join(problems))
    lock.write_text(json.dumps(dict(created=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                    rule="model_best.pth = max synthetic validation PQ",
                                    runs=rows), indent=2))
    print(f"Locked {len(rows)} checkpoints in {lock}")


if __name__ == "__main__":
    main()
