#!/usr/bin/env python3
"""Extra analyses from saved predictions (predict.py), next to evaluate.py.
Added 2026-11-29 (user request: kept from the original paper).

Per (model, seed), over one split and protocol:
  1 mIoU            semantic IoU per class from the panoptic outputs (pixel class =
                    class of its segment; GT void ignored; protocol GT-void classes,
                    e.g. real "rock", also ignored), accumulated over the whole split.
  2 pixel confusion GT class x predicted class pixel counts (+ "unlabeled" when the
                    model predicts void). Reported row-normalised (where does GT water
                    go?) and column-normalised (what is under predicted water?).
  3 size sensitivity PQ when GT segments smaller than N px are set to ignore
                    (N = 0, 20, 50, 100; N = 0 is the standard PQ of evaluate.py).
                    Predictions are not filtered; a prediction lying mostly on an
                    ignored region is not a false positive (standard void rule).
Means and SD over seeds. Nothing here influences training or selection.

  ./run.sh tools extra_metrics.py --split test --protocol synthetic_all
  ./run.sh tools extra_metrics.py --split real_image_test --protocol real_tree_region --sizes 0
  ./run.sh tools extra_metrics.py --self-test     # GT scored against itself: mIoU 100, PQ 100
Writes results/final_v2/extra_<split>_<protocol>.json
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from aquatic_panoptic import paths  # noqa: E402
from aquatic_panoptic.panoptic_eval import VOID, Protocol, image_stats, load_split, rgb2id, summarize  # noqa: E402

CATS = json.loads((paths.DATASET / "classes.json").read_text())["categories"]
N_CAT = max(c["id"] for c in CATS) + 1
NAMES = {c["id"]: c["name"] for c in CATS}
UNL = N_CAT                      # column index: predicted void / unlabeled


def semantic(ids, segs):
    """Pixel class map; void / unknown segment -> UNL."""
    u, inv = np.unique(ids, return_inverse=True)
    lut = np.array([segs.get(int(k), UNL) if k != VOID else UNL for k in u], dtype=np.int64)
    return lut[inv].reshape(ids.shape)


def run_one(job):
    gt_json, gt_dir, pred_json, pred_dir, proto_d, proto_name, sizes = job
    proto = Protocol.from_dict(proto_name, proto_d)
    gt, _ = load_split(gt_json, gt_dir)
    pred, _ = load_split(pred_json, pred_dir)
    conf = np.zeros((N_CAT + 1, N_CAT + 1), dtype=np.int64)
    size_st = {n: np.zeros((N_CAT, 3, 4)) for n in sizes}
    void_cats = set(proto.gt_void_categories)
    for im in sorted(gt):
        gpath, gsegs, gcrowd = gt[im]
        ppath, psegs, _ = pred[im]
        g = rgb2id(Image.open(gpath).convert("RGB")).astype(np.int64)
        p = rgb2id(Image.open(ppath).convert("RGB")).astype(np.int64)
        # 1+2 semantic confusion (GT protocol-void classes ignored like void)
        gs = semantic(g, {k: (UNL if c in void_cats else c) for k, c in gsegs.items()})
        ps = semantic(p, psegs)
        keep = gs != UNL
        conf += np.bincount(gs[keep] * (N_CAT + 1) + ps[keep], minlength=(N_CAT + 1) ** 2).reshape(N_CAT + 1, N_CAT + 1)
        # 3 size sensitivity: GT segments (non-crowd) < N px -> void
        u, c = np.unique(g, return_counts=True)
        area = dict(zip(u.tolist(), c.tolist()))
        for n in sizes:
            if n == 0:
                g2, s2 = g, gsegs
            else:
                tiny = [k for k in gsegs if area.get(k, 0) < n and k not in gcrowd]
                g2 = g.copy()
                if tiny:
                    g2[np.isin(g, tiny)] = VOID
                s2 = {k: v for k, v in gsegs.items() if k not in tiny}
            size_st[n] += image_stats(g2, s2, gcrowd & set(s2), p, psegs, N_CAT, proto)
    return conf, size_st


def iou_from_conf(conf, eval_ids):
    out = {}
    for c in eval_ids:
        tp = conf[c, c]
        fn = conf[c, :].sum() - tp            # GT c predicted as anything else (incl. unlabeled)
        fp = conf[:N_CAT, c].sum() - tp       # predicted c on GT pixels of other (non-ignored) classes
        den = tp + fp + fn
        if den:
            out[NAMES[c]] = 100.0 * tp / den
    return out


def mean_sd(vals):
    v = np.array(vals, dtype=float)
    return dict(mean=float(np.nanmean(v)), sd=float(np.nanstd(v, ddof=1)) if len(v) > 1 else 0.0)


def self_test(split, n_images):
    """Score the GT of a split against itself on the first n images."""
    import tempfile
    src = json.loads((paths.label_root(split) / "annotations" / f"panoptic_{split}.json").read_text())
    src["annotations"] = sorted(src["annotations"], key=lambda a: a["image_id"])[:n_images]
    keep = {a["image_id"] for a in src["annotations"]}
    src["images"] = [i for i in src["images"] if i["id"] in keep]
    tmp = Path(tempfile.mkdtemp()) / "gt.json"
    tmp.write_text(json.dumps(src))
    d = paths.label_root(split) / "annotations" / "panoptic_masks"
    conf, st = run_one((tmp, d, tmp, d, {}, "synthetic_all", (0, 50)))
    miou = iou_from_conf(conf, range(N_CAT))
    pq0 = summarize(st[0], CATS)["All"]["PQ"]
    pq50 = summarize(st[50], CATS)["All"]["PQ"]
    off = conf[:N_CAT, :].sum() - np.trace(conf[:N_CAT, :N_CAT])
    print(f"self-test {split} {n_images} images: mIoU {np.mean(list(miou.values())):.4f}, "
          f"off-diagonal px {off}, PQ(N=0) {pq0:.4f}, PQ(N=50) {pq50:.4f}")
    ok = abs(np.mean(list(miou.values())) - 100) < 1e-9 and off == 0 and abs(pq0 - 100) < 1e-9 and abs(pq50 - 100) < 1e-9
    print("PASS" if ok else "FAIL")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("val", "test", "real_image_test"))
    ap.add_argument("--protocol")
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--seeds", nargs="*", type=int)
    ap.add_argument("--sizes", nargs="*", type=int, default=[0, 20, 50, 100])
    ap.add_argument("--runs-root", type=Path, default=paths.RUNS)
    ap.add_argument("--workers", type=int, default=15)
    ap.add_argument("--out", type=Path, default=HERE / "results" / "final_v2")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--self-test-images", type=int, default=40)
    a = ap.parse_args()
    if a.self_test:
        sys.exit(0 if self_test(a.split or "val", a.self_test_images) else 1)

    protos = yaml.safe_load((paths.CONFIGS / "protocols.yaml").read_text())["protocols"]
    pd = protos[a.protocol]
    if pd.get("status") != "final":
        raise SystemExit(f"Protocol {a.protocol} is not final.")
    proto = Protocol.from_dict(a.protocol, pd)
    eval_ids = proto.eval_categories or list(range(N_CAT))
    models = a.models or list(yaml.safe_load((paths.CONFIGS / "models.yaml").read_text())["models"])
    seeds = a.seeds or yaml.safe_load((paths.CONFIGS / "study.yaml").read_text())["seeds"]

    jobs, keys = [], []
    for m in models:
        for s in seeds:
            pdir = a.runs_root / m / f"seed{s}" / "predictions" / a.split
            prov = json.loads((pdir / "provenance.json").read_text())
            jobs.append((prov["gt_json"], prov["gt_dir"], pdir / "predictions.json", pdir / "pngs",
                         pd, a.protocol, tuple(a.sizes)))
            keys.append((m, s))
    with ProcessPoolExecutor(max_workers=min(a.workers, len(jobs))) as ex:
        results = dict(zip(keys, ex.map(run_one, jobs)))

    col_names = [NAMES[i] for i in range(N_CAT)] + ["unlabeled"]
    report = dict(split=a.split, protocol=a.protocol, label_version=paths.LABELS, seeds=seeds,
                  eval_classes=[NAMES[i] for i in eval_ids], sizes_px=a.sizes,
                  notes="mIoU accumulated over the split per seed; confusion in percent, mean over seeds",
                  models={})
    for m in models:
        confs = [results[(m, s)][0] for s in seeds]
        ious = [iou_from_conf(c, eval_ids) for c in confs]
        miou = [float(np.mean(list(i.values()))) for i in ious]
        row_pct = np.mean([100 * c / np.maximum(c.sum(1, keepdims=True), 1) for c in confs], 0)
        col_pct = np.mean([100 * c / np.maximum(c.sum(0, keepdims=True), 1) for c in confs], 0)
        e = dict(mIoU=dict(mean_sd(miou), per_seed=dict(zip(map(str, seeds), miou))),
                 per_class_IoU={NAMES[c]: mean_sd([i.get(NAMES[c], np.nan) for i in ious]) for c in eval_ids},
                 confusion_row_pct={NAMES[r]: dict(zip(col_names, map(float, row_pct[r]))) for r in eval_ids},
                 confusion_col_pct={NAMES[c]: dict(zip([NAMES[i] for i in range(N_CAT)], map(float, col_pct[:N_CAT, c])))
                                    for c in eval_ids},
                 confusion_counts_per_seed={str(s): c.tolist() for s, c in zip(seeds, confs)},
                 size_sensitivity={})
        for n in a.sizes:
            sums = [summarize(results[(m, s)][1][n], CATS, proto) for s in seeds]
            e["size_sensitivity"][str(n)] = {g: mean_sd([r[g]["PQ"] for r in sums]) for g in ("All", "Things", "Stuff")}
        report["models"][m] = e
    a.out.mkdir(parents=True, exist_ok=True)
    out = a.out / f"extra_{a.split}_{a.protocol}.json"
    out.write_text(json.dumps(report, indent=1))
    print(f"{a.split} / {a.protocol}")
    for m in models:
        e = report["models"][m]
        ss = "  ".join(f"N{n}:{e['size_sensitivity'][str(n)]['All']['mean']:.2f}" for n in a.sizes)
        w = e["confusion_row_pct"].get("water")
        wtxt = f"  water->water {w['water']:.1f}%" if w else ""
        print(f"  {m:24s} mIoU {e['mIoU']['mean']:6.2f} ± {e['mIoU']['sd']:.2f}  PQ {ss}{wtxt}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
