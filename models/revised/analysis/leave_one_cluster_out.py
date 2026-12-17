#!/usr/bin/env python3
"""Leave-one-cluster-out sensitivity of the real-photo PQ (added 2026-12-16).

No training, no inference: re-scores the saved final predictions with the project's evaluator
(protocol real_tree_region, 98 images, 13 clusters from dataset_preparation/frozen/clusters_real.csv,
column block8). For each cluster k, PQ is recomputed on the other 12 clusters, per seed, then averaged
over the 3 seeds (same aggregation as the paper). Check: with no cluster dropped, PQ equals
results/final_v2/real_image_test_real_tree_region.json.

Usage (from models/revised):
    ./run.sh tools analysis/leave_one_cluster_out.py . out/loco_real.json
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

REV = Path(sys.argv[1]).resolve(); OUT = Path(sys.argv[2])
sys.path.insert(0, str(REV))
from aquatic_panoptic import paths, uncertainty  # noqa: E402
from aquatic_panoptic.panoptic_eval import Protocol, evaluate_split, pq_from_summed  # noqa: E402
import evaluate as ev  # noqa: E402


def relocate(p):
    """provenance.json stores absolute paths from the machine that ran predict.py;
    if they do not exist here, re-root them at paths.PROJECT (from the image_dataset* folder on)."""
    p = Path(p)
    if p.exists():
        return str(p)
    for i, part in enumerate(p.parts):
        if part.startswith("image_dataset"):
            return str(paths.PROJECT.joinpath(*p.parts[i:]))
    return str(p)


SPLIT, PROTO = "real_image_test", "real_tree_region"
protos = yaml.safe_load((paths.CONFIGS / "protocols.yaml").read_text())["protocols"]
proto = Protocol.from_dict(PROTO, protos[PROTO])
cats = json.loads((paths.DATASET / "classes.json").read_text())["categories"]
models = list(yaml.safe_load((paths.CONFIGS / "models.yaml").read_text())["models"])
seeds = yaml.safe_load((paths.CONFIGS / "study.yaml").read_text())["seeds"]
cl_path, cl_col = ev.DEFAULT_CLUSTERS[SPLIT]
cmap = ev.load_clusters(cl_path, cl_col)
ref_path = REV / "results" / "final_v2" / f"{SPLIT}_{PROTO}.json"   # published results (Zenodo); check skipped if absent
ref = json.loads(ref_path.read_text()) if ref_path.exists() else None
eval_ids = proto.eval_categories

cs, img_names = {}, None
for m in models:
    per_seed = []
    for s in seeds:
        pdir = paths.RUNS / m / f"seed{s}" / "predictions" / SPLIT
        prov = json.loads((pdir / "provenance.json").read_text())
        prov["gt_json"], prov["gt_dir"] = relocate(prov["gt_json"]), relocate(prov["gt_dir"])
        gt = json.loads(Path(prov["gt_json"]).read_text())
        fnames = {im["id"]: im["file_name"] for im in gt["images"]}
        ids, st = evaluate_split(prov["gt_json"], prov["gt_dir"], pdir / "predictions.json", pdir / "pngs", cats, proto)
        fn = [fnames[i] for i in ids]
        assert img_names is None or fn == img_names
        img_names = fn
        per_seed.append(uncertainty.cluster_sums(st, [cmap[n] for n in fn]))
    cs[m] = np.stack(per_seed)                      # [n_seed, n_cl, n_cat, 4]
labels = sorted({cmap[n] for n in img_names})      # same order as np.unique in cluster_sums
sizes = Counter(cmap[n] for n in img_names)


def pq(m, keep):
    tot = cs[m][:, keep].sum(1)                     # [n_seed, n_cat, 4]
    return float(np.mean(pq_from_summed(tot, eval_ids)))


full = {m: pq(m, np.ones(len(labels), bool)) for m in models}
for m in models:
    if ref:
        assert abs(full[m] - ref["models"][m]["All"]["PQ"]["mean"]) < 1e-9, (m, full[m])
rank_full = sorted(models, key=lambda m: -full[m])

runs = []
for k, lab in enumerate(labels):
    keep = np.ones(len(labels), bool); keep[k] = False
    v = {m: pq(m, keep) for m in models}
    order = sorted(models, key=lambda m: -v[m])
    runs.append(dict(dropped_cluster=str(lab), images_dropped=sizes[lab], pq=v, ranking=order,
                     ranking_changed=order != rank_full))

summ = {m: dict(full=full[m], min=min(r["pq"][m] for r in runs), max=max(r["pq"][m] for r in runs),
                min_when_dropped=min(runs, key=lambda r: r["pq"][m])["dropped_cluster"],
                max_when_dropped=max(runs, key=lambda r: r["pq"][m])["dropped_cluster"]) for m in models}
out = dict(split=SPLIT, protocol=PROTO, clusters=len(labels), cluster_sizes={str(k): sizes[k] for k in labels},
           check=("no-drop PQ equals results/final_v2/real_image_test_real_tree_region.json for all 5 models" if ref else "skipped (no reference file)"),
           ranking_full=rank_full, summary=summ, runs=runs,
           any_ranking_change=any(r["ranking_changed"] for r in runs))
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(out, indent=2))
print("full ranking:", rank_full)
for m in models:
    s = summ[m]
    print(f"{m:24s} full {s['full']:6.2f}  min {s['min']:6.2f} (drop {s['min_when_dropped']})  max {s['max']:6.2f} (drop {s['max_when_dropped']})")
for r in runs:
    print(f"drop {r['dropped_cluster']:>3} ({r['images_dropped']} img): " +
          " ".join(f"{r['pq'][m]:6.2f}" for m in models) + ("  RANK CHANGE " + str(r['ranking']) if r['ranking_changed'] else ""))
