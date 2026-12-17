#!/usr/bin/env python3
"""Holm correction for the ten pairwise PQ differences (added 2026-12-16).

No training, no inference: re-scores the saved final predictions with the project's evaluator and
regenerates the SAME 10,000 cluster-bootstrap samples as evaluate.py (uncertainty.analyse: same
clusters, same model order from configs/models.yaml, numpy default_rng(0), seeds averaged per sample).
Check: the regenerated 95% CIs of all ten differences must equal those in results/final_v2/<stem>.json.

Two-sided bootstrap p for H0: difference = 0, from the bootstrap distribution d of (A - B):
    p = min(1, 2 * min((#{d <= 0} + 1) / (B + 1), (#{d >= 0} + 1) / (B + 1)))
(+1 so that p is never exactly 0; the smallest possible p is 2/(B+1) = 0.0002).
Holm step-down at alpha 0.05 over the 10 pairs, separately for each test set.

Usage (from models/revised):
    ./run.sh tools analysis/holm_pairwise.py . test synthetic_matched_tree_region out/holm_test.json
    ./run.sh tools analysis/holm_pairwise.py . real_image_test real_tree_region out/holm_real.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import yaml

REV = Path(sys.argv[1]).resolve()
SPLIT, PROTO, OUT = sys.argv[2], sys.argv[3], Path(sys.argv[4])
sys.path.insert(0, str(REV))
from aquatic_panoptic import paths, uncertainty  # noqa: E402
from aquatic_panoptic.panoptic_eval import Protocol, evaluate_split  # noqa: E402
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


protos = yaml.safe_load((paths.CONFIGS / "protocols.yaml").read_text())["protocols"]
proto = Protocol.from_dict(PROTO, protos[PROTO])
cats = json.loads((paths.DATASET / "classes.json").read_text())["categories"]
models = list(yaml.safe_load((paths.CONFIGS / "models.yaml").read_text())["models"])
seeds = yaml.safe_load((paths.CONFIGS / "study.yaml").read_text())["seeds"]
cl_path, cl_col = ev.DEFAULT_CLUSTERS[SPLIT]
cmap = ev.load_clusters(cl_path, cl_col)
B, ALPHA = 10000, 0.05

stem = f"{SPLIT}_{PROTO}"
ref_path = REV / "results" / "final_v2" / f"{stem}.json"   # published results (Zenodo); check skipped if absent
ref = json.loads(ref_path.read_text()) if ref_path.exists() else None
if ref is None:
    print(f"note: {ref_path} not found; CI check against published results skipped")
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
        assert img_names is None or fn == img_names, "image sets differ between runs"
        img_names = fn
        per_seed.append(uncertainty.cluster_sums(st, [cmap[n] for n in fn]))
    cs[m] = np.stack(per_seed)
    print("loaded", m, flush=True)
if ref:
    assert len(img_names) == ref["images"], (len(img_names), ref["images"])

# identical to uncertainty.analyse
eval_ids = proto.eval_categories or [c["id"] for c in cats]
rng = np.random.default_rng(0)
W = uncertainty.bootstrap_weights(cs[models[0]].shape[1], B, rng)
boot = {m: uncertainty.seed_mean_pq(cs[m], eval_ids, W) for m in models}
point = {m: uncertainty.point_estimates(cs[m], eval_ids)["mean"] for m in models}

rows = []
for i, a in enumerate(models):
    for b in models[i + 1:]:
        d = boot[a] - boot[b]
        ci = uncertainty.ci(d)
        key = f"{a} - {b}"
        r = ref["bootstrap"]["pairwise"][key] if ref else None
        if r:
            assert np.allclose(ci, r["ci95"], atol=1e-9), (key, ci, r["ci95"])
            assert abs(point[a] - point[b] - r["diff"]) < 1e-9
        p = min(1.0, 2 * min((np.sum(d <= 0) + 1) / (B + 1), (np.sum(d >= 0) + 1) / (B + 1)))
        rows.append(dict(pair=key, diff=point[a] - point[b], ci95=ci, p_raw=float(p),
                         supported_unadjusted=(r["supported"] if r else bool(ci[0] > 0 or ci[1] < 0))))

order = np.argsort([r["p_raw"] for r in rows], kind="stable")
k = len(rows)
running = 0.0
for rank, j in enumerate(order):
    running = max(running, min(1.0, (k - rank) * rows[j]["p_raw"]))
    rows[j]["p_holm"] = running
for r in rows:
    r["significant_holm"] = bool(r["p_holm"] < ALPHA)

out = dict(split=SPLIT, protocol=PROTO, images=len(img_names), clusters=int(cs[models[0]].shape[1]),
           bootstrap_samples=B, rng_seed=0, alpha=ALPHA, ci_check=(f"all 10 CIs identical to results/final_v2/{stem}.json" if ref else "skipped (no reference file)"),
           p_value="two-sided, p = min(1, 2*min((#d<=0 + 1)/(B+1), (#d>=0 + 1)/(B+1))); min possible 2/(B+1)",
           correction="Holm step-down over the 10 pairs of this test set", pairs=rows)
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(out, indent=2))
for r in rows:
    print(f"{r['pair']:48s} {r['diff']:7.2f} [{r['ci95'][0]:6.2f}, {r['ci95'][1]:6.2f}]  p {r['p_raw']:.4f}  "
          f"holm {r['p_holm']:.4f}  {'yes' if r['significant_holm'] else 'no'}")
