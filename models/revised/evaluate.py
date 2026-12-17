#!/usr/bin/env python3
"""Compute final metrics from saved predictions (predict.py).

  ./run.sh mask2former_r50 evaluate.py --split test --protocol synthetic_all
  ./run.sh mask2former_r50 evaluate.py --split test --protocol synthetic_all \
        --image-list ../../dataset_preparation/frozen/test_buffered.txt --tag buffered
  ./run.sh mask2former_r50 evaluate.py --split real_image_test --protocol real_tree_region
  ./run.sh mask2former_r50 evaluate.py --compare results/test_X.npz results/real_image_test_Y.npz

Outputs results/<split>_<protocol>[_<tag>].json (+ .npz rank samples):
  per model: per-seed PQ/SQ/RQ (All/Things/Stuff), mean ± SD over seeds,
  per-class mean ± SD, size-stratified PQ (small/medium/large), cluster-bootstrap
  95% CI of the seed-averaged PQ; paired differences between models; rank
  probabilities. Real-image evaluation requires a protocol with status: final.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from aquatic_panoptic import paths, uncertainty  # noqa: E402
from aquatic_panoptic.panoptic_eval import SIZE_BINS, Protocol, evaluate_split, summarize  # noqa: E402

DEFAULT_CLUSTERS = {
    "test": (paths.FROZEN / "clusters_synthetic_test.csv", "cluster"),
    "real_image_test": (paths.FROZEN / "clusters_real.csv", "block8"),
}


def load_clusters(path, column):
    with open(path) as f:
        return {r["filename"]: r[column] for r in csv.DictReader(f)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("val", "test", "real_image_test"))
    ap.add_argument("--protocol")
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--seeds", nargs="*", type=int)
    ap.add_argument("--runs-root", type=Path, default=paths.RUNS)
    ap.add_argument("--pred-subdir", help="predictions/<name> (default: split)")
    ap.add_argument("--image-list", type=Path, help="restrict to these image file names")
    ap.add_argument("--clusters", type=Path)
    ap.add_argument("--cluster-column")
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", type=Path, default=HERE / "results")
    ap.add_argument("--compare", nargs=2, type=Path, help="rank agreement between two result .npz files")
    a = ap.parse_args()

    if a.compare:
        za, zb = (np.load(p, allow_pickle=True) for p in a.compare)
        names = list(za["names"])
        assert names == list(zb["names"]), "model lists differ"
        ra = {"models": {m: {"mean": float(v)} for m, v in zip(names, za["means"])}, "_rank_samples": za["ranks"]}
        rb = {"models": {m: {"mean": float(v)} for m, v in zip(names, zb["means"])}, "_rank_samples": zb["ranks"]}
        print(json.dumps(uncertainty.rank_agreement(ra, rb, names), indent=2))
        return

    protos = yaml.safe_load((paths.CONFIGS / "protocols.yaml").read_text())["protocols"]
    if a.protocol not in protos:
        raise SystemExit(f"Unknown protocol {a.protocol}; options: {', '.join(protos)}")
    if a.split == "real_image_test" and protos[a.protocol].get("status") != "final":
        raise SystemExit(f"Protocol {a.protocol} is not final; real-image evaluation refused.")
    proto = Protocol.from_dict(a.protocol, protos[a.protocol])
    study = yaml.safe_load((paths.CONFIGS / "study.yaml").read_text())
    models = a.models or list(yaml.safe_load((paths.CONFIGS / "models.yaml").read_text())["models"])
    seeds = a.seeds or study["seeds"]
    cats = json.loads((paths.DATASET / "classes.json").read_text())["categories"]
    eval_ids = proto.eval_categories or [c["id"] for c in cats]

    keep_names = set(a.image_list.read_text().split()) if a.image_list else None
    cl_path, cl_col = DEFAULT_CLUSTERS.get(a.split, (None, None))
    cl_path, cl_col = a.clusters or cl_path, a.cluster_column or cl_col
    sub = a.pred_subdir or a.split

    per_model_stats, image_names = {}, None
    report = {"split": a.split, "protocol": proto.__dict__, "tag": a.tag, "seeds": seeds, "models": {}}
    for m in models:
        seed_stats = []
        for s in seeds:
            pdir = a.runs_root / m / f"seed{s}" / "predictions" / sub
            prov = json.loads((pdir / "provenance.json").read_text())
            gt = json.loads(Path(prov["gt_json"]).read_text())
            names = {im["id"]: im["file_name"] for im in gt["images"]}
            ids, st = evaluate_split(prov["gt_json"], prov["gt_dir"], pdir / "predictions.json",
                                     pdir / "pngs", cats, proto)
            fn = [names[i] for i in ids]
            if keep_names is not None:
                mask = np.array([n in keep_names for n in fn])
                st, fn = st[mask], [n for n, k in zip(fn, mask) if k]
            if image_names is None:
                image_names = fn
            elif fn != image_names:
                raise SystemExit("Image sets differ between runs; refusing paired analysis.")
            seed_stats.append(st)
        per_model_stats[m] = np.stack(seed_stats)              # [n_seed, n_img, n_cat, 3, 4]
        sums = [summarize(st, cats, proto) for st in seed_stats]
        entry = {"per_seed": {str(s): {g: r[g] for g in ("All", "Things", "Stuff")} for s, r in zip(seeds, sums)}}
        for g in ("All", "Things", "Stuff"):
            vals = np.array([[r[g][k] for k in ("PQ", "SQ", "RQ")] for r in sums])
            entry[g] = {k: {"mean": float(np.nanmean(vals[:, j])),
                            "sd": float(np.nanstd(vals[:, j], ddof=1)) if len(seeds) > 1 else 0.0}
                        for j, k in enumerate(("PQ", "SQ", "RQ"))}
        classes = sorted({c for r in sums for c in r["per_class"]})
        entry["per_class"] = {c: {k: {"mean": float(np.mean([r["per_class"][c][k] for r in sums if c in r["per_class"]])),
                                      "sd": float(np.std([r["per_class"][c][k] for r in sums if c in r["per_class"]], ddof=1))
                                      if len(seeds) > 1 else 0.0} for k in ("PQ", "SQ", "RQ")} for c in classes}
        entry["size_stratified_PQ"] = {
            b: {"mean": float(np.nanmean([summarize(st, cats, proto, size=b)["All"]["PQ"] for st in seed_stats]))}
            for b in SIZE_BINS}
        report["models"][m] = entry

    report["images"] = len(image_names)
    if cl_path and a.bootstrap:
        cmap = load_clusters(cl_path, cl_col)
        missing = [n for n in image_names if n not in cmap]
        if missing:
            raise SystemExit(f"{len(missing)} images have no cluster id (e.g. {missing[:3]})")
        clusters = [cmap[n] for n in image_names]
        cs = {m: np.stack([uncertainty.cluster_sums(st, clusters) for st in per_model_stats[m]])
              for m in models}
        boot = uncertainty.analyse(cs, eval_ids, B=a.bootstrap)
        ranks = boot.pop("_rank_samples")
        report["bootstrap"] = dict(cluster_file=str(cl_path), cluster_column=cl_col, **boot)
    a.out.mkdir(parents=True, exist_ok=True)
    stem = f"{a.split}_{a.protocol}" + (f"_{a.tag}" if a.tag else "")
    (a.out / f"{stem}.json").write_text(json.dumps(report, indent=2))
    if cl_path and a.bootstrap:
        np.savez(a.out / f"{stem}.npz", names=np.array(models), ranks=ranks,
                 means=np.array([report["bootstrap"]["models"][m]["mean"] for m in models]))
    print(f"{stem}: {report['images']} images")
    for m in models:
        e = report["models"][m]["All"]["PQ"]
        ci = report.get("bootstrap", {}).get("models", {}).get(m, {}).get("ci95")
        print(f"  {m:24s} PQ {e['mean']:6.2f} ± {e['sd']:.2f}" + (f"  95% CI [{ci[0]:.2f}, {ci[1]:.2f}]" if ci else ""))
    print(f"wrote {a.out / (stem + '.json')}")


if __name__ == "__main__":
    main()
