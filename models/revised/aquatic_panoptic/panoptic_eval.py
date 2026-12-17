"""Standard COCO panoptic quality with per-image statistics.

The matching rules replicate panopticapi.evaluation.pq_compute_single_core
exactly:
  - a predicted and a ground-truth segment of the same category match when
    IoU > 0.5, with IoU = |P∩G| / (|P| + |G| - |P∩G| - |P∩void|);
  - unmatched ground truth (non-crowd) -> FN;
  - unmatched prediction -> FP unless > 50% of it lies on void (or a crowd
    region of its category);
  - PQ_c = sum IoU / (TP + FP/2 + FN/2); averages are over the evaluated
    categories that have TP+FP+FN > 0.
No minimum-size filtering. Statistics are kept per image, per category and
per COCO size bin (small < 32², medium < 96², large), so results can be
re-aggregated for bootstrap resampling and size stratification without
re-running the matching.

Protocol options (applied identically to every model; see protocols.yaml):
  eval_categories        -> categories averaged (others still matched, so a
                            wrong-class prediction still costs IoU)
  gt_void_categories     -> GT segments of these categories become void
  merge_categories       -> all segments of a category in an image are merged
                            into one region (GT and prediction)
  pred_category_map      -> relabel predicted categories (sensitivity only)
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

VOID = 0
OFFSET = 256 * 256 * 256
SIZE_BINS = ("small", "medium", "large")
TP, FP, FN, IOU = range(4)


def rgb2id(a):
    a = np.asarray(a, dtype=np.uint32)
    return a[..., 0] + 256 * a[..., 1] + 65536 * a[..., 2]


def size_bin(area):
    return 0 if area < 32 ** 2 else 1 if area < 96 ** 2 else 2


@dataclass
class Protocol:
    name: str = "standard"
    eval_categories: list = None            # None -> all categories
    gt_void_categories: list = field(default_factory=list)
    merge_categories: list = field(default_factory=list)
    pred_category_map: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, name, d):
        d = dict(d or {})
        d.pop("description", None)
        d.pop("status", None)
        if "pred_category_map" in d:
            d["pred_category_map"] = {int(k): int(v) for k, v in d["pred_category_map"].items()}
        return cls(name=name, **d)


def _apply(ids, segs, void_cats=(), merge_cats=(), cat_map=None):
    """Return (ids, segs) after protocol transforms. segs: {id: category_id}."""
    ids = ids.copy()
    segs = dict(segs)
    if cat_map:
        segs = {k: cat_map.get(c, c) for k, c in segs.items()}
    for k, c in list(segs.items()):
        if c in void_cats:
            ids[ids == k] = VOID
            del segs[k]
    for c in merge_cats:
        ks = sorted(k for k, cc in segs.items() if cc == c)
        for k in ks[1:]:
            ids[ids == k] = ks[0]
            del segs[k]
    return ids, segs


def image_stats(gt_ids, gt_segs, gt_crowd, pred_ids, pred_segs, n_cat, protocol=Protocol()):
    """Per-image statistics array [n_cat, 3 size bins, 4 (tp, fp, fn, iou_sum)].

    gt_segs / pred_segs: {segment_id: category_id}; gt_crowd: set of crowd ids.
    TP and FN are binned by GT area, FP by predicted area."""
    gt_ids, gt_segs = _apply(gt_ids, gt_segs, protocol.gt_void_categories, protocol.merge_categories)
    gt_crowd = {k for k in gt_crowd if k in gt_segs}
    pred_ids, pred_segs = _apply(pred_ids, pred_segs, (), protocol.merge_categories,
                                 protocol.pred_category_map)
    st = np.zeros((n_cat, 3, 4), dtype=np.float64)

    u, c = np.unique(pred_ids, return_counts=True)
    pred_area = dict(zip(u.tolist(), c.tolist()))
    for k in pred_area:
        if k != VOID and k not in pred_segs:
            raise KeyError(f"predicted segment id {k} present in PNG but not in segments_info")
    u, c = np.unique(gt_ids, return_counts=True)
    gt_area = dict(zip(u.tolist(), c.tolist()))
    for k in gt_segs:
        gt_area.setdefault(k, 0)
    pred_area = {k: pred_area.get(k, 0) for k in pred_segs}

    comb = gt_ids.astype(np.uint64) * OFFSET + pred_ids.astype(np.uint64)
    u, c = np.unique(comb, return_counts=True)
    inter = {(int(l // OFFSET), int(l % OFFSET)): int(n) for l, n in zip(u, c)}

    gt_m, pr_m = set(), set()
    for (g, p), n in inter.items():
        if g not in gt_segs or p not in pred_segs or g in gt_crowd:
            continue
        if gt_segs[g] != pred_segs[p]:
            continue
        union = pred_area[p] + gt_area[g] - n - inter.get((VOID, p), 0)
        iou = n / union
        if iou > 0.5:
            b = size_bin(gt_area[g])
            st[gt_segs[g], b, TP] += 1
            st[gt_segs[g], b, IOU] += iou
            gt_m.add(g)
            pr_m.add(p)
    crowd_by_cat = {}
    for g, cat in gt_segs.items():
        if g in gt_m:
            continue
        if g in gt_crowd:
            crowd_by_cat[cat] = g
            continue
        st[cat, size_bin(gt_area[g]), FN] += 1
    for p, cat in pred_segs.items():
        if p in pr_m or pred_area[p] == 0:
            continue
        n = inter.get((VOID, p), 0)
        if cat in crowd_by_cat:
            n += inter.get((crowd_by_cat[cat], p), 0)
        if n / pred_area[p] > 0.5:
            continue
        st[cat, size_bin(pred_area[p]), FP] += 1
    return st


def load_split(json_path, png_dir):
    """{image_id: (png_path, {seg_id: cat}, crowd_ids)} from a COCO panoptic JSON."""
    d = json.loads(Path(json_path).read_text())
    out = {}
    for a in d["annotations"]:
        segs = {s["id"]: s["category_id"] for s in a["segments_info"]}
        crowd = {s["id"] for s in a["segments_info"] if s.get("iscrowd", 0)}
        out[a["image_id"]] = (Path(png_dir) / a["file_name"], segs, crowd)
    return out, d


def evaluate_split(gt_json, gt_dir, pred_json, pred_dir, categories, protocol=Protocol()):
    """Return (image_ids, stats[n_img, n_cat, 3, 4]) in GT image order."""
    gt, _ = load_split(gt_json, gt_dir)
    pred, _ = load_split(pred_json, pred_dir)
    n_cat = max(c["id"] for c in categories) + 1
    ids = sorted(gt)
    missing = [i for i in ids if i not in pred]
    if missing:
        raise KeyError(f"no prediction for {len(missing)} images, e.g. {missing[:3]}")
    stats = np.zeros((len(ids), n_cat, 3, 4))
    for i, im in enumerate(ids):
        gpath, gsegs, gcrowd = gt[im]
        ppath, psegs, _ = pred[im]
        g = rgb2id(Image.open(gpath).convert("RGB"))
        p = rgb2id(Image.open(ppath).convert("RGB"))
        if g.shape != p.shape:
            raise ValueError(f"image {im}: GT {g.shape} vs prediction {p.shape}")
        stats[i] = image_stats(g, gsegs, gcrowd, p, psegs, n_cat, protocol)
    return ids, stats


def summarize(stats, categories, protocol=Protocol(), size=None):
    """PQ/SQ/RQ (percent) from summed stats. stats: [..., n_cat, 3, 4] summed
    over images already, or [n_img, n_cat, 3, 4] (summed here).
    size: None (all) or one of SIZE_BINS."""
    s = np.asarray(stats)
    if s.ndim == 4:
        s = s.sum(0)
    s = s[:, SIZE_BINS.index(size)] if size else s.sum(1)          # [n_cat, 4]
    cats = {c["id"]: c for c in categories}
    eval_ids = protocol.eval_categories or sorted(cats)
    per = {}
    for cid in eval_ids:
        tp, fp, fn, iou = s[cid]
        den = tp + 0.5 * fp + 0.5 * fn
        if den == 0:
            continue
        per[cats[cid]["name"]] = dict(
            PQ=100 * iou / den, SQ=100 * iou / tp if tp else 0.0, RQ=100 * tp / den,
            TP=int(tp), FP=int(fp), FN=int(fn), isthing=bool(cats[cid]["isthing"]))
    out = {"per_class": per}
    for name, sel in (("All", lambda v: True), ("Things", lambda v: v["isthing"]),
                      ("Stuff", lambda v: not v["isthing"])):
        vs = [v for v in per.values() if sel(v)]
        out[name] = {k: (float(np.mean([v[k] for v in vs])) if vs else float("nan"))
                     for k in ("PQ", "SQ", "RQ")}
        out[name]["n"] = len(vs)
    return out


def pq_from_summed(s, eval_ids):
    """Vectorised mean PQ over eval_ids. s: [..., n_cat, 4] (size bins summed).
    Categories with TP+FP+FN == 0 are excluded per sample (panopticapi rule)."""
    s = s[..., eval_ids, :]
    den = s[..., TP] + 0.5 * s[..., FP] + 0.5 * s[..., FN]
    pq = np.where(den > 0, s[..., IOU] / np.where(den > 0, den, 1), np.nan)
    return 100 * np.nanmean(pq, axis=-1)
