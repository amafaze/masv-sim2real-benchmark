"""Cluster bootstrap for PQ, model differences and rankings (D9).

Design (agreed with the methodology review):
- The resampling unit is a cluster of correlated images, never a single image:
  synthetic test -> contiguous spatial capture blocks; real -> consecutive
  blocks of photos in shooting order (frozen in dataset_preparation/frozen).
- Seeds are NOT treated as extra observations. In each bootstrap sample the
  same clusters are used for every seed; PQ is computed per seed on the
  resampled images and then averaged over seeds. The CI therefore reflects
  test-image sampling for the seed-averaged model. Seed variation is reported
  separately as mean ± SD of the per-seed point estimates.
- Model comparisons are paired: every model uses the same resampled clusters.
- Synthetic and real rankings are resampled independently (different images).
"""
import numpy as np

from .panoptic_eval import pq_from_summed


def cluster_sums(stats, clusters):
    """stats [n_img, n_cat, 3, 4] -> per-cluster sums [n_cl, n_cat, 4] (size bins summed)."""
    s = np.asarray(stats).sum(2)
    uniq, inv = np.unique(np.asarray(clusters), return_inverse=True)
    out = np.zeros((len(uniq),) + s.shape[1:])
    np.add.at(out, inv, s)
    return out


def bootstrap_weights(n_clusters, B, rng):
    """Multinomial cluster counts [B, n_clusters] (resampling with replacement)."""
    return rng.multinomial(n_clusters, np.full(n_clusters, 1.0 / n_clusters), size=B)


def seed_mean_pq(per_seed_cluster_sums, eval_ids, W):
    """per_seed_cluster_sums: [n_seed, n_cl, n_cat, 4]; W: [B, n_cl].
    Returns [B] seed-averaged PQ."""
    tot = np.einsum("bk,skcf->bscf", W, per_seed_cluster_sums)   # [B, n_seed, n_cat, 4]
    return np.nanmean(pq_from_summed(tot, eval_ids), axis=1)


def point_estimates(per_seed_cluster_sums, eval_ids):
    per_seed = pq_from_summed(per_seed_cluster_sums.sum(1), eval_ids)   # [n_seed]
    return dict(mean=float(np.mean(per_seed)), sd=float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else 0.0,
                per_seed=[float(x) for x in per_seed])


def ci(samples, level=0.95):
    a = (1 - level) / 2
    return [float(np.nanpercentile(samples, 100 * a)), float(np.nanpercentile(samples, 100 * (1 - a)))]


def analyse(models, eval_ids, B=10000, seed=0):
    """models: {name: [n_seed, n_cl, n_cat, 4]} on the SAME images/clusters.
    Returns point estimates, bootstrap CIs, paired differences and rank
    probabilities."""
    rng = np.random.default_rng(seed)
    names = list(models)
    n_cl = next(iter(models.values())).shape[1]
    W = bootstrap_weights(n_cl, B, rng)
    boot = {m: seed_mean_pq(models[m], eval_ids, W) for m in names}
    res = {"clusters": int(n_cl), "bootstrap_samples": B, "models": {}, "pairwise": {}, "rank": {}}
    for m in names:
        res["models"][m] = dict(point_estimates(models[m], eval_ids), ci95=ci(boot[m]))
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            d = boot[a] - boot[b]
            res["pairwise"][f"{a} - {b}"] = dict(
                diff=res["models"][a]["mean"] - res["models"][b]["mean"], ci95=ci(d),
                p_a_better=float(np.mean(d > 0)),
                supported=bool(ci(d)[0] > 0 or ci(d)[1] < 0))
    M = np.stack([boot[m] for m in names], 1)                       # [B, n_models]
    ranks = (-M).argsort(1).argsort(1) + 1
    for j, m in enumerate(names):
        res["rank"][m] = {f"P(rank={r})": float(np.mean(ranks[:, j] == r)) for r in range(1, len(names) + 1)}
    res["_rank_samples"] = ranks
    return res


def kendall_tau(r1, r2):
    """Kendall tau-a between two rank vectors (no ties)."""
    n = len(r1)
    s = 0
    for i in range(n):
        for j in range(i + 1, n):
            s += np.sign(r1[i] - r1[j]) * np.sign(r2[i] - r2[j])
    return s / (n * (n - 1) / 2)


def rank_agreement(synthetic_res, real_res, names):
    """Kendall tau between synthetic and real rankings: point value (from
    seed-mean PQ) and bootstrap distribution (independent resamples)."""
    pt = lambda r: np.argsort(np.argsort([-r["models"][m]["mean"] for m in names])) + 1
    t0 = kendall_tau(pt(synthetic_res), pt(real_res))
    a, b = synthetic_res["_rank_samples"], real_res["_rank_samples"]
    n = min(len(a), len(b))
    taus = np.array([kendall_tau(a[i], b[i]) for i in range(n)])
    return dict(tau=float(t0), ci95=ci(taus), p_tau_below_1=float(np.mean(taus < 1)))
