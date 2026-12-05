"""Statistics for paired model comparisons on the same molecules."""
from __future__ import annotations

import numpy as np
from scipy import stats


def bootstrap_ci(x: np.ndarray, n_boot: int = 2000, ci: float = 0.95, seed: int = 0, fn=np.mean):
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    b = np.array([fn(x[rng.integers(0, len(x), len(x))]) for _ in range(n_boot)])
    lo, hi = np.quantile(b, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return float(fn(x)), float(lo), float(hi)


def paired_difference(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 0) -> dict:
    """a, b: per-molecule scores of two models on identical molecules (seed-averaged).
    Returns mean difference a-b with bootstrap CI, Wilcoxon signed-rank p and a rank-biserial
    effect size."""
    d = np.asarray(a) - np.asarray(b)
    m, lo, hi = bootstrap_ci(d, n_boot=n_boot, seed=seed)
    nz = d[d != 0]
    if len(nz) > 0:
        w = stats.wilcoxon(nz)
        p = float(w.pvalue)
        r_pos = stats.rankdata(np.abs(nz))
        rbc = float((r_pos[nz > 0].sum() - r_pos[nz < 0].sum()) / r_pos.sum())
    else:
        p, rbc = 1.0, 0.0
    return {"mean_diff": m, "ci_lo": lo, "ci_hi": hi, "wilcoxon_p": p, "rank_biserial": rbc, "n": int(len(d))}


def holm(pvals: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values (family-wise error control)."""
    keys = sorted(pvals, key=pvals.get)
    m, out, running = len(keys), {}, 0.0
    for i, k in enumerate(keys):
        running = max(running, min(1.0, (m - i) * pvals[k]))
        out[k] = running
    return out


def _signed_wilcoxon_z(d: np.ndarray) -> float:
    """Normal-approximation z of the Wilcoxon signed-rank statistic, signed by direction
    (positive when the differences tend to be positive)."""
    nz = np.asarray(d)[np.asarray(d) != 0]
    n = len(nz)
    if n == 0:
        return 0.0
    r = stats.rankdata(np.abs(nz))
    w_plus = r[nz > 0].sum()
    mu = n * (n + 1) / 4
    sd = np.sqrt(n * (n + 1) * (2 * n + 1) / 24)
    return float((w_plus - mu) / sd)


def boot_indices(sizes: list[int], n_boot: int = 2000, seed: int = 0) -> list[np.ndarray]:
    """One (n_boot, n_s) index matrix per stratum; reused across contrasts so that
    ratios of contrasts are resampled jointly."""
    rng = np.random.default_rng(seed)
    return [rng.integers(0, n, (n_boot, n)) for n in sizes]


def stratified_paired(diffs: list[np.ndarray], idx: list[np.ndarray] | None = None, n_boot: int = 2000) -> dict:
    """Paired comparison pooled over strata (one stratum per seed, each with its own scaffold
    split, so molecules cannot be matched across strata). The pooled effect is the
    equal-weight mean of the stratum means; its 95% CI comes from a stratified bootstrap
    (molecules resampled within each stratum); the p value combines the per-stratum Wilcoxon
    signed-rank z scores (Stouffer); the effect size is the mean rank-biserial correlation."""
    diffs = [np.asarray(d, float) for d in diffs]
    if idx is None:
        idx = boot_indices([len(d) for d in diffs], n_boot)
    means = np.array([d.mean() for d in diffs])
    boot = np.mean([d[i].mean(1) for d, i in zip(diffs, idx)], 0)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    zs = [_signed_wilcoxon_z(d) for d in diffs]
    z = float(np.sum(zs) / np.sqrt(len(zs)))
    p = float(2 * stats.norm.sf(abs(z)))
    rbc = []
    for d in diffs:
        nz = d[d != 0]
        r = stats.rankdata(np.abs(nz))
        rbc.append(float((r[nz > 0].sum() - r[nz < 0].sum()) / r.sum()) if len(nz) else 0.0)
    return {"mean_diff": float(means.mean()), "ci_lo": float(lo), "ci_hi": float(hi), "p": p, "z": z,
            "rank_biserial": float(np.mean(rbc)), "per_stratum": [float(m) for m in means],
            "sd_strata": float(np.std(means, ddof=1)) if len(means) > 1 else None,
            "n": [int(len(d)) for d in diffs], "_boot": boot}
