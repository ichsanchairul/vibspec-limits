"""Evaluation metrics for spectrum prediction and spectrum-to-structure retrieval."""
from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks

from .spectra import REGIONS


def _area(x, eps=1e-12):
    x = np.clip(np.asarray(x, dtype=np.float64), 0, None)
    return x / (x.sum(-1, keepdims=True) + eps)


def sid(pred, true, eps: float = 1e-8):
    p, q = _area(pred) + eps, _area(true) + eps
    p, q = p / p.sum(-1, keepdims=True), q / q.sum(-1, keepdims=True)
    return (p * np.log(p / q) + q * np.log(q / p)).sum(-1)


def sis(pred, true, eps: float = 1e-8):
    """Spectral information similarity, 1/(1+SID) (McGill et al., JCIM 2021). In [0, 1]."""
    return 1.0 / (1.0 + sid(pred, true, eps))


def cosine(pred, true):
    p, q = np.asarray(pred, float), np.asarray(true, float)
    return (p * q).sum(-1) / (np.linalg.norm(p, axis=-1) * np.linalg.norm(q, axis=-1) + 1e-12)


def region_sis(pred, true, grid, region: str):
    lo, hi = REGIONS[region]
    m = (grid >= lo) & (grid < hi)
    return sis(np.asarray(pred)[..., m], np.asarray(true)[..., m])


def _peaks(y, grid, rel_prominence: float):
    y = np.asarray(y, float)
    if y.max() <= 0:
        return np.array([])
    idx, _ = find_peaks(y / y.max(), prominence=rel_prominence)
    return grid[idx]


def peak_f1(pred, true, grid, tol: float = 15.0, rel_prominence: float = 0.05):
    """Greedy one-to-one matching of peak positions within +-tol cm^-1.
    Returns (precision, recall, f1) for one spectrum pair."""
    pp, tp = _peaks(pred, grid, rel_prominence), _peaks(true, grid, rel_prominence)
    if len(pp) == 0 and len(tp) == 0:
        return 1.0, 1.0, 1.0
    if len(pp) == 0 or len(tp) == 0:
        return 0.0, 0.0, 0.0
    d = np.abs(pp[:, None] - tp[None, :])
    matched, used_p, used_t = 0, set(), set()
    for k in np.argsort(d, axis=None):
        i, j = np.unravel_index(k, d.shape)
        if d[i, j] > tol:
            break
        if i in used_p or j in used_t:
            continue
        used_p.add(i)
        used_t.add(j)
        matched += 1
    prec, rec = matched / len(pp), matched / len(tp)
    f1 = 0.0 if matched == 0 else 2 * prec * rec / (prec + rec)
    return prec, rec, f1


def spectrum_metrics(pred, true, grid, tols=(10.0, 15.0, 20.0)) -> dict[str, np.ndarray]:
    """Per-molecule metric arrays (kept per molecule for paired statistics)."""
    out = {"sis": sis(pred, true), "cosine": cosine(pred, true)}
    for r in REGIONS:
        out[f"sis_{r}"] = region_sis(pred, true, grid, r)
    for t in tols:
        out[f"f1_{int(t)}"] = np.array([peak_f1(p, q, grid, t)[2] for p, q in zip(pred, true)])
    return out


# ------------------------------------------------------------------ retrieval
def retrieval_ranks(sim: np.ndarray, true_idx: np.ndarray, allowed: np.ndarray | None = None):
    """sim [n_query, n_cand]; true_idx [n_query]; allowed: optional boolean mask
    [n_query, n_cand] (e.g. same molecular formula). Rank 1 = best. Ties count against."""
    s = sim.astype(np.float64).copy()
    if allowed is not None:
        s[~allowed] = -np.inf
    t = s[np.arange(len(s)), true_idx]
    return 1 + (s > t[:, None]).sum(1) + ((s == t[:, None]).sum(1) - 1)


def retrieval_metrics(ranks: np.ndarray, ks=(1, 5, 10)) -> dict[str, float]:
    out = {f"R@{k}": float((ranks <= k).mean()) for k in ks}
    out["MRR"] = float((1.0 / ranks).mean())
    out["median_rank"] = float(np.median(ranks))
    return out


def formula_mask(query_formulas: list[str], cand_formulas: list[str]) -> np.ndarray:
    cf = np.asarray(cand_formulas)
    return np.stack([cf == f for f in query_formulas])
