"""Split conformal prediction for (i) spectrum-to-structure retrieval sets and
(ii) predicted spectra.

Guarantee (split CP): if calibration and test pairs are exchangeable, the prediction set
contains the truth with probability >= 1 - alpha (marginal, finite-sample). Under covariate
or label shift (new scaffolds, DFT -> experiment) the guarantee is not inherited; we measure
the empirical violation and test two remedies: Mondrian (group-conditional) calibration and
re-calibration on a small target-domain calibration set.
"""
from __future__ import annotations

import numpy as np


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample-corrected (1-alpha) quantile of calibration nonconformity scores."""
    n = len(scores)
    if n == 0:
        return np.inf
    level = np.ceil((n + 1) * (1 - alpha)) / n
    if level > 1:
        return np.inf
    return float(np.quantile(scores, level, method="higher"))


# --------------------------------------------------------------- retrieval: threshold sets
def retrieval_scores(sim: np.ndarray, true_idx: np.ndarray) -> np.ndarray:
    """Nonconformity of the true candidate: 1 - cosine similarity."""
    return 1.0 - sim[np.arange(len(sim)), true_idx]


def threshold_sets(sim: np.ndarray, qhat: float, allowed: np.ndarray | None = None) -> np.ndarray:
    m = (1.0 - sim) <= qhat
    if allowed is not None:
        m &= allowed
    return m


# --------------------------------------------------------------- retrieval: APS (adaptive)
def softmax(x, T: float):
    z = x / T
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def aps_scores(prob: np.ndarray, true_idx: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Adaptive prediction sets (Romano et al. 2020), randomised version."""
    order = np.argsort(-prob, 1)
    sp = np.take_along_axis(prob, order, 1)
    cum = np.cumsum(sp, 1)
    pos = np.argmax(order == true_idx[:, None], 1)
    u = rng.random(len(prob))
    return cum[np.arange(len(prob)), pos] - u * sp[np.arange(len(prob)), pos]


def aps_sets(prob: np.ndarray, qhat: float, rng: np.random.Generator) -> np.ndarray:
    order = np.argsort(-prob, 1)
    sp = np.take_along_axis(prob, order, 1)
    cum = np.cumsum(sp, 1)
    u = rng.random((len(prob), 1))
    keep_sorted = (cum - u * sp) <= qhat
    keep_sorted[:, 0] = True
    out = np.zeros_like(prob, dtype=bool)
    np.put_along_axis(out, order, keep_sorted, 1)
    return out


def set_report(sets: np.ndarray, true_idx: np.ndarray, groups: np.ndarray | None = None) -> dict:
    cover = sets[np.arange(len(sets)), true_idx]
    size = sets.sum(1)
    rep = {"coverage": float(cover.mean()), "mean_size": float(size.mean()),
           "median_size": float(np.median(size)), "n": int(len(sets))}
    if groups is not None:
        rep["by_group"] = {str(g): {"coverage": float(cover[groups == g].mean()),
                                    "mean_size": float(size[groups == g].mean()),
                                    "n": int((groups == g).sum())} for g in np.unique(groups)}
    return rep


def mondrian_qhat(scores: np.ndarray, groups: np.ndarray, alpha: float) -> dict:
    return {g: conformal_quantile(scores[groups == g], alpha) for g in np.unique(groups)}


# --------------------------------------------------------------- spectrum prediction
def sis_band(pred_cal, true_cal, alpha: float):
    """Score = 1 - SIS(pred, true); returns a guaranteed lower bound on test SIS."""
    from .metrics import sis
    q = conformal_quantile(1.0 - sis(pred_cal, true_cal), alpha)
    return 1.0 - q


def simultaneous_band(pred_cal, true_cal, alpha: float, eps: float = 1e-6):
    """Functional CP band: score = max_b |y_b - yhat_b| / sigma_b, sigma_b = per-bin MAD of
    calibration residuals. Band: yhat_b +- qhat * sigma_b, valid for all bins jointly."""
    res = np.abs(np.asarray(true_cal) - np.asarray(pred_cal))
    sigma = np.median(res, 0) + eps
    q = conformal_quantile((res / sigma).max(1), alpha)
    return q, sigma


def band_coverage(pred, true, qhat, sigma):
    inside = np.abs(np.asarray(true) - np.asarray(pred)) <= qhat * sigma
    return float(inside.all(1).mean()), float((2 * qhat * sigma).mean())
