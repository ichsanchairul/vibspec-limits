"""Unit tests for the parts whose correctness the paper's claims rest on."""
import numpy as np
import pytest

from vibspec import chem, conformal, metrics, stats
from vibspec.spectra import (REGIONS, bin_average, lorentzian_broaden, make_grid, normalize_area,
                             tokenize_spectrum)


def test_grid_and_regions():
    g = make_grid()
    assert len(g) == 875 and g[0] == 502.0 and g[-1] == 3998.0
    covered = sum(((g >= lo) & (g < hi)).sum() for lo, hi in REGIONS.values())
    assert covered == len(g)


def test_bin_average_preserves_mean_level():
    src = np.arange(500.0, 4000.0, 1.0)
    y = np.sin(src / 50.0) + 2
    out = bin_average(y[None], src, make_grid())
    assert out.shape == (1, 875)
    assert abs(out.mean() - y.mean()) < 1e-2


def test_lorentzian_peak_position():
    g = make_grid()
    s = lorentzian_broaden(np.array([1700.0]), np.array([1.0]), g, fwhm=10.0)
    assert abs(g[np.argmax(s)] - 1700.0) <= 2.0
    s2 = lorentzian_broaden(np.array([1700.0]), np.array([1.0]), g, fwhm=10.0, scale=0.96)
    assert abs(g[np.argmax(s2)] - 1632.0) <= 2.0


def test_sis_identity_and_range():
    g = make_grid()
    a = normalize_area(lorentzian_broaden(np.array([1000.0, 3000.0]), np.array([1.0, 0.5]), g))
    b = normalize_area(lorentzian_broaden(np.array([1100.0]), np.array([1.0]), g))
    assert metrics.sis(a[None], a[None])[0] == pytest.approx(1.0, abs=1e-6)
    assert 0 < metrics.sis(a[None], b[None])[0] < 0.5


def test_peak_f1():
    g = make_grid()
    t = lorentzian_broaden(np.array([1000.0, 1700.0, 2900.0]), np.ones(3), g)
    p = lorentzian_broaden(np.array([1008.0, 1700.0]), np.ones(2), g)
    prec, rec, f1 = metrics.peak_f1(p, t, g, tol=15)
    assert prec == 1.0 and rec == pytest.approx(2 / 3) and f1 == pytest.approx(0.8)
    assert metrics.peak_f1(p, t, g, tol=5)[2] < f1


def test_retrieval_ranks_and_formula_mask():
    sim = np.array([[0.9, 0.8, 0.1], [0.2, 0.3, 0.95], [0.5, 0.6, 0.4]])
    r = metrics.retrieval_ranks(sim, np.array([0, 2, 0]))
    assert r.tolist() == [1, 1, 2]
    allowed = metrics.formula_mask(["A", "B", "A"], ["A", "B", "B"])
    r2 = metrics.retrieval_ranks(sim, np.array([0, 2, 0]), allowed)
    assert r2.tolist() == [1, 1, 1]


def test_conformal_marginal_coverage_exchangeable():
    """Split-CP guarantee: coverage >= 1-alpha on exchangeable data (averaged over trials)."""
    rng = np.random.default_rng(0)
    covs = []
    for t in range(200):
        n_lib = 100
        true = rng.integers(0, n_lib, 400)
        sim = rng.normal(0, 1, (400, n_lib))
        sim[np.arange(400), true] += 2.0
        sim = np.tanh(sim / 3)
        cal, ev = np.arange(200), np.arange(200, 400)
        q = conformal.conformal_quantile(conformal.retrieval_scores(sim[cal], true[cal]), 0.1)
        sets = conformal.threshold_sets(sim[ev], q)
        covs.append(conformal.set_report(sets, true[ev])["coverage"])
    assert np.mean(covs) >= 0.9 - 0.005


def test_aps_coverage():
    rng = np.random.default_rng(1)
    true = rng.integers(0, 50, 2000)
    logits = rng.normal(0, 1, (2000, 50))
    logits[np.arange(2000), true] += 1.5
    prob = conformal.softmax(logits, 1.0)
    q = conformal.conformal_quantile(conformal.aps_scores(prob[:1000], true[:1000], rng), 0.1)
    cov = conformal.set_report(conformal.aps_sets(prob[1000:], q, rng), true[1000:])["coverage"]
    assert cov >= 0.87


def test_scaffold_split_disjoint():
    smiles = ["c1ccccc1C", "c1ccccc1O", "C1CC1C", "C1CC1O", "CCO", "CCN", "c1ccncc1", "c1ccncc1C",
              "C1CCOC1", "C1CCOC1C"] * 3
    smiles = [chem.canonical(s) for s in smiles]
    tr, va, te = chem.scaffold_split(smiles, (0.6, 0.2, 0.2), seed=0)
    sc = np.array([chem.murcko(s) for s in smiles])
    assert set(sc[tr]).isdisjoint(sc[te]) and set(sc[va]).isdisjoint(sc[te])
    assert len(tr) + len(va) + len(te) == len(smiles)


def test_randomized_smiles_same_molecule():
    rng = np.random.default_rng(0)
    s = "CC(=O)Oc1ccccc1C(=O)O"
    for _ in range(10):
        r = chem.randomized(s, rng)
        assert chem.canonical(r) == chem.canonical(s)


def test_tokenize_physical_centres_and_truncation():
    g = make_grid()
    y = lorentzian_broaden(np.array([1000.0]), np.array([1.0]), g)
    v, c, _ = tokenize_spectrum(y, g, 20.0, 5)
    assert v.shape == (175, 5) and c[0] == 510.0 and c[-1] == 3990.0
    m = (g >= 500) & (g <= 1800)
    v2, c2, _ = tokenize_spectrum(y[m], g[m], 20.0, 5, drop_unmeasured=True)
    assert c2.max() < 1800 and len(c2) == 65
    v3, c3, meas = tokenize_spectrum(y[m], g[m], 20.0, 5, drop_unmeasured=False)
    assert len(c3) == 175 and meas.sum() == 65 and np.all(v3[~meas] == 0)
    # same physical window -> same token values regardless of truncation
    assert np.allclose(v2[:10], v[:10])


def test_paired_stats_and_holm():
    rng = np.random.default_rng(0)
    a = rng.normal(0.70, 0.05, 500)
    b = a - 0.02 + rng.normal(0, 0.01, 500)
    d = stats.paired_difference(a, b)
    assert d["ci_lo"] > 0 and d["wilcoxon_p"] < 1e-6
    adj = stats.holm({"x": 0.01, "y": 0.04, "z": 0.03})
    assert adj["x"] == pytest.approx(0.03) and adj["y"] == pytest.approx(0.06) and adj["z"] == pytest.approx(0.06)
