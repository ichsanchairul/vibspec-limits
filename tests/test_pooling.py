"""Seed-stratified pooling (stats.stratified_paired) and command-line overrides."""
import numpy as np

from vibspec import stats
from vibspec.utils import load_config


def test_one_stratum_is_the_plain_paired_mean():
    d = np.random.default_rng(0).normal(0.02, 0.1, 400)
    r = stats.stratified_paired([d])
    assert np.isclose(r["mean_diff"], d.mean())
    assert r["ci_lo"] < d.mean() < r["ci_hi"]


def test_strata_are_weighted_equally_and_covered():
    rng = np.random.default_rng(1)
    d = [rng.normal(m, 0.05, n) for m, n in ((0.0, 300), (0.03, 900), (0.06, 300))]
    r = stats.stratified_paired(d)
    assert np.isclose(r["mean_diff"], np.mean([x.mean() for x in d]))
    assert r["sd_strata"] > 0.02 and r["p"] < 1e-6


def test_calibrated_under_the_null():
    """Over 200 null replicates, about 5% of p values fall below 0.05 and about 95% of the
    stratified bootstrap intervals contain 0."""
    rng = np.random.default_rng(2)
    ps, cover = [], []
    for _ in range(200):
        r = stats.stratified_paired([rng.normal(0, 0.1, 300) for _ in range(3)], n_boot=500)
        ps.append(r["p"])
        cover.append(r["ci_lo"] < 0 < r["ci_hi"])
    assert 0.01 <= np.mean(np.array(ps) < 0.05) <= 0.10
    assert 0.90 <= np.mean(cover) <= 0.99


def test_overrides_parse_exponents_and_lists():
    c = load_config(None, ["train.lr=1e-3", "train.mask_span=[1,2]", "name=main", "model.pe=index"])
    assert c["train"]["lr"] == 0.001 and c["train"]["mask_span"] == [1, 2]
    assert c["name"] == "main" and c["model"]["pe"] == "index"
