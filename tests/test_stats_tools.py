"""Check the hand-written statistics against scipy (run: python -m pytest)."""

import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import stats_tools as st  # noqa: E402


def test_norm_cdf_and_ppf():
    for x in [-2.5, -1, 0, 0.7, 1.96, 3]:
        assert abs(st.norm_cdf(x) - stats.norm.cdf(x)) < 1e-12
    for p in [0.01, 0.2, 0.5, 0.975, 0.999]:
        assert abs(st.norm_ppf(p) - stats.norm.ppf(p)) < 1e-8


def test_srm_matches_scipy_chisquare():
    res = st.srm_check(20188, 19812)
    ref = stats.chisquare([20188, 19812])
    assert abs(res["chi2"] - ref.statistic) < 1e-9
    assert abs(res["p_value"] - ref.pvalue) < 1e-9


def test_two_proportion_ztest_matches_manual_scipy():
    xa, na, xb, nb = 3724, 20188, 3860, 19812
    res = st.two_proportion_ztest(xa, na, xb, nb)
    p = (xa + xb) / (na + nb)
    z = (xb / nb - xa / na) / np.sqrt(p * (1 - p) * (1 / na + 1 / nb))
    assert abs(res["z"] - z) < 1e-12
    assert abs(res["p_value"] - 2 * stats.norm.sf(abs(z))) < 1e-12


def test_wilson_interval_matches_scipy():
    lo, hi = st.proportion_ci(37, 200)
    ref = stats.binomtest(37, 200).proportion_ci(method="wilson")
    assert abs(lo - ref.low) < 1e-9 and abs(hi - ref.high) < 1e-9


def test_kaplan_meier_matches_scipy_ecdf():
    rng = np.random.default_rng(1)
    t = np.round(rng.exponential(30, 500), 1)
    e = (rng.random(500) < 0.7).astype(int)
    km = st.kaplan_meier(t, e)
    ref = stats.ecdf(stats.CensoredData(uncensored=t[e == 1], right=t[e == 0])).sf
    for q in [5, 20, 45, 80]:
        assert abs(st.survival_at(km, q) - ref.evaluate(q)) < 1e-12


def test_logrank_detects_difference_and_not_noise():
    rng = np.random.default_rng(3)
    a = rng.exponential(30, 2000)
    b = rng.exponential(45, 2000)
    same = rng.exponential(30, 2000)
    ones = np.ones(2000)
    assert st.logrank_test(a, ones, b, ones)["p_value"] < 1e-6
    assert st.logrank_test(a, ones, same, ones)["p_value"] > 0.01


def test_sample_size_and_mde_are_consistent():
    n = st.sample_size_two_proportions(0.18, 0.01)
    mde = st.mde_two_proportions(0.18, n)
    assert 0.009 < mde < 0.011


def test_kmeans_recovers_obvious_clusters():
    rng = np.random.default_rng(5)
    x = np.vstack([rng.normal(c, 0.3, (200, 2)) for c in [(0, 0), (5, 5), (0, 5)]])
    res = st.kmeans(x, 3, n_init=3)
    sizes = sorted(np.bincount(res["labels"]))
    assert sizes == [200, 200, 200]
    assert st.silhouette_score(x, res["labels"]) > 0.8
