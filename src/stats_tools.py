"""
Statistics written from scratch with numpy, so every step is visible.

tests/test_stats_tools.py checks each function against scipy.
"""

from __future__ import annotations

from math import erf, erfc, sqrt

import numpy as np

# ---------------------------------------------------------------------------
# Normal distribution helpers
# ---------------------------------------------------------------------------

def norm_cdf(x: float) -> float:
    """P(Z <= x) for a standard normal Z."""
    return 0.5 * (1 + erf(x / sqrt(2)))


def norm_ppf(p: float) -> float:
    """Inverse of norm_cdf, by bisection (accurate to about 1e-10)."""
    lo, hi = -10.0, 10.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if norm_cdf(mid) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


# ---------------------------------------------------------------------------
# A/B test checks
# ---------------------------------------------------------------------------

def srm_check(n_a: int, n_b: int, expected_share_a: float = 0.5) -> dict:
    """Sample ratio mismatch: chi-square goodness-of-fit with 1 degree of freedom.

    A tiny p-value (below 0.001 by convention) means the split is broken and
    the test results can't be trusted.
    """
    total = n_a + n_b
    exp_a, exp_b = total * expected_share_a, total * (1 - expected_share_a)
    chi2 = (n_a - exp_a) ** 2 / exp_a + (n_b - exp_b) ** 2 / exp_b
    p_value = erfc(sqrt(chi2 / 2))          # survival function of chi-square(1)
    return {"chi2": chi2, "p_value": p_value}


def two_proportion_ztest(x_a: int, n_a: int, x_b: int, n_b: int, alpha: float = 0.05) -> dict:
    """Two-sided z-test for a difference in conversion rates (B minus A).

    Uses the pooled rate for the test statistic and the unpooled standard
    error for the confidence interval, which is the usual practice.
    """
    p_a, p_b = x_a / n_a, x_b / n_b
    p_pool = (x_a + x_b) / (n_a + n_b)
    se_pool = sqrt(p_pool * (1 - p_pool) * (1 / n_a + 1 / n_b))
    z = (p_b - p_a) / se_pool
    p_value = 2 * (1 - norm_cdf(abs(z)))
    se_diff = sqrt(p_a * (1 - p_a) / n_a + p_b * (1 - p_b) / n_b)
    z_crit = norm_ppf(1 - alpha / 2)
    diff = p_b - p_a
    return {
        "rate_a": p_a, "rate_b": p_b, "diff": diff,
        "relative_lift": diff / p_a,
        "ci_low": diff - z_crit * se_diff, "ci_high": diff + z_crit * se_diff,
        "z": z, "p_value": p_value,
    }


def proportion_ci(x: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson score interval for one proportion (better than p ± z·se near 0 or 1)."""
    z = norm_ppf(1 - alpha / 2)
    p = x / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def bootstrap_diff_in_means(a: np.ndarray, b: np.ndarray, n_boot: int = 10_000,
                            alpha: float = 0.05, seed: int = 7) -> dict:
    """Percentile bootstrap CI for mean(b) - mean(a).

    Revenue per user is very skewed (most trial users pay nothing), so a
    bootstrap is safer than assuming a normal distribution.
    """
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    idx_a = rng.integers(0, len(a), (n_boot, len(a)))
    idx_b = rng.integers(0, len(b), (n_boot, len(b)))
    diffs = b[idx_b].mean(axis=1) - a[idx_a].mean(axis=1)
    return {
        "diff": b.mean() - a.mean(),
        "ci_low": float(np.quantile(diffs, alpha / 2)),
        "ci_high": float(np.quantile(diffs, 1 - alpha / 2)),
        "share_above_zero": float((diffs > 0).mean()),
        "boot_diffs": diffs,
    }


def mde_two_proportions(p_base: float, n_per_group: int, alpha: float = 0.05,
                        power: float = 0.80) -> float:
    """Smallest absolute lift detectable with the given sample size."""
    z_a, z_b = norm_ppf(1 - alpha / 2), norm_ppf(power)
    return (z_a + z_b) * sqrt(2 * p_base * (1 - p_base) / n_per_group)


def sample_size_two_proportions(p_base: float, abs_lift: float, alpha: float = 0.05,
                                power: float = 0.80) -> int:
    """Users needed per group to detect an absolute lift (normal approximation)."""
    p_new = p_base + abs_lift
    z_a, z_b = norm_ppf(1 - alpha / 2), norm_ppf(power)
    p_bar = (p_base + p_new) / 2
    num = (z_a * sqrt(2 * p_bar * (1 - p_bar)) +
           z_b * sqrt(p_base * (1 - p_base) + p_new * (1 - p_new))) ** 2
    return int(np.ceil(num / abs_lift ** 2))


# ---------------------------------------------------------------------------
# Retention (survival) analysis
# ---------------------------------------------------------------------------

def kaplan_meier(durations: np.ndarray, events: np.ndarray) -> dict:
    """Kaplan-Meier survival curve with Greenwood 95% confidence bands.

    durations: days each subscriber was observed paying
    events:    1 if they cancelled, 0 if still subscribed when data ended
    """
    d = np.asarray(durations, float)
    e = np.asarray(events, int)
    times = np.unique(d[e == 1])
    at_risk = np.array([(d >= t).sum() for t in times])
    deaths = np.array([((d == t) & (e == 1)).sum() for t in times])
    surv = np.cumprod(1 - deaths / at_risk)
    with np.errstate(divide="ignore", invalid="ignore"):
        green = np.cumsum(deaths / (at_risk * (at_risk - deaths)))
    se = surv * np.sqrt(green)
    return {
        "time": np.concatenate([[0.0], times]),
        "survival": np.concatenate([[1.0], surv]),
        "ci_low": np.concatenate([[1.0], np.clip(surv - 1.96 * se, 0, 1)]),
        "ci_high": np.concatenate([[1.0], np.clip(surv + 1.96 * se, 0, 1)]),
    }


def survival_at(km: dict, t: float) -> float:
    """Read the survival curve at time t (step function)."""
    i = np.searchsorted(km["time"], t, side="right") - 1
    return float(km["survival"][i])


def logrank_test(d_a, e_a, d_b, e_b) -> dict:
    """Log-rank test: are two survival curves different?"""
    d = np.concatenate([d_a, d_b]).astype(float)
    e = np.concatenate([e_a, e_b]).astype(int)
    g = np.concatenate([np.zeros(len(d_a)), np.ones(len(d_b))])
    times = np.unique(d[e == 1])
    o_minus_e, var = 0.0, 0.0
    for t in times:
        at_risk = d >= t
        n = at_risk.sum()
        n_b = (at_risk & (g == 1)).sum()
        died = (d == t) & (e == 1)
        k = died.sum()
        k_b = (died & (g == 1)).sum()
        o_minus_e += k_b - k * n_b / n
        if n > 1:
            var += k * (n_b / n) * (1 - n_b / n) * (n - k) / (n - 1)
    chi2 = o_minus_e ** 2 / var
    return {"chi2": chi2, "p_value": erfc(sqrt(chi2 / 2))}


# ---------------------------------------------------------------------------
# Segmentation
# ---------------------------------------------------------------------------

def standardize(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu, sd = x.mean(axis=0), x.std(axis=0)
    return (x - mu) / sd, mu, sd


def kmeans(x: np.ndarray, k: int, n_init: int = 10, max_iter: int = 300,
           seed: int = 0) -> dict:
    """k-means with k-means++ starting points; keeps the best of n_init runs."""
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_init):
        # k-means++: spread the starting centres out
        centres = [x[rng.integers(len(x))]]
        for _ in range(k - 1):
            d2 = np.min(((x[:, None, :] - np.array(centres)[None]) ** 2).sum(-1), axis=1)
            centres.append(x[rng.choice(len(x), p=d2 / d2.sum())])
        c = np.array(centres)
        for _ in range(max_iter):
            dist = ((x[:, None, :] - c[None]) ** 2).sum(-1)
            labels = dist.argmin(axis=1)
            new_c = np.array([x[labels == j].mean(axis=0) for j in range(k)])
            if np.allclose(new_c, c):
                break
            c = new_c
        inertia = ((x - c[labels]) ** 2).sum()
        if best is None or inertia < best["inertia"]:
            best = {"labels": labels, "centres": c, "inertia": inertia}
    return best


def silhouette_score(x: np.ndarray, labels: np.ndarray) -> float:
    """Mean silhouette: +1 = tight, well separated clusters; 0 = overlapping."""
    sq = (x ** 2).sum(axis=1)
    d = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * x @ x.T, 0))
    ks = np.unique(labels)
    s = np.zeros(len(x))
    for i in range(len(x)):
        same = labels == labels[i]
        a = d[i, same].sum() / max(same.sum() - 1, 1)
        b = min(d[i, labels == k].mean() for k in ks if k != labels[i])
        s[i] = (b - a) / max(a, b)
    return float(s.mean())


def pca_2d(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project standardized data onto its first two principal components (via SVD)."""
    xc = x - x.mean(axis=0)
    _, sv, vt = np.linalg.svd(xc, full_matrices=False)
    explained = sv ** 2 / (sv ** 2).sum()
    return xc @ vt[:2].T, explained[:2]
