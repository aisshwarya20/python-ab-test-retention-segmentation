"""
Run the full analysis: A/B test, retention curves and customer segmentation.

Writes:
  figures/*.png          every chart used in the README and notebook
  results/summary.json   every headline number, so the README can be checked
  results/*.md           result tables

Usage:  python src/analysis.py      (after python src/generate_data.py)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import stats_tools as st

ROOT = Path(__file__).resolve().parents[1]
DATA, FIG, RES = ROOT / "data", ROOT / "figures", ROOT / "results"

# ---- chart style (one palette, used everywhere) ------------------------------
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
GROUP_COLORS = {"control": BLUE, "treatment": ORANGE}
plt.rcParams.update({
    "font.size": 10, "text.color": TEXT, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID,
    "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150,
    "axes.titlesize": 11, "axes.titlelocation": "left",
})


def finish(fig, name):
    fig.text(0.01, 0.01, "Synthetic data", color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(FIG / name)
    plt.close(fig)


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(str(v) for v in r.values) + " |")
    return "\n".join(out) + "\n"


def pct(x, d=1):
    return f"{100 * x:.{d}f}%"


# =============================================================================
# Part A · A/B test
# =============================================================================

def load_experiment() -> pd.DataFrame:
    return pd.read_csv(DATA / "experiment_users.csv")


def ab_test(df: pd.DataFrame, summary: dict) -> None:
    g = df.groupby("group")
    n = g.size()
    x = g.converted.sum()

    # 1. Sample ratio mismatch ------------------------------------------------
    srm = st.srm_check(int(n["control"]), int(n["treatment"]))
    summary["srm"] = {"n_control": int(n["control"]), "n_treatment": int(n["treatment"]),
                      "chi2": round(srm["chi2"], 3), "p_value": round(srm["p_value"], 4)}

    # 2. Primary metric: trial-to-paid conversion ----------------------------
    zt = st.two_proportion_ztest(int(x["control"]), int(n["control"]),
                                 int(x["treatment"]), int(n["treatment"]))
    summary["conversion"] = {k: round(v, 5) for k, v in zt.items()}

    # 3. Power: what could this test detect? ---------------------------------
    n_per = int(n.min())
    mde = st.mde_two_proportions(zt["rate_a"], n_per)
    needed = st.sample_size_two_proportions(zt["rate_a"], zt["diff"])
    summary["power"] = {"n_per_group": n_per, "mde_abs": round(mde, 5),
                        "n_needed_for_observed_lift": needed}

    # 4. Effect by platform (3 comparisons -> Bonferroni alpha 0.05/3) --------
    rows = []
    for plat, d in df.groupby("platform"):
        gg = d.groupby("group")
        r = st.two_proportion_ztest(int(gg.converted.sum()["control"]), int(gg.size()["control"]),
                                    int(gg.converted.sum()["treatment"]), int(gg.size()["treatment"]),
                                    alpha=0.05 / 3)
        rows.append({"platform": plat, "users": len(d),
                     "control": pct(r["rate_a"]), "treatment": pct(r["rate_b"]),
                     "lift_pts": round(100 * r["diff"], 2),
                     "ci_98.3%": f"{100 * r['ci_low']:+.2f} to {100 * r['ci_high']:+.2f}",
                     "p_value": "<0.0001" if r["p_value"] < 1e-4 else round(r["p_value"], 4),
                     "significant": "yes" if r["p_value"] < 0.05 / 3 else "no",
                     "_diff": r["diff"], "_lo": r["ci_low"], "_hi": r["ci_high"]})
    plat = pd.DataFrame(rows)
    summary["by_platform"] = plat.drop(columns=["_diff", "_lo", "_hi"]).to_dict("records")
    (RES / "ab_by_platform.md").write_text(md_table(plat.drop(columns=["_diff", "_lo", "_hi"])))

    # 5. Revenue per trial user in the first 90 days (bootstrap) --------------
    rev_a = df.loc[df.group == "control", "revenue_90d_cad"].to_numpy()
    rev_b = df.loc[df.group == "treatment", "revenue_90d_cad"].to_numpy()
    boot = st.bootstrap_diff_in_means(rev_a, rev_b)
    summary["revenue_90d"] = {"mean_control": round(rev_a.mean(), 3), "mean_treatment": round(rev_b.mean(), 3),
                              "diff": round(boot["diff"], 3), "ci_low": round(boot["ci_low"], 3),
                              "ci_high": round(boot["ci_high"], 3),
                              "share_boot_above_zero": round(boot["share_above_zero"], 4)}

    # 6. Paid retention of converted users ------------------------------------
    paid = df[df.converted == 1]
    km = {}
    for grp in ["control", "treatment"]:
        d = paid[paid.group == grp]
        km[grp] = st.kaplan_meier(d.paid_days_observed.to_numpy(), d.cancelled.to_numpy())
    lr = st.logrank_test(
        paid.loc[paid.group == "control", "paid_days_observed"].to_numpy(),
        paid.loc[paid.group == "control", "cancelled"].to_numpy(),
        paid.loc[paid.group == "treatment", "paid_days_observed"].to_numpy(),
        paid.loc[paid.group == "treatment", "cancelled"].to_numpy())
    ret_rows = []
    for day in [30, 60, 90]:
        ret_rows.append({"day": day,
                         "control": pct(st.survival_at(km["control"], day)),
                         "treatment": pct(st.survival_at(km["treatment"], day)),
                         "gap_pts": round(100 * (st.survival_at(km["treatment"], day)
                                                 - st.survival_at(km["control"], day)), 1)})
    summary["retention"] = {"table": ret_rows, "logrank_chi2": round(lr["chi2"], 2),
                            "logrank_p": float(f"{lr['p_value']:.3g}"),
                            "paid_control": int((paid.group == "control").sum()),
                            "paid_treatment": int((paid.group == "treatment").sum())}
    (RES / "retention_by_group.md").write_text(md_table(pd.DataFrame(ret_rows)))

    # ---- figures --------------------------------------------------------------
    # conversion with 95% CI
    fig, ax = plt.subplots(figsize=(6, 3))
    for i, grp in enumerate(["control", "treatment"]):
        lo, hi = st.proportion_ci(int(x[grp]), int(n[grp]))
        rate = x[grp] / n[grp]
        ax.errorbar(rate * 100, i, xerr=[[100 * (rate - lo)], [100 * (hi - rate)]], fmt="o",
                    color=GROUP_COLORS[grp], ms=8, capsize=4, lw=2)
        ax.text(hi * 100 + 0.08, i, f"{rate * 100:.2f}%", va="center", color=TEXT)
    ax.set_yticks([0, 1], ["Control\n(current onboarding)", "Treatment\n(personalised onboarding)"])
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlabel("Trial-to-paid conversion, % (bars = 95% confidence interval)")
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    ax.set_title(f"Treatment converts {100 * zt['diff']:.2f} pts better (p = {zt['p_value']:.4f})")
    finish(fig, "01_conversion_by_group.png")

    # platform forest plot
    fig, ax = plt.subplots(figsize=(6.5, 3))
    for i, r in plat.iloc[::-1].reset_index(drop=True).iterrows():
        col = ORANGE if r["significant"] == "yes" else MUTED
        ax.errorbar(100 * r["_diff"], i, xerr=[[100 * (r["_diff"] - r["_lo"])], [100 * (r["_hi"] - r["_diff"])]],
                    fmt="o", color=col, ms=8, capsize=4, lw=2)
        ax.text(100 * r["_hi"] + 0.15, i, f"{100 * r['_diff']:+.2f} pts", va="center", color=TEXT, fontsize=9)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_yticks(range(len(plat)), [p.upper() if p == "tv" else p.capitalize() for p in plat.platform[::-1]])
    ax.set_ylim(-0.6, len(plat) - 0.4)
    ax.set_xlabel("Lift in conversion, percentage points (bars = 98.3% CI, Bonferroni for 3 tests)")
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    ax.set_title("The lift comes from mobile")
    finish(fig, "02_lift_by_platform.png")

    # bootstrap revenue
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    ax.hist(boot["boot_diffs"], bins=60, color=BLUE, edgecolor="white", linewidth=0.5)
    for v in [boot["ci_low"], boot["ci_high"]]:
        ax.axvline(v, color=ORANGE, lw=1.5, ls="--")
    ax.axvline(0, color=TEXT, lw=1)
    ax.set_xlabel("Treatment minus control: 90-day revenue per trial user (CAD)")
    ax.set_ylabel("Bootstrap samples")
    ax.set_title(f"Revenue per trial user: +${boot['diff']:.2f}, 95% CI ${boot['ci_low']:.2f} to ${boot['ci_high']:.2f}")
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    finish(fig, "03_revenue_bootstrap.png")

    # Kaplan-Meier
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for grp, label in [("control", "Control"), ("treatment", "Treatment")]:
        k = km[grp]
        m = k["time"] <= 120
        ax.step(k["time"][m], 100 * k["survival"][m], where="post", color=GROUP_COLORS[grp], lw=2, label=label)
        ax.fill_between(k["time"][m], 100 * k["ci_low"][m], 100 * k["ci_high"][m], step="post",
                        color=GROUP_COLORS[grp], alpha=0.15, lw=0)
    for day in [30, 60, 90]:
        ax.axvline(day, color=GRID, lw=1, zorder=0)
    ax.set_xlim(0, 120)
    ax.set_xlabel("Days since first payment")
    ax.set_ylabel("% still subscribed")
    ax.legend(frameon=False, loc="lower left")
    ax.set_title(f"Paid retention is higher with the new onboarding (log-rank p = {lr['p_value']:.2g})")
    finish(fig, "04_retention_curves.png")

    # power curve
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    ns = np.linspace(2_000, 60_000, 200)
    ax.plot(ns / 1000, [100 * st.mde_two_proportions(zt["rate_a"], int(v)) for v in ns], color=BLUE, lw=2)
    ax.scatter([n_per / 1000], [100 * mde], color=ORANGE, zorder=3, s=40)
    ax.annotate(f"This test: {n_per:,} per group\ncan detect {100 * mde:.2f} pts", (n_per / 1000, 100 * mde),
                xytext=(28, 1.6), color=TEXT, fontsize=9, arrowprops=dict(arrowstyle="-", color=MUTED))
    ax.set_xlabel("Users per group (thousands)")
    ax.set_ylabel("Minimum detectable lift (pts)")
    ax.set_title("Planning: smallest lift detectable at 80% power, 5% significance")
    ax.grid(color=GRID)
    ax.set_axisbelow(True)
    finish(fig, "05_power_curve.png")


# =============================================================================
# Part B · Customer segmentation
# =============================================================================

FEATURES = ["watch_hours_per_week", "sessions_per_week", "genres_watched_90d",
            "days_since_last_session", "tenure_months", "mobile_share"]
LOG_FEATURES = ["watch_hours_per_week", "sessions_per_week", "days_since_last_session", "tenure_months"]
FEATURE_LABELS = ["Watch hours / week", "Sessions / week", "Genres (90 days)",
                  "Days since last session", "Tenure (months)", "Mobile share"]


def prepare_features(subs: pd.DataFrame) -> np.ndarray:
    x = subs[FEATURES].astype(float).copy()
    for c in LOG_FEATURES:
        x[c] = np.log1p(x[c])                     # tame the long right tails
    z, _, _ = st.standardize(x.to_numpy())
    return z


def name_segments(profile: pd.DataFrame) -> dict:
    """Name 4 clusters from their profiles with simple, explainable rules."""
    names, left = {}, set(profile.index)
    for col, name in [("days_since_last_session", "Drifting"),
                      ("watch_hours_per_week", "Binge enthusiasts"),
                      ("mobile_share", "Mobile snackers")]:
        k = profile.loc[list(left), col].idxmax()
        names[k] = name
        left.remove(k)
    names[left.pop()] = "Casual weekenders"
    return names


def segmentation(summary: dict) -> pd.DataFrame:
    subs = pd.read_csv(DATA / "subscribers.csv")
    z = prepare_features(subs)

    # choose k: elbow (inertia) + silhouette on a fixed random sample
    rng = np.random.default_rng(11)
    sample = rng.choice(len(z), 2000, replace=False)
    ks, inertias, sils = list(range(2, 8)), [], []
    for k in ks:
        res = st.kmeans(z, k, n_init=5, seed=k)
        inertias.append(res["inertia"])
        sils.append(st.silhouette_score(z[sample], res["labels"][sample]))
    best_k = ks[int(np.argmax(sils))]
    summary["k_selection"] = {"k": ks, "inertia": [round(v, 1) for v in inertias],
                              "silhouette": [round(v, 3) for v in sils], "chosen_k": best_k}

    final = st.kmeans(z, best_k, n_init=10, seed=99)
    subs["cluster"] = final["labels"]
    profile = subs.groupby("cluster")[FEATURES].mean()
    names = name_segments(profile) if best_k == 4 else {k: f"Segment {k + 1}" for k in profile.index}
    subs["segment"] = subs.cluster.map(names)

    # how well did k-means recover the hidden personas? (purity)
    ct = pd.crosstab(subs.segment, subs.true_persona)
    purity = ct.max(axis=1).sum() / len(subs)
    summary["purity_vs_true_personas"] = round(float(purity), 4)

    seg = subs.groupby("segment").agg(
        subscribers=("subscriber_id", "size"),
        watch_hours=("watch_hours_per_week", "mean"),
        sessions=("sessions_per_week", "mean"),
        genres=("genres_watched_90d", "mean"),
        days_since_last=("days_since_last_session", "median"),
        tenure_months=("tenure_months", "median"),
        mobile_share=("mobile_share", "mean"),
        premium_share=("plan", lambda p: (p == "Premium").mean()),
        churn_30d=("cancelled_next_30d", "mean"),
        churners=("cancelled_next_30d", "sum"),
    ).sort_values("churn_30d")
    seg["share_of_base"] = seg.subscribers / seg.subscribers.sum()
    seg["share_of_churn"] = seg.churners / seg.churners.sum()

    table = pd.DataFrame({
        "segment": seg.index,
        "subscribers": seg.subscribers.map("{:,}".format),
        "share_of_base": seg.share_of_base.map(pct),
        "watch_hrs_wk": seg.watch_hours.round(1),
        "sessions_wk": seg.sessions.round(1),
        "days_since_last (median)": seg.days_since_last.astype(int),
        "mobile_share": seg.mobile_share.map(lambda v: pct(v, 0)),
        "premium_plan": seg.premium_share.map(lambda v: pct(v, 0)),
        "churn_next_30d": seg.churn_30d.map(pct),
        "share_of_all_churn": seg.share_of_churn.map(pct),
    })
    (RES / "segments.md").write_text(md_table(table))
    summary["segments"] = table.to_dict("records")

    # ---- figures --------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(8, 3))
    axes[0].plot(ks, inertias, "o-", color=BLUE, lw=2, ms=6)
    axes[0].set_title("Elbow: within-cluster spread")
    axes[0].set_xlabel("k (number of segments)")
    axes[1].plot(ks, sils, "o-", color=BLUE, lw=2, ms=6)
    axes[1].scatter([best_k], [max(sils)], color=ORANGE, s=70, zorder=3)
    axes[1].set_title(f"Silhouette: best at k = {best_k}")
    axes[1].set_xlabel("k (number of segments)")
    for a in axes:
        a.grid(color=GRID)
        a.set_axisbelow(True)
    finish(fig, "06_choosing_k.png")

    # PCA scatter (4 segments -> colour AND marker shape, so colour is never alone)
    pcs, expl = st.pca_2d(z)
    order = list(seg.index)
    colors = [BLUE, AQUA, VIOLET, ORANGE]
    markers = ["o", "s", "^", "D"]
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    idx = rng.choice(len(z), 3000, replace=False)
    for s_name, c, mk in zip(order, colors, markers):
        m = (subs.segment.to_numpy() == s_name)[idx]
        ax.scatter(pcs[idx][m, 0], pcs[idx][m, 1], s=10, color=c, marker=mk, alpha=0.6,
                   label=s_name, edgecolors="none")
    ax.set_xlabel(f"Principal component 1 ({100 * expl[0]:.0f}% of variance)")
    ax.set_ylabel(f"Principal component 2 ({100 * expl[1]:.0f}% of variance)")
    ax.legend(frameon=False, markerscale=2, fontsize=9, loc="best")
    ax.set_title("Four behaviour segments (3,000-subscriber sample)")
    finish(fig, "07_segments_pca.png")

    # profile heatmap: z-score of each feature's segment mean
    prof = subs.groupby("segment")[FEATURES].mean().loc[order]
    zprof = (prof - subs[FEATURES].mean()) / subs[FEATURES].std()
    from matplotlib.colors import LinearSegmentedColormap
    div = LinearSegmentedColormap.from_list("div", [BLUE, "#f2f2f2", ORANGE])
    fig, ax = plt.subplots(figsize=(8, 3.2))
    im = ax.imshow(zprof.to_numpy(), cmap=div, vmin=-1.6, vmax=1.6, aspect="auto")
    for i in range(len(order)):
        for j, f in enumerate(FEATURES):
            raw = prof.iloc[i, j]
            txt = f"{raw:.0%}" if f == "mobile_share" else f"{raw:.1f}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=9, color=TEXT)
    ax.set_xticks(range(len(FEATURES)), FEATURE_LABELS, rotation=20, ha="right", fontsize=9)
    ax.set_yticks(range(len(order)), order)
    ax.tick_params(length=0)
    for s_ in ax.spines.values():
        s_.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("Standard deviations from average", color=MUTED, fontsize=8)
    cb.outline.set_visible(False)
    ax.set_title("Segment profiles (cell = segment average; colour = above or below the base)")
    finish(fig, "08_segment_profiles.png")

    # churn by segment with Wilson CI
    fig, ax = plt.subplots(figsize=(6.5, 3))
    for i, s_name in enumerate(order):
        r = seg.loc[s_name]
        lo, hi = st.proportion_ci(int(r.churners), int(r.subscribers))
        ax.barh(i, 100 * r.churn_30d, color=ORANGE if s_name == "Drifting" else BLUE, height=0.6)
        ax.errorbar(100 * r.churn_30d, i, xerr=[[100 * (r.churn_30d - lo)], [100 * (hi - r.churn_30d)]],
                    color=TEXT, capsize=3, lw=1)
        ax.text(100 * hi + 0.4, i, f"{100 * r.churn_30d:.1f}%", va="center", fontsize=9, color=TEXT)
    ax.set_yticks(range(len(order)), order)
    ax.set_xlabel("Cancelled in the next 30 days, % (bars = 95% CI)")
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    ax.set_title("Churn risk by segment")
    finish(fig, "09_churn_by_segment.png")
    return subs


def main() -> None:
    FIG.mkdir(exist_ok=True)
    RES.mkdir(exist_ok=True)
    summary: dict = {}
    ab_test(load_experiment(), summary)
    segmentation(summary)
    (RES / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
