# A/B Test, Retention Curves and Customer Segmentation in Python

**Should a streaming service roll out its new onboarding, and which subscribers are most likely to cancel?**

An end-to-end experiment readout and a k-means segmentation, with every statistic written from scratch in **NumPy** and every chart in **Matplotlib** (pandas for tables). The hand-written statistics are tested against scipy.

> **About the data:** everything here is **synthetic**. `src/generate_data.py` simulates a fictional streaming subscription ("StreamLoop") with a fixed seed. No real company or customer data is used. [WALKTHROUGH.md](WALKTHROUGH.md) explains exactly what the simulation builds in, so you can check that the analysis finds it.

---

## Part A · Onboarding A/B test

40,000 free-trial sign-ups (3 March to 27 April 2025) were randomly split between the current onboarding (**control**) and a new personalised onboarding (**treatment**).

| Check | Result |
|---|---|
| Sample ratio mismatch | 20,188 control vs 19,812 treatment, chi-square p = 0.060, so the split is healthy |
| **Trial-to-paid conversion** | **18.45% → 19.48%, +1.04 pts (+5.6% relative), 95% CI +0.27 to +1.80 pts, p = 0.0082** |
| Minimum detectable effect | 1.09 pts with 19,812 per group (80% power). The observed lift is just below it, so the effect is real but its size is estimated roughly |
| 90-day revenue per trial user | $7.25 → $7.76 CAD, +$0.50, bootstrap 95% CI $0.17 to $0.83 |
| Paid retention at day 90 | 75.1% → 77.7%, log-rank p = 0.0001 |

![Conversion by group](figures/01_conversion_by_group.png)

### Where the lift comes from

With three platforms, each is tested at 0.05 / 3 (Bonferroni correction) to avoid finding a lift by chance.

| platform | users | control | treatment | lift_pts | ci_98.3% | p_value | significant |
|---|---|---|---|---|---|---|---|
| mobile | 18,056 | 16.3% | 19.3% | 2.98 | +1.61 to +4.34 | <0.0001 | yes |
| tv | 12,007 | 21.7% | 20.7% | -0.97 | -2.76 to +0.81 | 0.1916 | no |
| web | 9,937 | 18.3% | 18.3% | -0.05 | -1.91 to +1.81 | 0.95 | no |

![Lift by platform](figures/02_lift_by_platform.png)

### Revenue and retention

![Revenue bootstrap](figures/03_revenue_bootstrap.png)

| day | control | treatment | gap_pts |
|---|---|---|---|
| 30 | 91.1% | 92.7% | 1.6 |
| 60 | 82.8% | 84.3% | 1.5 |
| 90 | 75.1% | 77.7% | 2.6 |

![Retention curves](figures/04_retention_curves.png)

**Recommendation:** roll the new onboarding out on mobile, where it adds about 3 points of conversion. TV and web show no measurable change, so either ship it there only if it costs nothing extra to maintain, or design a TV-specific version and test again. A follow-up test should be sized for the platform-level effect (see the power curve below).

![Power curve](figures/05_power_curve.png)

---

## Part B · Customer segmentation

12,000 paying subscribers, six behaviour features (watch hours, sessions, genres, days since last session, tenure, share of viewing on mobile). Features were log-transformed where skewed, standardized, and clustered with k-means (k-means++ starts, best of 10 runs).

![Choosing k](figures/06_choosing_k.png)

The elbow bends at k = 4 and the silhouette peaks there (0.438), essentially tied with k = 3 (0.437). Four segments were kept because the fourth separates a clearly different group (mobile snackers) that matters for the A/B result above.

| segment | subscribers | share_of_base | watch_hrs_wk | sessions_wk | days_since_last (median) | mobile_share | premium_plan | churn_next_30d | share_of_all_churn |
|---|---|---|---|---|---|---|---|---|---|
| Binge enthusiasts | 2,723 | 22.7% | 14.2 | 9.0 | 1 | 30% | 36% | 2.7% | 7.3% |
| Casual weekenders | 4,601 | 38.3% | 4.0 | 2.5 | 4 | 40% | 11% | 6.0% | 27.4% |
| Mobile snackers | 2,921 | 24.3% | 5.0 | 10.0 | 1 | 85% | 10% | 9.0% | 26.0% |
| Drifting | 1,755 | 14.6% | 1.0 | 0.7 | 16 | 50% | 10% | 22.6% | 39.3% |

![Segment profiles](figures/08_segment_profiles.png)

![Segments on the first two principal components](figures/07_segments_pca.png)

![Churn by segment](figures/09_churn_by_segment.png)

**What to do with it**

* **Drifting** subscribers are 14.6% of the base but 39.3% of next-month cancellations. They are the priority for win-back and re-engagement campaigns.
* **Mobile snackers** churn at 9.0% and are the same mobile audience the new onboarding helps most, so mobile-first features are worth testing with them.
* **Binge enthusiasts** churn least (2.7%) and 36% are already on Premium. Target them with upsell, not discounts.

Because the data is simulated, the clusters can be checked against the hidden personas: 99.5% of subscribers land in the segment that matches their persona. Real customer data is rarely this cleanly separated, which [WALKTHROUGH.md](WALKTHROUGH.md) discusses.

---

## Statistics implemented from scratch (`src/stats_tools.py`)

| Method | Function | Checked against |
|---|---|---|
| Sample ratio mismatch (chi-square) | `srm_check` | `scipy.stats.chisquare` |
| Two-proportion z-test and CI | `two_proportion_ztest` | scipy normal distribution |
| Wilson confidence interval | `proportion_ci` | `scipy.stats.binomtest` |
| Bootstrap CI for a difference in means | `bootstrap_diff_in_means` | – |
| Power: MDE and sample size | `mde_two_proportions`, `sample_size_two_proportions` | each other |
| Kaplan-Meier with Greenwood CI | `kaplan_meier` | `scipy.stats.ecdf` (censored) |
| Log-rank test | `logrank_test` | known differences and known non-differences |
| k-means++ and silhouette | `kmeans`, `silhouette_score` | synthetic blobs |
| PCA via SVD | `pca_2d` | – |

## How to run it

```bash
git clone <this repo>
cd python-ab-test-retention-segmentation
pip install -r requirements.txt
python src/generate_data.py      # writes data/*.csv (already included in the repo)
python src/analysis.py           # writes figures/ and results/summary.json (about 10 seconds)
python -m pytest -q              # 8 tests: the numpy statistics against scipy
jupyter notebook notebooks/ab_test_and_segmentation.ipynb   # the narrated version
```

Every number in this README comes from `results/summary.json` and the tables in `results/`.

## Interactive app (Streamlit)

`app/streamlit_app.py` lets you filter the experiment by platform and channel, change the significance level, compare retention curves, and re-run the segmentation with a different number of segments. It uses the same numpy functions as the analysis.

```bash
pip install -r app/requirements.txt
streamlit run app/streamlit_app.py
```

To publish it free on Streamlit Community Cloud: sign in at share.streamlit.io with GitHub, choose **Create app**, pick this repository, branch `main`, main file path `app/streamlit_app.py`, and deploy.

## Repository layout

```
python-ab-test-retention-segmentation/
├── README.md
├── WALKTHROUGH.md                         step-by-step explanation of every decision
├── notebooks/ab_test_and_segmentation.ipynb   narrated analysis, already run
├── src/
│   ├── generate_data.py                   synthetic data (seed 2025)
│   ├── stats_tools.py                     the statistics, in numpy
│   └── analysis.py                        full pipeline, all charts
├── app/streamlit_app.py                   interactive explorer (Streamlit)
├── tests/test_stats_tools.py              checks against scipy
├── data/                                  experiment_users.csv, subscribers.csv
├── figures/                               9 charts
└── results/                               summary.json and result tables
```
