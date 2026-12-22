# Walkthrough: how this project was built, step by step

This explains every step behind the project, in the order it was done, so you can rebuild it, change it, and explain any decision in an interview.

---

## Step 1 · Frame two business questions

1. **Experiment:** the product team built a personalised onboarding flow for new trial users. Should they roll it out?
2. **Segmentation:** the retention team wants a handful of subscriber groups they can treat differently. What are they, and which ones cancel?

Before touching data, the experiment gets a written plan, because deciding metrics after seeing results is how false wins happen:

* **Primary metric:** trial-to-paid conversion (the decision rests on this one).
* **Secondary metrics:** 90-day revenue per trial user, and paid retention.
* **Significance level:** 5%, two-sided.
* **Segment cut:** platform (mobile, TV, web), with a correction for testing three groups.

## Step 2 · Simulate realistic data (`src/generate_data.py`)

The data is synthetic and the README says so. Building it yourself has a big advantage: you know the true answer, so you can check that your analysis finds it.

**Experiment data (40,000 trial users):**

1. Each user gets a sign-up date in an 8-week window, a random group (50/50), a platform (45% mobile, 30% TV, 25% web) and an acquisition channel.
2. **Conversion** depends on platform (TV converts best) and channel (referrals best, paid social worst). The treatment adds +3.5 points on mobile, +1 point on web and nothing on TV. That is the "truth" the analysis should recover.
3. Converted users get a plan (Basic $9.99, Standard $15.99, Premium $22.99 CAD a month).
4. **Retention:** each paying user gets a random time until they cancel, from an exponential distribution with about a 10% monthly cancellation rate. Treatment users cancel 12% less, Premium and referral users less again.
5. Observation stops on 31 August 2025. Anyone who hasn't cancelled by then is **censored**: we know they lasted *at least* that long, not how long they'll stay.
6. **90-day revenue** counts the charges on paid days 0, 30 and 60 for users still subscribed.

**Subscriber data (12,000 paying users):** each subscriber is drawn from one of four hidden personas (binge enthusiasts, casual weekenders, mobile snackers, drifting), each with its own typical watch hours, sessions, genres, days since last session, tenure, mobile share and cancellation rate. Random noise (a lognormal multiplier per feature per person) makes the groups overlap a little. The persona is saved as `true_persona` only so the clustering can be checked afterwards; it is never used to build the clusters.

Command: `python src/generate_data.py` writes `data/experiment_users.csv` and `data/subscribers.csv`. The fixed seed (`SEED = 2025`) makes every run identical.

*A bug worth knowing about:* the first version drew one random multiplier for the whole column instead of one per subscriber, so the personas had no noise at all and k-means matched them 100%. A perfect score is a warning sign, not a success. Passing `size=len(mean)` fixed it and purity dropped to a believable 99.5%.

## Step 3 · Write the statistics yourself (`src/stats_tools.py`)

Each method is a short numpy function, so you can explain how it works rather than just which library you called.

| Function | What it does, in plain terms |
|---|---|
| `srm_check` | Chi-square test on the group sizes. If the 50/50 split is badly off, the experiment is broken. |
| `two_proportion_ztest` | Compares two conversion rates. Uses the pooled rate for the z-statistic and the unpooled standard error for the confidence interval. |
| `proportion_ci` | Wilson interval for one rate; more accurate than "p ± 1.96 × se" for small or extreme rates. |
| `bootstrap_diff_in_means` | Resamples users 10,000 times to get a confidence interval without assuming a normal distribution. |
| `mde_two_proportions`, `sample_size_two_proportions` | Power analysis: the smallest lift a test can detect, and the sample a given lift needs. |
| `kaplan_meier` | Survival curve that handles censored users: at each cancellation time, survival is multiplied by (1 − cancellations ÷ people still at risk). Greenwood's formula gives the confidence band. |
| `logrank_test` | At every cancellation time, compares how many treatment users cancelled with how many you'd expect if both groups were the same. |
| `kmeans` | k-means++ chooses spread-out starting centres, then the algorithm alternates "assign each point to its nearest centre" and "move each centre to the mean of its points" until nothing changes. Best of several runs is kept. |
| `silhouette_score` | For each point: how close it is to its own cluster versus the nearest other cluster. Near 1 = well separated, near 0 = overlapping. |
| `pca_2d` | Principal components via singular value decomposition, used only to draw the clusters in two dimensions. |

## Step 4 · Test the statistics against scipy (`tests/test_stats_tools.py`)

Home-made statistics are only credible if they're checked. The tests compare each function with scipy's equivalent (chi-square, normal distribution, Wilson interval, censored Kaplan-Meier) and check the log-rank and k-means functions on data where the right answer is known.

Command: `python -m pytest -q` → `8 passed`.

## Step 5 · Check the experiment is valid before reading results

**Sample ratio mismatch:** 20,188 control and 19,812 treatment. The chi-square p-value is 0.060. The usual alarm level is 0.001, so the split is fine; a 50/50 coin over 40,000 users naturally drifts by a few hundred.

## Step 6 · Read the primary metric

Control converts at 18.45%, treatment at 19.48%: **+1.04 points**, or 5.6% relative. The 95% confidence interval is +0.27 to +1.80 points and p = 0.0082. The new onboarding works.

## Step 7 · Ask whether the test was big enough

With 19,812 users per group, the minimum detectable effect at 80% power is 1.09 points. The observed lift (1.04) is just below that, and detecting it reliably would need 22,453 per group. So the result is real, but the test only just had enough data, which is why the confidence interval is wide. In an interview this shows you understand power, not just p-values.

The power curve (`figures/05_power_curve.png`) is what you'd show a product manager when sizing the next test.

## Step 8 · Break it down by platform, carefully

Testing three platforms means three chances of a false positive, so each is tested at 0.05 / 3 = 0.0167 (Bonferroni correction), with matching 98.3% confidence intervals.

* **Mobile: +2.98 points, p < 0.0001.** The whole lift is here.
* TV: −0.97 points, not significant.
* Web: −0.05 points, not significant.

The simulation actually built in +1 point on web. The test couldn't see it, because 10,000 web users can't detect a 1-point lift. That's a useful honest point: "not significant" means "not detected", not "no effect".

## Step 9 · Check that conversion turns into money

Revenue per trial user is skewed: about four in five trial users pay nothing. The bootstrap resamples users 10,000 times. Result: **+$0.50 per trial user over 90 days** ($7.25 → $7.76), 95% CI $0.17 to $0.83, and 99.9% of bootstrap samples were above zero.

## Step 10 · Check retention with survival analysis

You can't simply average "days subscribed", because many users are still subscribed when the data ends. Kaplan-Meier handles that. At day 90, 77.7% of treatment payers are still subscribed against 75.1% of control payers, and the log-rank test gives p = 0.0001. So the new onboarding brings in more payers *and* they stay longer.

## Step 11 · Prepare features for segmentation

k-means groups points by distance, so two things matter:

1. **Skew:** watch hours, sessions, days since last session and tenure have long right tails. A few extreme values would dominate the distances, so these are log-transformed (`log1p`).
2. **Scale:** hours and shares are on different scales, so every feature is standardized to mean 0, standard deviation 1.

## Step 12 · Choose how many segments

* **Elbow:** within-cluster spread drops steeply up to k = 4 and slowly after.
* **Silhouette** (on a fixed sample of 2,000, since it compares every pair of points): 0.349, 0.437, **0.438**, 0.355, 0.316, 0.253 for k = 2 to 7.

k = 3 and k = 4 are essentially tied on silhouette. k = 4 was kept because the elbow points there and the extra segment (mobile snackers) is a distinct, useful group. Saying "the metrics were tied, so I chose on business usefulness" is a strong interview answer.

## Step 13 · Profile and name the segments

`analysis.name_segments` names clusters with simple rules so the naming is reproducible: highest days-since-last-session = **Drifting**, highest watch hours = **Binge enthusiasts**, highest mobile share = **Mobile snackers**, the rest = **Casual weekenders**.

The heatmap (`figures/08_segment_profiles.png`) shows each segment's average for each feature, coloured by how far above (orange) or below (blue) the whole base it is.

## Step 14 · Check the segments against the truth

Purity, the share of subscribers whose segment matches their hidden persona, is 99.5%. On real data there is no hidden truth, and segments usually overlap much more, so the real checks are: do the profiles make business sense, are the segments stable if you rerun with a different seed, and do they differ on outcomes such as churn.

## Step 15 · Link segments to churn

| Segment | Share of base | Churn next 30 days | Share of all churn |
|---|---|---|---|
| Binge enthusiasts | 22.7% | 2.7% | 7.3% |
| Casual weekenders | 38.3% | 6.0% | 27.4% |
| Mobile snackers | 24.3% | 9.0% | 26.0% |
| Drifting | 14.6% | 22.6% | 39.3% |

The headline: one segment in seven produces two cancellations in five.

## Step 16 · Build the notebook (`notebooks/`)

`notebooks/build_notebook.py` writes the notebook's cells and runs them, so the saved notebook always contains real, current output. The notebook tells the story in order and calls the same functions as `src/analysis.py`, so the two can't disagree.

Command: `python notebooks/build_notebook.py`, or open the notebook in Jupyter and run all cells.

## Step 17 · Add an interactive app (`app/streamlit_app.py`)

A Streamlit app turns the analysis into something a recruiter can click through: filter the test by platform and channel, change the significance level, compare retention curves, and change k for the segmentation. It imports the same functions from `src/`, so its numbers match the README (checked with Streamlit's built-in `AppTest`: 18.45% vs 19.48%, p = 0.0082 with no filters). `app/requirements.txt` holds only what the app needs, which keeps the free cloud deployment fast.

## Step 18 · Check every number

Every figure in the README was copied from `results/summary.json` or the tables in `results/`, and the notebook output was checked to match.

---

## How to talk about this project in an interview

> "I analysed an onboarding A/B test end to end in Python. I checked for sample ratio mismatch first, then found a 1-point conversion lift that was significant but close to the test's minimum detectable effect. Breaking it down by platform with a Bonferroni correction showed the whole lift came from mobile. Bootstrapping showed it added about 50 cents of 90-day revenue per trial user, and Kaplan-Meier curves showed treatment payers also stayed longer. Then I segmented paying subscribers with k-means and found that one segment, about 15% of the base, produced almost 40% of cancellations. I wrote the statistics in numpy and tested them against scipy."

Questions to be ready for:

* *Why check sample ratio mismatch first?* A broken split invalidates everything after it.
* *Why Bonferroni?* Three platform tests triple the chance of a false win.
* *Why bootstrap revenue?* It's heavily skewed, mostly zeros.
* *Why Kaplan-Meier and not average tenure?* Censored users would make the average too low.
* *Why log-transform before k-means?* Otherwise a few heavy users dominate the distances.

## Ideas to extend it yourself

1. Add a **CUPED** variance reduction using a pre-experiment metric.
2. Add a **sequential test** (checking results weekly without inflating false positives).
3. Rerun the segmentation with five different seeds and measure how stable the segments are.
4. In `generate_data.py`, change the web lift to +2.5 points and see whether the test now detects it.
