"""
Generate the SYNTHETIC datasets for this project (fixed seed, numpy only).

Nothing here is real company or customer data. "StreamLoop" is a fictional
video-streaming subscription. Two files are written to data/:

experiment_users.csv
    40,000 free-trial sign-ups randomly split between the current onboarding
    (control) and a new personalised onboarding (treatment). Built-in truth:
      * treatment lifts trial-to-paid conversion on mobile (+3.5 pts),
        a little on web (+1 pt) and not at all on TV
      * treatment lowers the daily churn hazard of paying users by 12%

subscribers.csv
    12,000 paying subscribers with engagement features, drawn from four
    hidden behaviour groups (personas) that the k-means step should recover,
    plus whether each subscriber cancelled in the following 30 days.

Usage:  python src/generate_data.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 2025
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

START = np.datetime64("2025-03-03")   # experiment start (Monday)
DAYS = 56                             # 8 weeks of sign-ups
CUTOFF = np.datetime64("2025-08-31")  # last day of observation
TRIAL_DAYS = 7

PLANS = np.array(["Basic", "Standard", "Premium"])
PRICES = {"Basic": 9.99, "Standard": 15.99, "Premium": 22.99}   # CAD per month


def make_experiment(rng: np.random.Generator, n: int = 40_000) -> pd.DataFrame:
    signup = START + rng.integers(0, DAYS, n).astype("timedelta64[D]")
    group = np.where(rng.random(n) < 0.5, "control", "treatment")
    platform = rng.choice(["mobile", "tv", "web"], n, p=[0.45, 0.30, 0.25])
    channel = rng.choice(["paid_social", "search", "organic", "referral"], n,
                         p=[0.35, 0.25, 0.25, 0.15])

    # ---- trial-to-paid conversion ----------------------------------------
    base = pd.Series(platform).map({"mobile": 0.16, "tv": 0.21, "web": 0.18}).to_numpy()
    mult = pd.Series(channel).map({"paid_social": 0.85, "search": 1.0,
                                   "organic": 1.1, "referral": 1.25}).to_numpy()
    lift = pd.Series(platform).map({"mobile": 0.035, "tv": 0.0, "web": 0.01}).to_numpy()
    p_convert = base * mult + np.where(group == "treatment", lift, 0.0)
    converted = rng.random(n) < p_convert

    plan = np.where(converted, rng.choice(PLANS, n, p=[0.45, 0.40, 0.15]), "")
    price = pd.Series(plan).map(PRICES).fillna(0.0).to_numpy()
    paid_start = signup + np.timedelta64(TRIAL_DAYS, "D")

    # ---- paid retention: exponential time to cancel ----------------------
    daily_hazard = np.full(n, 0.10 / 30)                      # ~10% a month
    daily_hazard *= np.where(group == "treatment", 0.88, 1.0)
    daily_hazard *= np.where(plan == "Premium", 0.80, 1.0)
    daily_hazard *= np.where(channel == "referral", 0.80, 1.0)
    time_to_cancel = rng.exponential(1 / daily_hazard)

    max_follow = (CUTOFF - paid_start).astype(int)            # days observable
    cancelled = converted & (time_to_cancel <= max_follow)
    paid_days = np.where(converted, np.minimum(time_to_cancel, max_follow), np.nan)

    # revenue in the first 90 days after sign-up: charges on paid days 0, 30, 60
    charges = sum((converted & (time_to_cancel > d)).astype(int) for d in (0, 30, 60))
    revenue_90d = np.round(charges * price, 2)

    return pd.DataFrame({
        "user_id": np.arange(1, n + 1),
        "signup_date": signup.astype(str),
        "group": group,
        "platform": platform,
        "channel": channel,
        "converted": converted.astype(int),
        "plan": plan,
        "monthly_price_cad": price,
        "paid_days_observed": np.round(paid_days, 1),
        "cancelled": cancelled.astype(int),
        "revenue_90d_cad": revenue_90d,
    })


PERSONAS = {
    #                  share  hours sessions genres days_since tenure mobile churn30
    "Binge enthusiasts": (0.22, 14.0, 9.0, 7.0, 1.0, 14.0, 0.30, 0.03),
    "Casual weekenders": (0.38, 4.0, 2.5, 3.0, 4.0, 9.0, 0.40, 0.06),
    "Mobile snackers":   (0.25, 5.0, 10.0, 4.0, 1.5, 5.0, 0.85, 0.08),
    "Drifting":          (0.15, 1.0, 0.7, 1.5, 18.0, 7.0, 0.50, 0.22),
}


def make_subscribers(rng: np.random.Generator, n: int = 12_000) -> pd.DataFrame:
    names = list(PERSONAS)
    shares = [PERSONAS[k][0] for k in names]
    persona = rng.choice(names, n, p=shares)
    p = np.array([PERSONAS[k][1:] for k in persona])

    def lognormal_around(mean, sigma):
        return mean * rng.lognormal(-sigma ** 2 / 2, sigma, size=len(mean))

    hours = lognormal_around(p[:, 0], 0.35)
    sessions = lognormal_around(p[:, 1], 0.35)
    genres = np.clip(np.round(lognormal_around(p[:, 2], 0.30)), 1, 12)
    days_since = np.round(lognormal_around(p[:, 3], 0.50))
    tenure = np.clip(np.round(lognormal_around(p[:, 4], 0.50)), 1, 60)
    mobile = np.clip(p[:, 5] + rng.normal(0, 0.10, n), 0, 1)
    plan = np.where(persona == "Binge enthusiasts",
                    rng.choice(PLANS, n, p=[0.20, 0.45, 0.35]),
                    rng.choice(PLANS, n, p=[0.50, 0.40, 0.10]))
    churned = rng.random(n) < p[:, 6]

    return pd.DataFrame({
        "subscriber_id": np.arange(1, n + 1),
        "plan": plan,
        "watch_hours_per_week": np.round(hours, 1),
        "sessions_per_week": np.round(sessions, 1),
        "genres_watched_90d": genres.astype(int),
        "days_since_last_session": days_since.astype(int),
        "tenure_months": tenure.astype(int),
        "mobile_share": np.round(mobile, 2),
        "cancelled_next_30d": churned.astype(int),
        "true_persona": persona,   # kept ONLY to check the clustering afterwards
    })


def main() -> None:
    rng = np.random.default_rng(SEED)
    DATA.mkdir(exist_ok=True)
    exp = make_experiment(rng)
    subs = make_subscribers(rng)
    exp.to_csv(DATA / "experiment_users.csv", index=False)
    subs.to_csv(DATA / "subscribers.csv", index=False)
    print(f"experiment_users.csv  {len(exp):,} rows")
    print(f"subscribers.csv       {len(subs):,} rows")


if __name__ == "__main__":
    main()
