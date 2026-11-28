"""Ninety days of daily usage features per subscriber, and churn events.

The trap: in the days before a customer leaves, they call support more and use less data. A training set that
joins each churn label to the *latest* features (rather than the features as they were when the label's
prediction would have been made) sees those final days, and the model looks far better than it will be.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

START = pd.Timestamp("2025-01-01", tz="UTC")
DAYS = 90


def build(subscribers: int = 3_000, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    risk = rng.gamma(2, 0.5, subscribers)
    churn_day = np.where(rng.random(subscribers) < 0.25 * risk / risk.mean(), rng.integers(30, DAYS + 30, subscribers), 10_000)
    rows = []
    for d in range(DAYS):
        ts = START + pd.Timedelta(days=d)
        active = churn_day > d
        days_left = churn_day - d
        leaving = active & (days_left <= 10)  # the last ten days before churn look different
        sub = np.arange(subscribers)[active]
        n = len(sub)
        rows.append(pd.DataFrame({
            "subscriber_id": sub, "event_timestamp": ts,
            "support_calls_7d": rng.poisson(0.4 * risk[active] + 2.5 * leaving[active]),
            "dropped_calls_7d": rng.poisson(1.5 + 0.5 * risk[active]),
            "data_gb_7d": (rng.lognormal(2.0, 0.5, n) * np.where(leaving[active], 0.4, 1.0)).astype("float32"),
            "bill_usd": (60 + 10 * risk[active] + rng.normal(0, 3, n)).astype("float32")}))
    usage = pd.concat(rows, ignore_index=True)
    # labels: on each day 30, 45 and 60, does the subscriber churn within the next 30 days?
    labels = []
    for d in (30, 45, 60):
        alive = np.arange(subscribers)[churn_day > d]
        labels.append(pd.DataFrame({"subscriber_id": alive, "event_timestamp": START + pd.Timedelta(days=d),
                                    "churns_in_30d": ((churn_day[alive] - d) <= 30).astype(int)}))
    return usage, pd.concat(labels, ignore_index=True)
