from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from feast import FeatureStore
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_score

from fstore.data import START, build

REPO = Path(__file__).resolve().parents[2] / "feature_repo"
FEATS = ["support_calls_7d", "dropped_calls_7d", "data_gb_7d", "bill_usd"]
REFS = [f"usage_daily:{f}" for f in FEATS]


def prepare(usage: pd.DataFrame | None = None, labels: pd.DataFrame | None = None, seed: int = 0):
    if usage is None:
        usage, labels = build(seed=seed)
    (REPO / "data").mkdir(exist_ok=True)
    usage.to_parquet(REPO / "data/usage_daily.parquet")
    fs = FeatureStore(repo_path=str(REPO))
    import subprocess
    subprocess.run(["feast", "apply"], cwd=REPO, check=True, capture_output=True)
    return fs, usage, labels


def point_in_time(fs, labels) -> pd.DataFrame:
    return fs.get_historical_features(entity_df=labels, features=REFS).to_df()


def latest_join(usage, labels) -> pd.DataFrame:
    """The shortcut: each subscriber's most recent feature row, whatever date the label is for."""
    last = usage.sort_values("event_timestamp").groupby("subscriber_id").tail(1).drop(columns="event_timestamp")
    return labels.merge(last, on="subscriber_id", how="left")


def leakage(fs, usage, labels) -> pd.DataFrame:
    """Train on the day-30 and day-45 labels, estimate with cross-validation, then score the day-60 labels
    with point-in-time features: the number that would actually hold in production."""
    test_day = START + pd.Timedelta(days=60)
    pit = point_in_time(fs, labels)
    naive = latest_join(usage, labels)
    test = pit[pit.event_timestamp == test_day].dropna()
    rows = []
    for name, df in (("latest features (shortcut)", naive), ("point-in-time features (Feast)", pit)):
        tr = df[df.event_timestamp < test_day].dropna()
        m = LogisticRegression(max_iter=2000)
        cv = cross_val_score(m, tr[FEATS], tr.churns_in_30d, cv=5, scoring="roc_auc").mean()
        m.fit(tr[FEATS], tr.churns_in_30d)
        real = roc_auc_score(test.churns_in_30d, m.predict_proba(test[FEATS])[:, 1])
        rows.append({"training features": name, "cross_validated_auc": round(cv, 3),
                     "auc_on_day_60_as_served": round(real, 3), "optimism": round(cv - real, 3)})
    return pd.DataFrame(rows)


def ttl(fs, usage, labels, gap_days: int = 10, share: float = 0.2, seed: int = 1) -> pd.DataFrame:
    """Some subscribers' usage feed stops 10 days before the label date. Feast's 7-day TTL returns nothing;
    the shortcut returns a 10-day-old value as if it were current."""
    rng = np.random.default_rng(seed)
    day = START + pd.Timedelta(days=60)
    lab = labels[labels.event_timestamp == day]
    gone = set(rng.choice(lab.subscriber_id, int(share * len(lab)), replace=False))
    cut = usage[~(usage.subscriber_id.isin(gone) & (usage.event_timestamp > day - pd.Timedelta(days=gap_days)))]
    fs, _, _ = prepare(cut, labels)
    pit = point_in_time(fs, lab)
    asof = pd.merge_asof(lab.sort_values("event_timestamp"), cut.sort_values("event_timestamp"),
                         on="event_timestamp", by="subscriber_id")  # point-in-time but with no age limit
    rows = []
    for name, df in (("Feast, ttl 7 days", pit), ("as-of join, no age limit", asof)):
        stale = df[df.subscriber_id.isin(gone)]
        rows.append({"join": name, "subscribers_with_stopped_feed": len(stale),
                     "returned_a_value": int(stale.support_calls_7d.notna().sum()),
                     "returned_missing": int(stale.support_calls_7d.isna().sum())})
    prepare(usage, labels)  # put the full data back
    return pd.DataFrame(rows)


def online(fs, usage, n: int = 200) -> pd.DataFrame:
    """Materialise the latest values into the SQLite online store and read them back one subscriber at a time."""
    end = usage.event_timestamp.max() + pd.Timedelta(hours=1)
    t = time.perf_counter()
    fs.materialize(start_date=(end - pd.Timedelta(days=8)).to_pydatetime(), end_date=end.to_pydatetime())
    mat = time.perf_counter() - t
    ids = usage[usage.event_timestamp == usage.event_timestamp.max()].subscriber_id.head(n).tolist()
    lat, rows = [], []
    for i in ids:
        t = time.perf_counter()
        rows.append(fs.get_online_features(features=REFS, entity_rows=[{"subscriber_id": int(i)}]).to_dict())
        lat.append((time.perf_counter() - t) * 1000)
    latest = usage.sort_values("event_timestamp").groupby("subscriber_id").tail(1).set_index("subscriber_id")
    same = sum(r["support_calls_7d"][0] == latest.loc[i, "support_calls_7d"] and
               abs(r["data_gb_7d"][0] - latest.loc[i, "data_gb_7d"]) < 1e-4 for i, r in zip(ids, rows))
    return pd.DataFrame([{"materialize_s": round(mat, 1), "lookups": len(ids),
                          "online_equals_latest_offline": f"{same}/{len(ids)}",
                          "lookup_p50_ms": round(float(np.median(lat)), 2), "lookup_p99_ms": round(float(np.percentile(lat, 99)), 2)}])
