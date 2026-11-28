# feast-feature-store

A feature store for churn features with [Feast](https://feast.dev): daily usage features defined once, read
*point in time* for training and from a low-latency online store for serving. The experiment measures what
point-in-time correctness and TTLs actually protect against.

## Setup

- `feature_repo/features.py`: a `subscriber` entity and a `usage_daily` feature view (support calls, dropped
  calls, data used, bill) from a Parquet file, with a 7-day TTL.
- `feature_repo/feature_store.yaml`: the local provider, a file offline store, and SQLite for the registry and online
  store, so nothing needs a server.
- `src/fstore/data.py`: 90 days of daily features for 3,000 subscribers. In the ten days before a customer leaves,
  they call support more and use less data. Labels are taken on days 30, 45 and 60: will this subscriber churn in
  the next 30 days? (9.2% will.)

## Results

`python -m fstore` (with `PYTHONPATH=src`).

**Training features: the latest row vs point in time**

Train on the day-30 and day-45 labels, estimate with 5-fold cross-validation, then score the day-60 labels with
features as they really were on day 60.

| training features | cross-validated AUC | AUC on day 60, as served | optimism |
|---|---|---|---|
| each subscriber's latest row (the shortcut) | **0.926** | 0.689 | **+0.238** |
| point in time (`get_historical_features`) | 0.757 | **0.739** | +0.018 |

The shortcut joins each label to the subscriber's *most recent* features. For a customer who left on day 50, those
are the features from their last days, full of support calls, attached to a label from day 30. The model learns to
spot customers who have *already* started leaving, scores 0.93 in validation, and then does worse in production
than the honest model, because at prediction time those days haven't happened yet. Point-in-time features gave a
validation estimate within 0.02 of reality.

**A feed that stopped 10 days before the label date** (20% of subscribers on day 60)

| join | subscribers affected | returned a value | returned missing |
|---|---|---|---|
| Feast, TTL 7 days | 548 | 0 | 548 |
| as-of join with no age limit | 548 | **548** | 0 |

An as-of join without an age limit is point-in-time correct, but it hands back 10-day-old values as if they were
current. The TTL says "we don't know" instead, which the model or the pipeline can then handle explicitly.

**Online store**

| materialise | lookups | online value equals the latest offline value | lookup p50 | p99 |
|---|---|---|---|---|
| 0.3 s for the last 8 days | 200 | 200/200 | 0.13 ms | 0.37 ms |

The serving path reads the same definitions as training, so the values match exactly. A hand-written serving query
would have to reimplement the window and the TTL and keep them in step (see the training-serving-skew-checker repo
for what goes wrong).

## Layout

```
feature_repo/feature_store.yaml, features.py   Feast configuration and definitions
src/fstore/data.py                             the simulated features and labels
src/fstore/experiments.py                      the tables above
tests/                                         pytest
```

## Run

```
pip install -r requirements.txt
PYTHONPATH=src python -m fstore      # writes data and registry into feature_repo/data/, then runs `feast apply`
pytest -q
```

## Limits

Local file and SQLite stores. In production the offline store would be a warehouse (BigQuery, Snowflake, Spark) and
the online store Redis or DynamoDB, with materialisation on a schedule. The definitions stay the same.
