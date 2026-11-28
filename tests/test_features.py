import warnings

import pandas as pd
import pytest

from fstore import experiments as ex
from fstore.data import START, build

warnings.simplefilter("ignore")


@pytest.fixture(scope="module")
def store():
    usage, labels = build(subscribers=800, seed=3)
    return ex.prepare(usage, labels)


def test_churners_change_before_leaving():
    usage, _ = build(subscribers=800, seed=3)
    assert usage.groupby("subscriber_id").event_timestamp.max().nunique() > 1  # some subscribers stop early


def test_point_in_time_never_looks_ahead(store):
    fs, usage, labels = store
    pit = ex.point_in_time(fs, labels.head(300))
    # each returned value must equal the row on or before the label date, never after it
    asof = pd.merge_asof(labels.head(300).sort_values("event_timestamp"), usage.sort_values("event_timestamp"),
                         on="event_timestamp", by="subscriber_id")
    m = pit.merge(asof, on=["subscriber_id", "event_timestamp"], suffixes=("", "_asof"))
    assert (m.support_calls_7d == m.support_calls_7d_asof).all()


def test_latest_join_is_optimistic(store):
    fs, usage, labels = store
    t = ex.leakage(fs, usage, labels).set_index("training features")
    assert t.iloc[0].optimism > 0.1 > t.iloc[1].optimism


def test_ttl_hides_stale_values(store):
    fs, usage, labels = store
    t = ex.ttl(fs, usage, labels).set_index("join")
    assert t.loc["Feast, ttl 7 days", "returned_a_value"] == 0
    assert t.loc["as-of join, no age limit", "returned_missing"] == 0


def test_online_matches_offline(store):
    fs, usage, labels = ex.prepare(*build(subscribers=800, seed=3))
    t = ex.online(fs, usage, n=50).iloc[0]
    assert t.online_equals_latest_offline == "50/50"
