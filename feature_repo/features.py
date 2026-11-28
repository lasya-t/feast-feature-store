"""Feature definitions: daily usage per subscriber, from a Parquet file written by the batch pipeline."""
from datetime import timedelta

from feast import Entity, FeatureView, Field, FileSource
from feast.types import Float32, Int64

subscriber = Entity(name="subscriber", join_keys=["subscriber_id"])

usage_source = FileSource(path="data/usage_daily.parquet", timestamp_field="event_timestamp")

usage_daily = FeatureView(
    name="usage_daily",
    entities=[subscriber],
    ttl=timedelta(days=7),  # a value older than a week is treated as missing
    schema=[
        Field(name="support_calls_7d", dtype=Int64),
        Field(name="dropped_calls_7d", dtype=Int64),
        Field(name="data_gb_7d", dtype=Float32),
        Field(name="bill_usd", dtype=Float32),
    ],
    source=usage_source,
)
