import os
import re

import pytest

from nyctaxi.bigquery import queries as Q
from nyctaxi.bigquery.schema import TRIPS_CLUSTERING, TRIPS_FIELDS, TRIPS_PARTITION_FIELD, trips_ddl
from nyctaxi.spark.pipeline import TRIPS_OUTPUT_COLUMNS


def test_schema_matches_spark_output_columns():
    assert [f[0] for f in TRIPS_FIELDS] == TRIPS_OUTPUT_COLUMNS
    assert TRIPS_PARTITION_FIELD == "pickup_date"
    assert set(TRIPS_CLUSTERING) <= set(TRIPS_OUTPUT_COLUMNS)
    assert len(TRIPS_CLUSTERING) <= 4  # BigQuery limit


def test_ddl_has_partition_and_cluster():
    ddl = trips_ddl("p.d.trips")
    assert "PARTITION BY pickup_date" in ddl
    assert "CLUSTER BY pickup_zone, pickup_hour, day_type" in ddl


def test_all_sql_templates_render_and_filter_partitions():
    files = Q.list_queries()
    assert len(files) >= 8
    for p in files:
        sql = Q.render(p.read_text(), TRIPS="p.d.trips", START_DATE="2016-01-01", END_DATE="2016-06-30")
        assert "${" not in sql, p.name
        assert "`p.d.trips`" in sql, p.name
        # every query bounds the partition column, so BigQuery can prune
        assert re.search(r"pickup_date\s+BETWEEN", sql), p.name


def test_render_rejects_missing_parameter():
    with pytest.raises(KeyError):
        Q.render("SELECT 1 FROM `${TRIPS}`")


def test_missing_project_is_reported_cleanly(monkeypatch):
    from nyctaxi.bigquery.client import BigQueryUnavailable, get_context
    from nyctaxi.config import BigQuerySettings

    monkeypatch.delenv("BQ_EMULATOR_HOST", raising=False)
    with pytest.raises(BigQueryUnavailable):
        get_context(BigQuerySettings(project=None))


def test_missing_credentials_are_reported_cleanly(monkeypatch, tmp_path):
    from nyctaxi.bigquery.client import BigQueryUnavailable, get_context
    from nyctaxi.config import BigQuerySettings

    monkeypatch.delenv("BQ_EMULATOR_HOST", raising=False)
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(tmp_path / "does-not-exist.json"))
    monkeypatch.setenv("CLOUDSDK_CONFIG", str(tmp_path))  # no gcloud ADC
    monkeypatch.setenv("NO_GCE_CHECK", "true")
    with pytest.raises(BigQueryUnavailable):
        get_context(BigQuerySettings(project="some-project"))


@pytest.mark.bigquery
@pytest.mark.skipif(not os.environ.get("BQ_EMULATOR_HOST"), reason="set BQ_EMULATOR_HOST to run against bigquery-emulator")
def test_emulator_roundtrip(spark, tmp_path):
    """Load the fixture through the real loader and check SQL results against Spark."""
    from conftest import TRIPS, WEATHER
    from nyctaxi.bigquery import loader
    from nyctaxi.config import load_settings
    from nyctaxi.spark import aggregates as A
    from nyctaxi.spark.pipeline import build_trips, write_outputs

    trips = build_trips(spark, TRIPS, WEATHER).cache()
    write_outputs(trips, str(tmp_path), files_per_table=2)
    s = load_settings()
    s.bigquery.project = "local-test"
    s.bigquery.dataset = "pytest_ds"
    s.bigquery.trips_table = "trips_fixture"
    stats = loader.run(str(tmp_path), include_aggregates=False, settings=s)
    assert stats["trips"]["rows_in_table"] == trips.count()

    from nyctaxi.bigquery.client import get_context

    ctx = get_context(s.bigquery)
    out = Q.run_all(ctx, "trips_fixture", tmp_path / "q")
    failed = [q for q in out if q["status"] != "ok"]
    assert not failed, failed
    import pandas as pd

    top = pd.read_csv(tmp_path / "q" / "03_top_pickup_zones.csv")
    zd = A.zone_demand(trips).toPandas().set_index("pickup_zone")
    for _, r in top.iterrows():
        assert zd.loc[r["pickup_zone"], "trip_count"] == r["trips"]


class _FakeDataset:
    def __init__(self, ms):
        self.default_partition_expiration_ms = ms


class _FakeClient:
    def __init__(self, ms):
        self._ms = ms

    def get_dataset(self, _ds_id):
        return _FakeDataset(self._ms)


@pytest.mark.parametrize(
    "ms, should_fail",
    [(None, False), (60 * 86_400_000, True), (20 * 365 * 86_400_000, False)],
)
def test_partition_expiration_check(ms, should_fail):
    from datetime import date

    from nyctaxi.bigquery.client import BQContext, PartitionExpirationError, check_partition_expiration

    ctx = BQContext(client=_FakeClient(ms), project="p", dataset="d", location="US", emulator=False)
    if should_fail:
        with pytest.raises(PartitionExpirationError, match="bq update --default_partition_expiration 0"):
            check_partition_expiration(ctx, "2016-01-01", today=date(2026, 12, 21))
    else:
        check_partition_expiration(ctx, "2016-01-01", today=date(2026, 12, 21))


@pytest.mark.parametrize(
    "requested, ms, expected",
    [
        ("auto", None, "partitioned"),
        ("auto", 60 * 86_400_000, "clustered"),
        ("clustered", None, "clustered"),
        ("partitioned", None, "partitioned"),
        ("partitioned", 60 * 86_400_000, "error"),
        ("bogus", None, "valueerror"),
    ],
)
def test_resolve_layout(requested, ms, expected):
    from nyctaxi.bigquery.client import BQContext, PartitionExpirationError
    from nyctaxi.bigquery.loader import resolve_layout

    ctx = BQContext(client=_FakeClient(ms), project="p", dataset="d", location="US", emulator=False)
    if expected == "error":
        with pytest.raises(PartitionExpirationError):
            resolve_layout(ctx, requested)
    elif expected == "valueerror":
        with pytest.raises(ValueError):
            resolve_layout(ctx, requested)
    else:
        assert resolve_layout(ctx, requested) == expected
