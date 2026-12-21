import numpy as np
import pandas as pd
import pytest

from conftest import MALFORMED, TRIPS, WEATHER

pytestmark = pytest.mark.spark


def test_numpy_round_parity(spark):
    from pyspark.sql import functions as F

    from nyctaxi.spark.transforms import numpy_round

    # values chosen around .xx5 boundaries where HALF_UP and numpy differ
    vals = [40.765, 40.775, -73.985, -73.995, 40.7449999, 40.745, 0.125, 2.675, -0.005, 40.0]
    vals += list(np.random.default_rng(0).uniform(40.5, 40.9, 2000))
    df = spark.createDataFrame([(float(v),) for v in vals], "x double")
    got = [r[0] for r in df.select(numpy_round(F.col("x"), 2)).collect()]
    assert got == [float(np.round(v, 2)) for v in vals]
    # and Spark's own round() would NOT match for at least one of them
    spark_round = [r[0] for r in df.select(F.round("x", 2)).collect()]
    assert spark_round != got


def test_zone_key_string_matches_pandas(spark):
    from pyspark.sql import functions as F

    from nyctaxi.spark.transforms import zone_key

    pts = [(40.765, -73.985), (40.7, -74.0), (41.0, -73.9), (40.75049, -73.99951)]
    df = spark.createDataFrame(pts, "lat double, lon double")
    got = [r[0] for r in df.select(zone_key(F.col("lat"), F.col("lon"))).collect()]
    s = pd.DataFrame(pts, columns=["lat", "lon"])
    expected = (s["lat"].round(2).astype(str) + "_" + s["lon"].round(2).astype(str)).tolist()
    assert got == expected


def test_temp_category_matches_pd_cut(spark):
    from pyspark.sql import functions as F

    from nyctaxi import definitions as D
    from nyctaxi.spark.transforms import temp_category

    temps = [-20.0, -10.0, -9.9, 5.0, 5.1, 15.0, 25.0, 40.0, 40.1, 80.0, None]
    df = spark.createDataFrame([(t,) for t in temps], "t double")
    got = [r[0] for r in df.select(temp_category(F.col("t"))).collect()]
    exp = pd.cut(pd.Series(temps, dtype="float64"), bins=list(D.TEMP_BINS), labels=False)
    exp = [int(v) if not np.isnan(v) else -1 for v in exp]
    assert got == exp


def test_pct_rank_matches_pandas_with_ties(spark):
    from nyctaxi.spark.transforms import add_congestion_label

    rows = [("z", 8, s) for s in [10.0, 10.0, 12.0, 15.0, 15.0, 15.0, 20.0]] + [("y", 9, s) for s in [5.0, 6.0, 7.0]]
    pdf = pd.DataFrame(rows, columns=["pickup_zone", "pickup_hour", "speed_kmph"])
    sdf = spark.createDataFrame(pdf)
    got = add_congestion_label(sdf).toPandas().sort_values(["pickup_zone", "speed_kmph"]).reset_index(drop=True)
    pdf["zone_hour"] = pdf["pickup_zone"] + "_" + pdf["pickup_hour"].astype(str)
    pdf["speed_rank"] = pdf.groupby("zone_hour")["speed_kmph"].transform(lambda s: s.rank(pct=True))
    pdf = pdf.sort_values(["pickup_zone", "speed_kmph"]).reset_index(drop=True)
    np.testing.assert_allclose(got["speed_rank"], pdf["speed_rank"])


def test_contiguous_row_number(spark):
    from nyctaxi.spark.ingest import add_contiguous_row_number

    df = spark.range(0, 1000, numPartitions=7).withColumnRenamed("id", "v")
    out = add_contiguous_row_number(df, "rn").toPandas().sort_values("v")
    assert out["rn"].tolist() == list(range(1000))


def test_malformed_timestamp_becomes_null_and_is_dropped(spark):
    from nyctaxi.spark.ingest import read_trips
    from nyctaxi.spark.transforms import CleaningReport, handle_nulls_and_duplicates

    raw = read_trips(spark, MALFORMED)
    assert raw.count() == 6
    assert raw.filter("pickup_datetime IS NULL").count() == 1
    rep = CleaningReport()
    clean = handle_nulls_and_duplicates(raw, "id", rep)
    assert clean.count() == 5
    assert rep.as_dicts()[0]["rows"] == 5


def test_dedupe_modes(spark):
    from nyctaxi.spark.ingest import read_trips
    from nyctaxi.spark.transforms import handle_nulls_and_duplicates

    raw = read_trips(spark, TRIPS)
    by_id = handle_nulls_and_duplicates(raw, "id")
    by_content = handle_nulls_and_duplicates(raw, "content")
    ids = {r.id for r in by_content.select("id").collect()}
    assert by_id.count() - by_content.count() == 1          # EDGE0011 duplicates EDGE0010
    assert "idEDGE0010" in ids and "idEDGE0011" not in ids  # first occurrence kept
    assert "idEDGE0012" in ids                               # different flag/time: not a duplicate


def test_spark_matches_pandas_record_for_record(spark, tmp_path):
    from nyctaxi.compare import compare_frames
    from nyctaxi.pandas_pipeline import build_feature_table, congestion_labels
    from nyctaxi.spark.pipeline import build_trips

    sdf = build_trips(spark, TRIPS, WEATHER, dedupe_mode="id").toPandas()
    pdf = congestion_labels(build_feature_table(TRIPS, WEATHER, keep_id=True)).rename(columns={"date": "pickup_date"})
    res = compare_frames(pdf, sdf)
    assert res["only_in_pandas"] == 0 and res["only_in_spark"] == 0
    assert res["matched_rows"] == len(pdf) > 1900
    # floats agree to ~1e-9 relative; everything else exactly
    bad = {c: v for c, v in res["columns"].items() if v["mismatches"] and v["type"] != "float"}
    assert not bad, bad
    for c, v in res["columns"].items():
        if v["type"] == "float":
            assert v["max_abs_diff"] < 1e-6, (c, v)
    assert res["columns_compared"] >= 33


def test_validate_and_aggregates(spark):
    from nyctaxi.spark import aggregates as A
    from nyctaxi.spark.pipeline import build_trips, validate_trips

    trips = build_trips(spark, TRIPS, WEATHER).cache()
    v = validate_trips(trips)
    n = v["rows"]
    assert v["missing_weather"] == 0
    zd = A.zone_demand(trips).toPandas()
    assert zd["trip_count"].sum() == n
    assert zd["demand_rank"].min() == 1
    hw = A.hour_of_week_demand(trips).toPandas()
    assert hw["trip_count"].sum() == n
    assert (hw["avg_trips_per_day"] > 0).all()
    zh = A.zone_hour_demand(trips).toPandas()
    assert zh["high_congestion_share"].between(0, 1).all()
    daily = A.daily_weather_demand(trips).toPandas()
    assert daily["trip_count"].sum() == n
