"""The benchmark workload, implemented once per engine with identical semantics.

Stages (each one fully materialised before the timer stops):

1. ``load``      CSV -> in-memory table. Pandas: ``read_csv``. Spark: explicit
                 schema read + ``cache().count()`` (Spark is lazy; without the
                 action nothing would be read).
2. ``clean``     null removal, content de-duplication, original invalid-record filters.
3. ``features``  original trip features + speed filter + weather join + weather features.
4. ``window``    zone-hour percentile rank of speed (the Task 3 label rule).
                 Pandas uses the vectorised ``groupby().rank(pct=True)``, which
                 gives the same result as the notebook's ``transform(lambda ...)``
                 but is the fair, idiomatic Pandas implementation.
5. ``aggregate`` five demand aggregates (zone, date-hour, zone-hour, day-of-week x hour,
                 daily), each collected to the driver.
6. ``write``     feature table -> Parquet (snappy).

Both engines call the same feature code used by the real pipelines
(``nyctaxi.pandas_pipeline`` / ``nyctaxi.spark.transforms``), so the benchmark
measures the actual project code, not a toy.
"""

from __future__ import annotations

import time
from collections import OrderedDict

STAGES = ["load", "clean", "features", "window", "aggregate", "write"]


class Timer:
    def __init__(self):
        self.times: "OrderedDict[str, float]" = OrderedDict()

    def run(self, name, fn, *args, **kwargs):
        t0 = time.perf_counter()
        out = fn(*args, **kwargs)
        self.times[name] = time.perf_counter() - t0
        return out


# ---------------------------------------------------------------------------
# Pandas
# ---------------------------------------------------------------------------
def pandas_workload(trips_csv: str, weather_csv: str, out_path: str) -> tuple[dict, int]:
    import pandas as pd

    from nyctaxi.pandas_pipeline import pipeline as P

    t = Timer()
    df = t.run("load", pd.read_csv, trips_csv)

    def clean(df):
        df = df.dropna(subset=[c for c in df.columns if c != "store_and_fwd_flag"])
        df = df.drop_duplicates(subset=[c for c in df.columns if c != "id"], keep="first")
        # original filters + features live together in clean_and_engineer; the
        # filters are re-applied here alone so the stage split matches Spark.
        df = df[(df["trip_duration"] > 0) & (df["trip_duration"] < 7200)]
        df = df[(df["passenger_count"] > 0) & (df["passenger_count"] <= 6)]
        df = df[
            df["pickup_longitude"].between(-80, -70)
            & df["pickup_latitude"].between(35, 45)
            & df["dropoff_longitude"].between(-80, -70)
            & df["dropoff_latitude"].between(35, 45)
        ]
        return df

    df = t.run("clean", clean, df)

    def features(df):
        out = P.clean_and_engineer(df)  # filters again (no-op) + all trip features
        return P.add_weather_features(out, P.load_weather(weather_csv))

    df = t.run("features", features, df)

    def window(df):
        df["zone_hour"] = df["pickup_zone"] + "_" + df["pickup_hour"].astype(str)
        df["speed_rank"] = df.groupby("zone_hour")["speed_kmph"].rank(pct=True)
        return df

    df = t.run("window", window, df)

    def aggregate(df):
        res = [
            df.groupby("pickup_zone").agg(
                trips=("trip_duration", "size"),
                avg_dur=("trip_duration", "mean"),
                lat=("pickup_latitude", "mean"),
                lon=("pickup_longitude", "mean"),
                speed=("speed_kmph", "mean"),
            ),
            df.groupby(["date", "pickup_hour"]).agg(trips=("trip_duration", "size"), avg_dur=("trip_duration", "mean")),
            df.groupby(["pickup_zone", "pickup_hour"]).agg(
                trips=("trip_duration", "size"), avg_dur=("trip_duration", "mean"), speed=("speed_kmph", "mean")
            ),
            df.groupby(["pickup_day", "day_type", "pickup_hour"]).agg(
                trips=("trip_duration", "size"), days=("date", "nunique")
            ),
            df.groupby("date").agg(trips=("trip_duration", "size"), temp=("temperature", "first")),
        ]
        return sum(len(r) for r in res)

    t.run("aggregate", aggregate, df)
    t.run("write", lambda d: d.to_parquet(out_path, index=False, compression="snappy"), df)
    return dict(t.times), len(df)


# ---------------------------------------------------------------------------
# Spark
# ---------------------------------------------------------------------------
def spark_workload(spark, trips_csv: str, weather_csv: str, out_path: str) -> tuple[dict, int]:
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    from nyctaxi.spark import transforms as T
    from nyctaxi.spark.ingest import read_trips, read_weather

    t = Timer()
    state = {}

    def materialise(df):
        df = df.cache()
        n = df.count()
        if "prev" in state:
            state["prev"].unpersist()
        state["prev"] = df
        return df, n

    df, _ = t.run("load", lambda: materialise(read_trips(spark, trips_csv, with_row_number=False)))

    def clean(df):
        df = T.handle_nulls_and_duplicates(df, "content")
        return materialise(T.apply_original_filters(df))

    df, _ = t.run("clean", clean, df)

    def features(df):
        df = T.add_trip_features(df)
        df = T.add_weather_features(df, read_weather(spark, weather_csv))
        return materialise(df)

    df, _ = t.run("features", features, df)

    def window(df):
        df = df.withColumn("zone_hour", F.concat_ws("_", "pickup_zone", F.col("pickup_hour").cast("string")))
        w_order = Window.partitionBy("zone_hour").orderBy("speed_kmph")
        df = (
            df.withColumn("_min_rank", F.rank().over(w_order))
            .withColumn("_n", F.count(F.lit(1)).over(Window.partitionBy("zone_hour")))
            .withColumn("_ties", F.count(F.lit(1)).over(Window.partitionBy("zone_hour", "speed_kmph")))
            .withColumn("speed_rank", (F.col("_min_rank") + (F.col("_ties") - 1) / 2.0) / F.col("_n"))
            .drop("_min_rank", "_n", "_ties")
        )
        return materialise(df)

    df, n = t.run("window", window, df)

    def aggregate(df):
        # Same five aggregations as the Pandas stage (not nyctaxi.spark.aggregates,
        # which also computes approximate medians and ranks).
        cnt, avg = F.count(F.lit(1)).alias("trips"), F.avg("trip_duration").alias("avg_dur")
        queries = [
            df.groupBy("pickup_zone").agg(
                cnt, avg, F.avg("pickup_latitude"), F.avg("pickup_longitude"), F.avg("speed_kmph")
            ),
            df.groupBy("pickup_date", "pickup_hour").agg(cnt, avg),
            df.groupBy("pickup_zone", "pickup_hour").agg(cnt, avg, F.avg("speed_kmph")),
            df.groupBy("pickup_day", "day_type", "pickup_hour").agg(cnt, F.countDistinct("pickup_date")),
            df.groupBy("pickup_date").agg(cnt, F.first("temperature")),
        ]
        return sum(len(q.collect()) for q in queries)

    t.run("aggregate", aggregate, df)
    t.run("write", lambda d: d.write.mode("overwrite").parquet(out_path), df)
    return dict(t.times), n
