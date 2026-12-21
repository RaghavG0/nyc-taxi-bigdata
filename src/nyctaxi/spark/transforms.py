"""Spark cleaning and feature engineering.

Every rule mirrors ``nyctaxi.pandas_pipeline.pipeline`` (the notebook code) and
reads its thresholds from ``nyctaxi.definitions``. Places where Spark and
Pandas semantics differ are handled explicitly and commented:

* weekday numbering: Spark ``weekday()`` is Mon=0..Sun=6, same as Pandas ``dt.dayofweek``.
* rounding: ``Series.round(2)`` in NumPy is ``rint(x * 100) / 100`` (round half
  to even on the binary value). Spark ``round()`` is HALF_UP on the decimal
  expansion, which gives different zones for some coordinates, so the zone key
  uses ``rint(x * 100) / 100`` too.
* ``rank(pct=True)``: Pandas averages tied ranks and divides by the group size;
  Spark ``percent_rank`` uses ``(min_rank - 1) / (n - 1)``. The congestion label
  is rebuilt with the Pandas definition.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from pyspark.sql import Column, DataFrame, Window
from pyspark.sql import functions as F

from nyctaxi import definitions as D

log = logging.getLogger(__name__)

REQUIRED_NON_NULL = [
    "id",
    "vendor_id",
    "pickup_datetime",
    "dropoff_datetime",
    "passenger_count",
    "pickup_longitude",
    "pickup_latitude",
    "dropoff_longitude",
    "dropoff_latitude",
    "trip_duration",
]


@dataclass
class CleaningReport:
    """Row counts after each step (only filled when ``collect_stats=True``)."""

    steps: list[tuple[str, int]] = field(default_factory=list)

    def add(self, name: str, df: DataFrame | None, count: int | None = None) -> None:
        n = count if count is not None else df.count()
        self.steps.append((name, n))
        log.info("%-38s %10d rows", name, n)

    def as_dicts(self) -> list[dict]:
        out, prev = [], None
        for name, n in self.steps:
            out.append({"step": name, "rows": n, "removed": None if prev is None else prev - n})
            prev = n
        return out


# ---------------------------------------------------------------------------
# column helpers (pure expressions; unit-tested in tests/test_spark_transforms.py)
# ---------------------------------------------------------------------------
def haversine_km(lat1: Column, lon1: Column, lat2: Column, lon2: Column) -> Column:
    r = F.lit(D.EARTH_RADIUS_KM)
    lat1, lon1, lat2, lon2 = (F.radians(c) for c in (lat1, lon1, lat2, lon2))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = F.pow(F.sin(dlat / 2), 2) + F.cos(lat1) * F.cos(lat2) * F.pow(F.sin(dlon / 2), 2)
    return F.lit(2) * r * F.asin(F.sqrt(a))


def numpy_round(c: Column, decimals: int) -> Column:
    """Same result as ``numpy.round(x, decimals)`` for float64 (rint(x*10^d)/10^d)."""
    scale = float(10**decimals)
    return F.rint(c * F.lit(scale)) / F.lit(scale)


def zone_key(lat: Column, lon: Column) -> Column:
    """``pickup_zone`` exactly as the notebook builds it: "<lat2>_<lon2>"."""
    return F.concat(
        numpy_round(lat, D.ZONE_DECIMALS).cast("string"),
        F.lit("_"),
        numpy_round(lon, D.ZONE_DECIMALS).cast("string"),
    )


def is_peak_hour(hour: Column) -> Column:
    (a1, b1), (a2, b2) = D.PEAK_HOUR_RANGES
    return F.when(hour.between(a1, b1) | hour.between(a2, b2), 1).otherwise(0)


def temp_category(temp: Column) -> Column:
    """``pd.cut(temp, bins=TEMP_BINS).cat.codes``: (a, b] intervals, else -1."""
    b = D.TEMP_BINS
    expr = None
    for code in range(len(b) - 1):
        cond = (temp > b[code]) & (temp <= b[code + 1])
        expr = F.when(cond, code) if expr is None else expr.when(cond, code)
    return expr.otherwise(-1)


# ---------------------------------------------------------------------------
# pipeline stages
# ---------------------------------------------------------------------------
def handle_nulls_and_duplicates(
    df: DataFrame, dedupe_mode: str = "content", report: CleaningReport | None = None
) -> DataFrame:
    """Null handling and duplicate removal (new; the raw file has no nulls).

    * rows with a null in any required column (including timestamps that failed
      to parse) are dropped and counted;
    * ``dedupe_mode="id"`` keeps one row per ``id`` (what the notebook checked);
      ``dedupe_mode="content"`` also removes rows that are identical apart from
      ``id``. The first occurrence in file order is kept, so the result is
      deterministic.
    """
    df = df.dropna(subset=REQUIRED_NON_NULL)
    if report is not None:
        report.add("after null-value removal", df)

    order_col = "source_row" if "source_row" in df.columns else "id"
    key = ["id"] if dedupe_mode == "id" else [c for c in df.columns if c not in ("id", "source_row")]
    w = Window.partitionBy(*key).orderBy(F.col(order_col))
    df = df.withColumn("_rn", F.row_number().over(w)).filter(F.col("_rn") == 1).drop("_rn")
    if report is not None:
        report.add(f"after duplicate removal ({dedupe_mode})", df)
    return df


def apply_original_filters(df: DataFrame, report: CleaningReport | None = None) -> DataFrame:
    """Invalid-record filters from notebook cell 4 (duration, passengers, bounding box)."""
    df = df.filter(
        (F.col("trip_duration") > D.TRIP_DURATION_MIN_EXCLUSIVE)
        & (F.col("trip_duration") < D.TRIP_DURATION_MAX_EXCLUSIVE)
    )
    if report is not None:
        report.add("after trip_duration in (0, 7200)", df)
    df = df.filter(
        (F.col("passenger_count") > D.PASSENGER_MIN_EXCLUSIVE)
        & (F.col("passenger_count") <= D.PASSENGER_MAX_INCLUSIVE)
    )
    if report is not None:
        report.add("after passenger_count in (0, 6]", df)
    lon_lo, lon_hi = D.LONGITUDE_RANGE
    lat_lo, lat_hi = D.LATITUDE_RANGE
    df = df.filter(
        F.col("pickup_longitude").between(lon_lo, lon_hi)
        & F.col("pickup_latitude").between(lat_lo, lat_hi)
        & F.col("dropoff_longitude").between(lon_lo, lon_hi)
        & F.col("dropoff_latitude").between(lat_lo, lat_hi)
    )
    if report is not None:
        report.add("after NYC bounding box", df)
    return df


def add_trip_features(df: DataFrame, report: CleaningReport | None = None) -> DataFrame:
    """Temporal and spatial features from notebook cell 4, plus the speed outlier filter."""
    df = (
        df.drop("store_and_fwd_flag")
        .withColumn("pickup_hour", F.hour("pickup_datetime"))
        .withColumn("pickup_day", F.weekday("pickup_datetime"))  # Mon=0 .. Sun=6
        .withColumn("pickup_month", F.month("pickup_datetime"))
        .withColumn(
            "day_type", F.when(F.col("pickup_day") < D.WEEKEND_FIRST_DAY, "weekday").otherwise("weekend")
        )
        .withColumn(
            "distance_km",
            haversine_km(
                F.col("pickup_latitude"),
                F.col("pickup_longitude"),
                F.col("dropoff_latitude"),
                F.col("dropoff_longitude"),
            ),
        )
        # trip_duration > 0 is already guaranteed by apply_original_filters;
        # the guard keeps the expression safe if this stage is reused alone.
        .withColumn(
            "speed_kmph",
            F.when(F.col("trip_duration") > 0, F.col("distance_km") / (F.col("trip_duration") / F.lit(3600.0))),
        )
    )
    df = df.filter((F.col("speed_kmph") > D.SPEED_MIN_EXCLUSIVE) & (F.col("speed_kmph") < D.SPEED_MAX_EXCLUSIVE))
    if report is not None:
        report.add("after speed_kmph in (1, 100)", df)

    df = (
        df.withColumn("is_peak_hour", is_peak_hour(F.col("pickup_hour")))
        .withColumn("pickup_zone", zone_key(F.col("pickup_latitude"), F.col("pickup_longitude")))
        .withColumn(
            "direction",
            F.atan2(
                F.col("dropoff_latitude") - F.col("pickup_latitude"),
                F.col("dropoff_longitude") - F.col("pickup_longitude"),
            ),
        )
        .withColumn("pickup_date", F.to_date("pickup_datetime"))
    )
    # pickup_hour_count: trips per hour-of-day over the whole cleaned table
    # (notebook: df.groupby('pickup_hour')['pickup_hour'].transform('count')).
    # 24-row aggregate + broadcast join instead of a window over all rows.
    hour_counts = df.groupBy("pickup_hour").agg(F.count(F.lit(1)).alias("pickup_hour_count"))
    df = df.join(F.broadcast(hour_counts), "pickup_hour", "left")
    return df


def add_weather_features(df: DataFrame, weather: DataFrame) -> DataFrame:
    """Notebook cell 6: left-join daily weather on pickup date and derive features."""
    w = weather.withColumnRenamed("date", "pickup_date")
    df = df.join(F.broadcast(w), "pickup_date", "left")
    df = (
        df.withColumn("is_rain", (F.col("precipitation") > D.IS_RAIN_THRESHOLD).cast("int"))
        .withColumn("heavy_rain", (F.col("precipitation") > D.HEAVY_RAIN_THRESHOLD).cast("int"))
        .withColumn("temp_category", temp_category(F.col("temperature")))
    )
    # Pandas: comparisons with NaN are False -> 0; Spark gives null -> make it 0.
    df = df.fillna(0, subset=["is_rain", "heavy_rain"])
    # temp_deviation = temperature - trip-weighted mean temperature (global mean, as in the notebook)
    mean_temp = df.agg(F.avg("temperature").alias("_mean_temp"))
    df = (
        df.crossJoin(F.broadcast(mean_temp))
        .withColumn("temp_deviation", F.col("temperature") - F.col("_mean_temp"))
        .drop("_mean_temp")
        .withColumn("weather_impact", F.col("is_rain") * F.col("is_peak_hour"))
    )
    return df


def add_congestion_label(df: DataFrame) -> DataFrame:
    """Task 3 label (notebook cell 14) with Pandas ``rank(pct=True)`` semantics.

    pct_rank = average_rank / group_size, where tied speeds share the mean of
    their 1-based positions. Requires shuffles by zone_hour; kept as a separate
    stage so it can be skipped when not needed.
    """
    df = df.withColumn("zone_hour", F.concat_ws("_", F.col("pickup_zone"), F.col("pickup_hour").cast("string")))
    w_order = Window.partitionBy("zone_hour").orderBy("speed_kmph")
    w_group = Window.partitionBy("zone_hour")
    w_ties = Window.partitionBy("zone_hour", "speed_kmph")
    df = (
        df.withColumn("_min_rank", F.rank().over(w_order))
        .withColumn("_n", F.count(F.lit(1)).over(w_group))
        .withColumn("_ties", F.count(F.lit(1)).over(w_ties))
        .withColumn("speed_rank", (F.col("_min_rank") + (F.col("_ties") - 1) / 2.0) / F.col("_n"))
        .withColumn(
            "congestion_level",
            F.when(F.col("speed_rank") <= D.CONGESTION_HIGH_MAX_RANK, "High")
            .when(F.col("speed_rank") <= D.CONGESTION_MEDIUM_MAX_RANK, "Medium")
            .otherwise("Low"),
        )
        .drop("_min_rank", "_n", "_ties")
    )
    return df
