"""End-to-end Spark processing: raw CSV -> cleaned, feature-rich Parquet + aggregates.

Run:  python -m nyctaxi.spark.pipeline            (see --help)
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from nyctaxi import definitions as D
from nyctaxi.config import Settings, load_settings, setup_logging
from nyctaxi.spark import aggregates as A
from nyctaxi.spark.ingest import read_trips, read_weather
from nyctaxi.spark.session import get_spark
from nyctaxi.spark.transforms import (
    CleaningReport,
    add_congestion_label,
    add_trip_features,
    add_weather_features,
    apply_original_filters,
    handle_nulls_and_duplicates,
)

log = logging.getLogger(__name__)

# Column order of the processed trip table (= BigQuery `trips` schema order).
TRIPS_OUTPUT_COLUMNS = [
    "id",
    "source_row",
    "pickup_date",
    "vendor_id",
    "pickup_datetime",
    "dropoff_datetime",
    "passenger_count",
    "pickup_longitude",
    "pickup_latitude",
    "dropoff_longitude",
    "dropoff_latitude",
    "trip_duration",
    "pickup_hour",
    "pickup_day",
    "pickup_month",
    "day_type",
    "distance_km",
    "speed_kmph",
    "is_peak_hour",
    "pickup_zone",
    "pickup_hour_count",
    "direction",
    "max_temperature",
    "min_temperature",
    "temperature",
    "precipitation",
    "snow_fall",
    "snow_depth",
    "is_rain",
    "heavy_rain",
    "temp_category",
    "temp_deviation",
    "weather_impact",
    "speed_rank",
    "congestion_level",
]


def build_trips(
    spark: SparkSession,
    trips_csv: str,
    weather_csv: str,
    dedupe_mode: str = "content",
    with_congestion: bool = True,
    report: CleaningReport | None = None,
) -> DataFrame:
    raw = read_trips(spark, trips_csv)
    if report is not None:
        report.add("raw rows", raw)
    df = handle_nulls_and_duplicates(raw, dedupe_mode, report)
    df = apply_original_filters(df, report)
    df = add_trip_features(df, report)
    df = add_weather_features(df, read_weather(spark, weather_csv))
    if with_congestion:
        df = add_congestion_label(df)
        cols = TRIPS_OUTPUT_COLUMNS
    else:
        cols = [c for c in TRIPS_OUTPUT_COLUMNS if c not in ("speed_rank", "congestion_level")]
    return df.select(*cols)


def validate_trips(df: DataFrame) -> dict:
    """Cheap post-conditions on the processed table (raises on violation)."""
    row = df.agg(
        F.count(F.lit(1)).alias("rows"),
        F.countDistinct("id").alias("distinct_ids"),
        F.min("trip_duration").alias("min_dur"),
        F.max("trip_duration").alias("max_dur"),
        F.min("speed_kmph").alias("min_speed"),
        F.max("speed_kmph").alias("max_speed"),
        F.sum(F.col("temperature").isNull().cast("int")).alias("missing_weather"),
        F.min("pickup_date").alias("min_date"),
        F.max("pickup_date").alias("max_date"),
        F.countDistinct("pickup_zone").alias("zones"),
    ).first().asDict()
    problems = []
    if row["rows"] != row["distinct_ids"]:
        problems.append("duplicate ids in output")
    if not (D.TRIP_DURATION_MIN_EXCLUSIVE < row["min_dur"] and row["max_dur"] < D.TRIP_DURATION_MAX_EXCLUSIVE):
        problems.append("trip_duration outside (0, 7200)")
    if not (D.SPEED_MIN_EXCLUSIVE < row["min_speed"] and row["max_speed"] < D.SPEED_MAX_EXCLUSIVE):
        problems.append("speed outside (1, 100)")
    if problems:
        raise ValueError("; ".join(problems))
    row["min_date"], row["max_date"] = str(row["min_date"]), str(row["max_date"])
    return row


def write_outputs(trips: DataFrame, out_dir: str, files_per_table: int = 8) -> dict[str, str]:
    """Write the trip fact table and the aggregate tables as Parquet.

    The trip table is range-partitioned and sorted by pickup timestamp, so each
    file and row group covers a contiguous time range. Parquet min/max
    statistics then let Spark (and BigQuery external tables) skip files for
    date-filtered queries, without producing ~180 tiny per-day directories.
    """
    out = Path(out_dir)
    paths = {}
    p = str(out / "trips")
    (
        trips.repartitionByRange(files_per_table, "pickup_datetime")
        .sortWithinPartitions("pickup_datetime")
        .write.mode("overwrite")
        .parquet(p)
    )
    paths["trips"] = p
    for name, fn in A.ALL_AGGREGATES.items():
        p = str(out / "aggregates" / name)
        fn(trips).coalesce(1).write.mode("overwrite").parquet(p)
        paths[name] = p
    return paths


def run(settings: Settings, with_congestion: bool = True, collect_stats: bool = True) -> dict:
    spark = get_spark(settings.spark)
    t0 = time.perf_counter()
    report = CleaningReport() if collect_stats else None
    trips = build_trips(
        spark, settings.trips_csv, settings.weather_csv, settings.dedupe_mode, with_congestion, report
    ).cache()
    validation = validate_trips(trips)
    paths = write_outputs(trips, settings.processed_dir)
    elapsed = time.perf_counter() - t0
    summary = {
        "spark_version": spark.version,
        "dedupe_mode": settings.dedupe_mode,
        "cleaning_steps": report.as_dicts() if report else None,
        "validation": validation,
        "outputs": paths,
        "elapsed_s": round(elapsed, 2),
    }
    Path(settings.results_dir).mkdir(parents=True, exist_ok=True)
    out_json = Path(settings.results_dir) / f"spark_pipeline_summary_{settings.dedupe_mode}.json"
    out_json.write_text(json.dumps(summary, indent=2, default=str))
    log.info("pipeline finished in %.1fs, summary -> %s", elapsed, out_json)
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Run the PySpark processing pipeline (no cloud access needed).")
    ap.add_argument("--config", help="YAML config (default configs/pipeline.yaml)")
    ap.add_argument("--trips-csv")
    ap.add_argument("--weather-csv")
    ap.add_argument("--out", help="processed output directory")
    ap.add_argument("--dedupe-mode", choices=["content", "id"])
    ap.add_argument("--no-congestion", action="store_true", help="skip the zone-hour congestion label")
    ap.add_argument("--no-stats", action="store_true", help="skip per-step row counts (faster)")
    args = ap.parse_args(argv)
    setup_logging()
    s = load_settings(args.config)
    if args.trips_csv:
        s.trips_csv = args.trips_csv
    if args.weather_csv:
        s.weather_csv = args.weather_csv
    if args.out:
        s.processed_dir = args.out
    if args.dedupe_mode:
        s.dedupe_mode = args.dedupe_mode
    for p in (s.trips_csv, s.weather_csv):
        if not Path(p).exists():
            raise SystemExit(f"input not found: {p}. Run scripts/download_data.sh first.")
    summary = run(s, with_congestion=not args.no_congestion, collect_stats=not args.no_stats)
    print(json.dumps({k: summary[k] for k in ("cleaning_steps", "validation", "elapsed_s")}, indent=2, default=str))


if __name__ == "__main__":
    main()
