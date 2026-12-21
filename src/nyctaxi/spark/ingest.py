"""Ingestion: explicit schemas for the raw trip and weather CSV files."""

from __future__ import annotations

import logging

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql import types as T

from nyctaxi import definitions as D

log = logging.getLogger(__name__)

# Timestamps are read as strings and parsed explicitly, so a malformed value
# becomes a countable null instead of silently shifting or failing the read.
RAW_TRIP_SCHEMA = T.StructType(
    [
        T.StructField("id", T.StringType(), True),
        T.StructField("vendor_id", T.IntegerType(), True),
        T.StructField("pickup_datetime", T.StringType(), True),
        T.StructField("dropoff_datetime", T.StringType(), True),
        T.StructField("passenger_count", T.IntegerType(), True),
        T.StructField("pickup_longitude", T.DoubleType(), True),
        T.StructField("pickup_latitude", T.DoubleType(), True),
        T.StructField("dropoff_longitude", T.DoubleType(), True),
        T.StructField("dropoff_latitude", T.DoubleType(), True),
        T.StructField("store_and_fwd_flag", T.StringType(), True),
        T.StructField("trip_duration", T.IntegerType(), True),
    ]
)

RAW_WEATHER_SCHEMA = T.StructType(
    [
        T.StructField("date", T.StringType(), True),
        T.StructField("maximum temperature", T.DoubleType(), True),
        T.StructField("minimum temperature", T.DoubleType(), True),
        T.StructField("average temperature", T.DoubleType(), True),
        # may contain "T" (trace) -> read as string, coerced like pd.to_numeric(errors="coerce")
        T.StructField("precipitation", T.StringType(), True),
        T.StructField("snow fall", T.StringType(), True),
        T.StructField("snow depth", T.StringType(), True),
    ]
)


def read_trips(spark: SparkSession, path: str, with_row_number: bool = True) -> DataFrame:
    """Read the raw trip CSV with an explicit schema and typed timestamps.

    ``source_row`` (0-based position in the file) is added so that the Spark
    output can be put back in the original file order. The original notebook's
    ``train_test_split`` depends on row order, so this is what makes the ML
    experiment reproducible from Spark output.
    """
    df = (
        spark.read.option("header", True)
        .option("mode", "PERMISSIVE")
        .schema(RAW_TRIP_SCHEMA)
        .csv(path)
    )
    if with_row_number:
        df = add_contiguous_row_number(df, "source_row")
    df = df.withColumn(
        "pickup_datetime", F.try_to_timestamp(F.col("pickup_datetime"), F.lit(D.TIMESTAMP_FORMAT))
    ).withColumn("dropoff_datetime", F.try_to_timestamp(F.col("dropoff_datetime"), F.lit(D.TIMESTAMP_FORMAT)))
    return df


def add_contiguous_row_number(df: DataFrame, name: str) -> DataFrame:
    """Add a 0..n-1 row number that follows file order, without a global sort.

    ``monotonically_increasing_id`` is ordered but not contiguous: it encodes
    ``partition_id << 33 | row_in_partition``. One small aggregation gives the
    row count of every input partition; their running sum is the offset of each
    partition, which turns the id into an exact file position. Everything stays
    in the JVM (no Python round trip) and needs no single-partition window.
    """
    tmp = df.withColumn("_mid", F.monotonically_increasing_id()).withColumn("_pid", F.spark_partition_id())
    tmp = tmp.cache()  # the id must not be recomputed differently between the two uses
    counts = sorted(tmp.groupBy("_pid").count().collect(), key=lambda r: r["_pid"])
    offsets, running = [], 0
    for r in counts:
        offsets.append((r["_pid"], running))
        running += r["count"]
    spark = df.sparkSession
    off_df = spark.createDataFrame(offsets, "_pid INT, _offset LONG")
    out = tmp.join(F.broadcast(off_df), "_pid").withColumn(
        name, F.col("_offset") + (F.col("_mid") - F.shiftleft(F.col("_pid").cast("long"), 33))
    )
    return out.drop("_mid", "_pid", "_offset")


def read_weather(spark: SparkSession, path: str) -> DataFrame:
    """Spark port of notebook cell 6 weather cleaning.

    * ``date`` is ``d-m-YYYY`` (the notebook uses ``dayfirst=True``).
    * precipitation / snow fall / snow depth: non-numeric ("T") -> 0.
    * ``average temperature`` is renamed ``temperature``; columns with spaces
      get BigQuery-safe names (see ``definitions.WEATHER_COLUMN_RENAMES``).
    """
    w = spark.read.option("header", True).schema(RAW_WEATHER_SCHEMA).csv(path)
    w = w.withColumn("date", F.to_date(F.col("date"), "d-M-yyyy"))
    for c in D.WEATHER_NUMERIC_COERCE:
        w = w.withColumn(c, F.coalesce(F.col(c).try_cast("double"), F.lit(0.0)))
    w = w.withColumnRenamed("average temperature", "temperature")
    for old, new in D.WEATHER_COLUMN_RENAMES.items():
        w = w.withColumnRenamed(old, new)
    bad = w.filter(F.col("date").isNull()).limit(1).count()
    if bad:
        raise ValueError(f"weather file {path} has unparseable dates")
    return w
