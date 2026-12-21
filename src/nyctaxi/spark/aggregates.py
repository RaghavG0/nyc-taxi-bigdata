"""Demand, zone-level and time-level aggregations on the processed trip table."""

from __future__ import annotations

from pyspark.sql import DataFrame
from pyspark.sql import functions as F


def _trip_stats() -> list:
    return [
        F.count(F.lit(1)).alias("trip_count"),
        F.avg("trip_duration").alias("avg_trip_duration_s"),
        F.percentile_approx("trip_duration", 0.5, 10000).alias("median_trip_duration_s"),
        F.avg("distance_km").alias("avg_distance_km"),
        F.avg("speed_kmph").alias("avg_speed_kmph"),
    ]


def zone_demand(trips: DataFrame) -> DataFrame:
    """One row per pickup_zone. Matches the Task 2 input (zone centroid + trip_count)
    and adds duration/speed statistics and the share of High-congestion trips."""
    aggs = _trip_stats() + [
        F.avg("pickup_latitude").alias("pickup_latitude"),
        F.avg("pickup_longitude").alias("pickup_longitude"),
    ]
    if "congestion_level" in trips.columns:
        aggs.append(F.avg((F.col("congestion_level") == "High").cast("double")).alias("high_congestion_share"))
    return trips.groupBy("pickup_zone").agg(*aggs).withColumn(
        "demand_rank", F.dense_rank().over(_rank_window())
    )


def _rank_window():
    from pyspark.sql import Window

    return Window.orderBy(F.col("trip_count").desc())


def hourly_demand(trips: DataFrame) -> DataFrame:
    """Trips per calendar date and hour (time-series of demand)."""
    return trips.groupBy("pickup_date", "pickup_hour").agg(*_trip_stats())


def hour_of_week_demand(trips: DataFrame) -> DataFrame:
    """Demand profile by day of week x hour of day (weekday vs weekend patterns)."""
    return trips.groupBy("pickup_day", "day_type", "pickup_hour").agg(
        *_trip_stats(), F.countDistinct("pickup_date").alias("n_days")
    ).withColumn("avg_trips_per_day", F.col("trip_count") / F.col("n_days"))


def zone_hour_demand(trips: DataFrame) -> DataFrame:
    """Zone x hour-of-day: the bucket the original congestion label is defined on."""
    aggs = _trip_stats()
    if "congestion_level" in trips.columns:
        aggs.append(F.avg((F.col("congestion_level") == "High").cast("double")).alias("high_congestion_share"))
    return trips.groupBy("pickup_zone", "pickup_hour").agg(*aggs)


def daily_weather_demand(trips: DataFrame) -> DataFrame:
    """Daily demand joined with the weather already on each trip."""
    return trips.groupBy("pickup_date").agg(
        *_trip_stats(),
        F.first("temperature").alias("temperature"),
        F.first("precipitation").alias("precipitation"),
        F.first("snow_fall").alias("snow_fall"),
        F.first("is_rain").alias("is_rain"),
    )


ALL_AGGREGATES = {
    "zone_demand": zone_demand,
    "hourly_demand": hourly_demand,
    "hour_of_week_demand": hour_of_week_demand,
    "zone_hour_demand": zone_hour_demand,
    "daily_weather_demand": daily_weather_demand,
}
