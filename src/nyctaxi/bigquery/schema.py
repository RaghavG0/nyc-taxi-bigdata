"""Warehouse table design.

``trips`` (fact table, one row per cleaned trip)
    * partitioned by ``pickup_date`` (DAY): every analytical query in ``sql/``
      is bounded by date or reads one month, and 182 daily partitions are far
      below BigQuery's 4,000-partition limit.
    * clustered by ``pickup_zone, pickup_hour, day_type``: the zone is the main
      filter/grouping key of the demand, duration and congestion queries
      (730 distinct values), followed by the hour and the weekday/weekend split.

Aggregate tables from Spark (``zone_demand`` etc.) are small (<100k rows), so
they are loaded unpartitioned.

Timestamps are ``DATETIME`` (civil time, no zone) because the source records
NYC wall-clock time with no zone; storing them as ``TIMESTAMP`` would imply UTC.
"""

from __future__ import annotations

TRIPS_FIELDS = [
    # (name, type, mode, description)
    ("id", "STRING", "NULLABLE", "Trip id from the source file"),
    ("source_row", "INT64", "NULLABLE", "0-based row position in the source CSV (lineage)"),
    ("pickup_date", "DATE", "NULLABLE", "Partitioning column: DATE(pickup_datetime)"),
    ("vendor_id", "INT64", "NULLABLE", "Taxi vendor (1 or 2)"),
    ("pickup_datetime", "DATETIME", "NULLABLE", "Pickup local time"),
    ("dropoff_datetime", "DATETIME", "NULLABLE", "Drop-off local time"),
    ("passenger_count", "INT64", "NULLABLE", "Passengers (1-6 after cleaning)"),
    ("pickup_longitude", "FLOAT64", "NULLABLE", ""),
    ("pickup_latitude", "FLOAT64", "NULLABLE", ""),
    ("dropoff_longitude", "FLOAT64", "NULLABLE", ""),
    ("dropoff_latitude", "FLOAT64", "NULLABLE", ""),
    ("trip_duration", "INT64", "NULLABLE", "Seconds; Task 1 target"),
    ("pickup_hour", "INT64", "NULLABLE", "0-23"),
    ("pickup_day", "INT64", "NULLABLE", "Day of week, Monday=0"),
    ("pickup_month", "INT64", "NULLABLE", "1-6"),
    ("day_type", "STRING", "NULLABLE", "weekday | weekend"),
    ("distance_km", "FLOAT64", "NULLABLE", "Haversine pickup->dropoff"),
    ("speed_kmph", "FLOAT64", "NULLABLE", "distance_km / hours (derived from the target: not a Task 1 feature)"),
    ("is_peak_hour", "INT64", "NULLABLE", "1 for hours 7-10 and 17-20"),
    ("pickup_zone", "STRING", "NULLABLE", "round(lat,2)_round(lon,2) grid cell"),
    ("pickup_hour_count", "INT64", "NULLABLE", "Trips in the dataset with the same pickup hour-of-day"),
    ("direction", "FLOAT64", "NULLABLE", "atan2(dlat, dlon), radians"),
    ("max_temperature", "FLOAT64", "NULLABLE", "Central Park daily max, F"),
    ("min_temperature", "FLOAT64", "NULLABLE", "Central Park daily min, F"),
    ("temperature", "FLOAT64", "NULLABLE", "Central Park daily average, F"),
    ("precipitation", "FLOAT64", "NULLABLE", "Inches, trace=0"),
    ("snow_fall", "FLOAT64", "NULLABLE", "Inches, trace=0"),
    ("snow_depth", "FLOAT64", "NULLABLE", "Inches, trace=0"),
    ("is_rain", "INT64", "NULLABLE", "precipitation > 0"),
    ("heavy_rain", "INT64", "NULLABLE", "precipitation > 5 (original threshold)"),
    ("temp_category", "INT64", "NULLABLE", "Original pd.cut code, -1 = outside bins"),
    ("temp_deviation", "FLOAT64", "NULLABLE", "temperature - mean trip temperature"),
    ("weather_impact", "INT64", "NULLABLE", "is_rain * is_peak_hour"),
    ("speed_rank", "FLOAT64", "NULLABLE", "Percentile rank of speed within zone-hour (Task 3)"),
    ("congestion_level", "STRING", "NULLABLE", "High/Medium/Low (Task 3 label definition)"),
]

TRIPS_PARTITION_FIELD = "pickup_date"
TRIPS_CLUSTERING = ["pickup_zone", "pickup_hour", "day_type"]
# Layout without partitions (BigQuery sandbox): the date becomes the first clustering
# column so date filters can still skip storage blocks.
TRIPS_CLUSTERING_UNPARTITIONED = ["pickup_date", "pickup_zone", "pickup_hour", "day_type"]
TABLE_LAYOUTS = ("auto", "partitioned", "clustered")


def trips_schema():
    from google.cloud import bigquery

    return [bigquery.SchemaField(n, t, mode=m, description=d) for n, t, m, d in TRIPS_FIELDS]


def trips_ddl(table_id: str) -> str:
    """Equivalent DDL, written to docs and usable from the BigQuery console."""
    cols = ",\n".join(
        f"  {n} {t}{' NOT NULL' if m == 'REQUIRED' else ''}" + (f" OPTIONS(description={d!r})" if d else "")
        for n, t, m, d in TRIPS_FIELDS
    )
    return (
        f"CREATE TABLE IF NOT EXISTS `{table_id}` (\n{cols}\n)\n"
        f"PARTITION BY {TRIPS_PARTITION_FIELD}\n"
        f"CLUSTER BY {', '.join(TRIPS_CLUSTERING)}\n"
        "OPTIONS(description='Cleaned NYC yellow taxi trips 2016-01..06 with original project features');"
    )
