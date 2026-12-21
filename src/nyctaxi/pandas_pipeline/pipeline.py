"""Reference Pandas pipeline: a faithful, importable port of notebook cells 4, 6, 14.

The statements below are the original notebook code moved into functions. The
only additions are:

* ``keep_id``: optionally carry the trip ``id`` (and the source row number) as
  trailing columns so that the output can be joined record-by-record with the
  Spark output. The original notebook drops ``id``; with ``keep_id=False`` this
  module does exactly the same.
* constants are read from :mod:`nyctaxi.definitions` instead of being literals.

Nothing else is changed, including the known quirks listed in
``docs/implementation_audit.md``.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from nyctaxi import definitions as D

log = logging.getLogger(__name__)


def load_trips(path: str, nrows: int | None = None) -> pd.DataFrame:
    """Cell 2: ``pd.read_csv("taxi_training.csv")``."""
    df = pd.read_csv(path, nrows=nrows)
    missing = set(D.RAW_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing columns {sorted(missing)}")
    return df


def load_weather(path: str) -> pd.DataFrame:
    """Cell 6: load and clean the Central Park weather file."""
    weather = pd.read_csv(path)
    weather["date"] = pd.to_datetime(weather["date"], dayfirst=True)
    for col in D.WEATHER_NUMERIC_COERCE:
        weather[col] = pd.to_numeric(weather[col], errors="coerce").fillna(0)
    weather = weather.rename(columns={"average temperature": "temperature"})
    return weather


def haversine(lat1, lon1, lat2, lon2):
    """Cell 4 haversine, unchanged."""
    R = D.EARTH_RADIUS_KM
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


def _is_peak(hour: int) -> int:
    (a1, b1), (a2, b2) = D.PEAK_HOUR_RANGES
    return 1 if (a1 <= hour <= b1 or a2 <= hour <= b2) else 0


def clean_and_engineer(df: pd.DataFrame, keep_id: bool = False) -> pd.DataFrame:
    """Cell 4: cleaning + trip-level feature engineering."""
    df = df.copy()
    if keep_id:
        df["source_row"] = np.arange(len(df), dtype="int64")
        ids = df[["id", "source_row"]]
        df = df.drop(columns=["source_row"])
    df = df.drop(columns=["id"])
    df = df.drop(columns=["store_and_fwd_flag"])

    df["pickup_datetime"] = pd.to_datetime(df["pickup_datetime"])
    df["dropoff_datetime"] = pd.to_datetime(df["dropoff_datetime"])

    df = df[(df["trip_duration"] > D.TRIP_DURATION_MIN_EXCLUSIVE) & (df["trip_duration"] < D.TRIP_DURATION_MAX_EXCLUSIVE)]
    df = df[(df["passenger_count"] > D.PASSENGER_MIN_EXCLUSIVE) & (df["passenger_count"] <= D.PASSENGER_MAX_INCLUSIVE)]
    lon_lo, lon_hi = D.LONGITUDE_RANGE
    lat_lo, lat_hi = D.LATITUDE_RANGE
    df = df[
        (df["pickup_longitude"].between(lon_lo, lon_hi))
        & (df["pickup_latitude"].between(lat_lo, lat_hi))
        & (df["dropoff_longitude"].between(lon_lo, lon_hi))
        & (df["dropoff_latitude"].between(lat_lo, lat_hi))
    ]

    df["pickup_hour"] = df["pickup_datetime"].dt.hour
    df["pickup_day"] = df["pickup_datetime"].dt.dayofweek
    df["pickup_month"] = df["pickup_datetime"].dt.month
    df["day_type"] = df["pickup_day"].apply(lambda x: "weekday" if x < D.WEEKEND_FIRST_DAY else "weekend")

    df["distance_km"] = haversine(
        df["pickup_latitude"], df["pickup_longitude"], df["dropoff_latitude"], df["dropoff_longitude"]
    )
    df["speed_kmph"] = df["distance_km"] / (df["trip_duration"] / 3600)
    df = df[(df["speed_kmph"] > D.SPEED_MIN_EXCLUSIVE) & (df["speed_kmph"] < D.SPEED_MAX_EXCLUSIVE)]

    df["is_peak_hour"] = df["pickup_hour"].apply(_is_peak)
    df["pickup_zone"] = (
        df["pickup_latitude"].round(D.ZONE_DECIMALS).astype(str)
        + "_"
        + df["pickup_longitude"].round(D.ZONE_DECIMALS).astype(str)
    )
    df["pickup_hour_count"] = df.groupby("pickup_hour")["pickup_hour"].transform("count")
    df["direction"] = np.arctan2(
        df["dropoff_latitude"] - df["pickup_latitude"],
        df["dropoff_longitude"] - df["pickup_longitude"],
    )
    if keep_id:
        df = df.join(ids)
    log.info("pandas clean_and_engineer: %d rows", len(df))
    return df


def add_weather_features(df: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    """Cell 6: merge daily weather and derive weather features."""
    cols_to_remove = [c for c in df.columns if any(x in c for x in ["temperature", "precipitation", "snow"])]
    df = df.drop(columns=cols_to_remove, errors="ignore")
    df = df.copy()
    df["date"] = pd.to_datetime(df["pickup_datetime"]).dt.date
    df["date"] = pd.to_datetime(df["date"])
    df = df.merge(weather, on="date", how="left")

    df["is_rain"] = (df["precipitation"] > D.IS_RAIN_THRESHOLD).astype(int)
    df["heavy_rain"] = (df["precipitation"] > D.HEAVY_RAIN_THRESHOLD).astype(int)
    df["temp_category"] = pd.cut(
        df["temperature"], bins=list(D.TEMP_BINS), labels=["very_cold", "cold", "mild", "hot"]
    )
    df["temp_category"] = df["temp_category"].cat.codes
    df["temp_deviation"] = df["temperature"] - df["temperature"].mean()
    df["weather_impact"] = df["is_rain"] * df["is_peak_hour"]
    return df


def build_feature_table(trips_path: str, weather_path: str, keep_id: bool = False, nrows: int | None = None) -> pd.DataFrame:
    """Cells 2 + 4 + 6 end to end. Returns the frame the notebook calls ``df``."""
    df = clean_and_engineer(load_trips(trips_path, nrows=nrows), keep_id=keep_id)
    out = add_weather_features(df, load_weather(weather_path))
    if keep_id:
        # move id/source_row to the end so the first columns match the notebook
        out = out[[c for c in out.columns if c not in ("id", "source_row")] + ["id", "source_row"]]
    return out


def congestion_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Cell 14 label creation (zone-hour percentile rank of speed)."""
    df = df.copy()
    df["zone_hour"] = df["pickup_zone"] + "_" + df["pickup_hour"].astype(str)
    df["speed_rank"] = df.groupby("zone_hour")["speed_kmph"].transform(lambda s: s.rank(pct=True))

    def assign_label(rank):
        if rank <= D.CONGESTION_HIGH_MAX_RANK:
            return "High"
        elif rank <= D.CONGESTION_MEDIUM_MAX_RANK:
            return "Medium"
        else:
            return "Low"

    df["congestion_level"] = df["speed_rank"].apply(assign_label)
    return df
