"""Single source of truth for the cleaning rules and feature definitions.

Every constant here is copied from the original Colab notebook
(``original/Group_Project.ipynb``, cells 4, 6, 8 and 14). Both the Pandas
pipeline (``nyctaxi.pandas_pipeline``) and the Spark pipeline
(``nyctaxi.spark``) read these values, so the two implementations cannot drift
apart silently.

Where the original definition has a known quirk (for example Celsius bins
applied to Fahrenheit temperatures) the quirk is kept on purpose, so that the
original experiment stays reproducible. The quirks are documented in
``docs/implementation_audit.md``.
"""

from __future__ import annotations

# --------------------------------------------------------------------------
# Raw schema (Kaggle "NYC Taxi Trip Duration" train.csv, 2016)
# --------------------------------------------------------------------------
RAW_COLUMNS = [
    "id",
    "vendor_id",
    "pickup_datetime",
    "dropoff_datetime",
    "passenger_count",
    "pickup_longitude",
    "pickup_latitude",
    "dropoff_longitude",
    "dropoff_latitude",
    "store_and_fwd_flag",
    "trip_duration",
]
TIMESTAMP_FORMAT = "yyyy-MM-dd HH:mm:ss"  # Spark pattern for the raw strings

# Columns the original notebook drops before any analysis (cell 4).
ORIGINAL_DROPPED_COLUMNS = ["id", "store_and_fwd_flag"]

# --------------------------------------------------------------------------
# Cleaning rules (cell 4)
# --------------------------------------------------------------------------
TRIP_DURATION_MIN_EXCLUSIVE = 0        # trip_duration > 0
TRIP_DURATION_MAX_EXCLUSIVE = 7200     # trip_duration < 7200 (2 hours)
PASSENGER_MIN_EXCLUSIVE = 0            # passenger_count > 0
PASSENGER_MAX_INCLUSIVE = 6            # passenger_count <= 6
LONGITUDE_RANGE = (-80.0, -70.0)       # Series.between -> inclusive both ends
LATITUDE_RANGE = (35.0, 45.0)
SPEED_MIN_EXCLUSIVE = 1.0              # speed_kmph > 1
SPEED_MAX_EXCLUSIVE = 100.0            # speed_kmph < 100

# --------------------------------------------------------------------------
# Feature definitions (cell 4)
# --------------------------------------------------------------------------
EARTH_RADIUS_KM = 6371.0
PEAK_HOUR_RANGES = ((7, 10), (17, 20))  # inclusive on both ends
WEEKEND_FIRST_DAY = 5                   # pandas dayofweek: Mon=0 ... Sun=6
ZONE_DECIMALS = 2                       # pickup_zone = round(lat,2)_round(lon,2)

# --------------------------------------------------------------------------
# Weather features (cell 6)
# --------------------------------------------------------------------------
WEATHER_RAW_COLUMNS = [
    "date",
    "maximum temperature",
    "minimum temperature",
    "average temperature",
    "precipitation",
    "snow fall",
    "snow depth",
]
WEATHER_NUMERIC_COERCE = ["precipitation", "snow fall", "snow depth"]  # 'T' -> NaN -> 0
IS_RAIN_THRESHOLD = 0.0          # precipitation > 0
HEAVY_RAIN_THRESHOLD = 5.0       # precipitation > 5 (inches in this dataset; never true)
# pd.cut(temperature, bins=[-10, 5, 15, 25, 40]) -> intervals are (a, b];
# values outside every bin become NaN and cat.codes gives -1.
# NOTE: the source temperatures are Fahrenheit, so most days fall outside
# these (Celsius-looking) bins. Kept as-is for reproducibility.
TEMP_BINS = (-10.0, 5.0, 15.0, 25.0, 40.0)

# --------------------------------------------------------------------------
# Congestion label (cell 14, Task 3)
# --------------------------------------------------------------------------
CONGESTION_HIGH_MAX_RANK = 0.33   # pct speed rank <= 0.33 -> High congestion
CONGESTION_MEDIUM_MAX_RANK = 0.66  # <= 0.66 -> Medium, else Low

# --------------------------------------------------------------------------
# Task 1 modelling (cells 8-9)
# --------------------------------------------------------------------------
TARGET = "trip_duration"
# Removed by the original notebook before modelling: speed_kmph leaks the
# target; the timestamps/date are replaced by engineered time features.
TASK1_LEAKAGE_OR_UNUSED = ["speed_kmph", "dropoff_datetime", "pickup_datetime", "date"]
TASK1_TEST_SIZE = 0.2
TASK1_RANDOM_STATE = 42

# Final column order of the original feature table after cells 4 and 6.
# (The order matters for the original ColumnTransformer only through the
# numeric/categorical split, but keeping it identical removes any doubt.)
ORIGINAL_FEATURE_TABLE_COLUMNS = [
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
    "date",
    "maximum temperature",
    "minimum temperature",
    "temperature",
    "precipitation",
    "snow fall",
    "snow depth",
    "is_rain",
    "heavy_rain",
    "temp_category",
    "temp_deviation",
    "weather_impact",
]
TASK1_CATEGORICAL = ["day_type", "pickup_zone"]


def task1_feature_columns() -> list[str]:
    """Feature list exactly as cell 8 derives it (all columns minus target/leakage)."""
    return [
        c
        for c in ORIGINAL_FEATURE_TABLE_COLUMNS
        if c != TARGET and c not in TASK1_LEAKAGE_OR_UNUSED
    ]


# Spark/BigQuery-friendly names for the weather columns that contain spaces.
WEATHER_COLUMN_RENAMES = {
    "maximum temperature": "max_temperature",
    "minimum temperature": "min_temperature",
    "snow fall": "snow_fall",
    "snow depth": "snow_depth",
}
