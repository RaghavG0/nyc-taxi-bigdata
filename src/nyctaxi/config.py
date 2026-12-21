"""Configuration: ``configs/pipeline.yaml`` + environment variables (+ optional ``.env``).

Precedence (highest first): explicit CLI flags > environment variables >
YAML file > defaults below. Google Cloud credentials are never read from the
YAML file; the BigQuery client uses Application Default Credentials
(``GOOGLE_APPLICATION_CREDENTIALS`` or ``gcloud auth application-default login``).
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]

try:  # optional dependency
    from dotenv import load_dotenv

    load_dotenv(REPO_ROOT / ".env", override=False)
except ImportError:  # pragma: no cover
    pass

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None


@dataclass
class SparkSettings:
    master: str = "local[*]"
    driver_memory: str = "8g"
    shuffle_partitions: int = 16
    app_name: str = "nyc-taxi-bigdata"


@dataclass
class BigQuerySettings:
    project: str | None = None
    dataset: str = "nyc_taxi"
    location: str = "US"
    trips_table: str = "trips"
    gcs_staging_uri: str | None = None  # e.g. gs://my-bucket/nyc_taxi/trips
    # trips table layout: "auto" (partitioned unless the dataset would expire the 2016
    # partitions, as in the BigQuery sandbox), "partitioned" or "clustered" (no partitions)
    table_layout: str = "auto"


@dataclass
class Settings:
    trips_csv: str = str(REPO_ROOT / "data/raw/train.csv")
    weather_csv: str = str(REPO_ROOT / "data/raw/weather_data_nyc_centralpark_2016.csv")
    processed_dir: str = str(REPO_ROOT / "data/processed")
    results_dir: str = str(REPO_ROOT / "results")
    dedupe_mode: str = "content"  # "content" | "id" (id = original notebook behaviour)
    spark: SparkSettings = field(default_factory=SparkSettings)
    bigquery: BigQuerySettings = field(default_factory=BigQuerySettings)


_ENV_MAP = {
    "NYC_TRIPS_CSV": ("trips_csv",),
    "NYC_WEATHER_CSV": ("weather_csv",),
    "NYC_PROCESSED_DIR": ("processed_dir",),
    "NYC_RESULTS_DIR": ("results_dir",),
    "NYC_DEDUPE_MODE": ("dedupe_mode",),
    "SPARK_MASTER": ("spark", "master"),
    "SPARK_DRIVER_MEMORY": ("spark", "driver_memory"),
    "SPARK_SHUFFLE_PARTITIONS": ("spark", "shuffle_partitions"),
    "GCP_PROJECT_ID": ("bigquery", "project"),
    "BQ_DATASET": ("bigquery", "dataset"),
    "BQ_LOCATION": ("bigquery", "location"),
    "BQ_TRIPS_TABLE": ("bigquery", "trips_table"),
    "GCS_STAGING_URI": ("bigquery", "gcs_staging_uri"),
    "BQ_TABLE_LAYOUT": ("bigquery", "table_layout"),
}


def _set(obj, path: tuple[str, ...], value) -> None:
    for p in path[:-1]:
        obj = getattr(obj, p)
    cur = getattr(obj, path[-1])
    if isinstance(cur, int) and not isinstance(cur, bool) and value is not None:
        value = int(value)
    setattr(obj, path[-1], value)


def _resolve(p: str) -> str:
    path = Path(p)
    return str(path if path.is_absolute() else REPO_ROOT / path)


def load_settings(config_path: str | None = None) -> Settings:
    s = Settings()
    path = Path(config_path) if config_path else REPO_ROOT / "configs/pipeline.yaml"
    if path.exists() and yaml is not None:
        raw = yaml.safe_load(path.read_text()) or {}
        for key, value in raw.items():
            if key in ("spark", "bigquery") and isinstance(value, dict):
                for k2, v2 in value.items():
                    _set(s, (key, k2), v2)
            elif hasattr(s, key):
                setattr(s, key, value)
    for env, attr_path in _ENV_MAP.items():
        if os.environ.get(env):
            _set(s, attr_path, os.environ[env])
    for attr in ("trips_csv", "weather_csv", "processed_dir", "results_dir"):
        setattr(s, attr, _resolve(getattr(s, attr)))
    if s.dedupe_mode not in ("content", "id"):
        raise ValueError(f"dedupe_mode must be 'content' or 'id', got {s.dedupe_mode!r}")
    return s


def setup_logging(level: str | None = None) -> None:
    logging.basicConfig(
        level=getattr(logging, (level or os.environ.get("LOG_LEVEL", "INFO")).upper()),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
