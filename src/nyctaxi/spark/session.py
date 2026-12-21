"""SparkSession factory with the settings the pipeline relies on."""

from __future__ import annotations

import logging
import os
import sys

from nyctaxi.config import SparkSettings

log = logging.getLogger(__name__)


def get_spark(settings: SparkSettings | None = None, app_name: str | None = None):
    """Create (or reuse) a local SparkSession.

    Settings that matter for correctness, not just speed:

    * ``spark.sql.session.timeZone=UTC`` and ``spark.sql.timestampType=TIMESTAMP_NTZ``:
      the raw timestamps are local NYC wall-clock times with no zone. Treating them
      as zone-less (like Pandas does) keeps ``hour()``/``dayofweek`` identical to
      the Pandas pipeline and lets them land in BigQuery as ``DATETIME``.
    * ``spark.sql.ansi.enabled=false``: keep Pandas-like null-on-error semantics
      (malformed values become null and are counted/dropped by the cleaning step
      instead of failing the whole job).
    """
    try:
        from pyspark.sql import SparkSession
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError(
            "PySpark is not installed. Run `pip install -r requirements.txt` "
            "(PySpark 4.x needs Java 17 or 21 on PATH)."
        ) from exc

    s = settings or SparkSettings()
    # make sure executors use the same interpreter as the driver
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

    builder = (
        SparkSession.builder.appName(app_name or s.app_name)
        .master(s.master)
        .config("spark.driver.memory", s.driver_memory)
        .config("spark.sql.shuffle.partitions", str(s.shuffle_partitions))
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.timestampType", "TIMESTAMP_NTZ")
        .config("spark.sql.ansi.enabled", "false")
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.sql.parquet.compression.codec", "snappy")
        .config("spark.ui.showConsoleProgress", "false")
        .config("spark.ui.enabled", "false")
    )
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    log.info("Spark %s started (master=%s)", spark.version, s.master)
    return spark
