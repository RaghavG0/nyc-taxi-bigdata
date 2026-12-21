import os
import shutil
from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "fixtures"
TRIPS = str(FIXTURES / "trips_sample.csv")
MALFORMED = str(FIXTURES / "trips_malformed.csv")
WEATHER = str(FIXTURES / "weather_2016.csv")


def _java_available() -> bool:
    return shutil.which("java") is not None or bool(os.environ.get("JAVA_HOME"))


@pytest.fixture(scope="session")
def spark():
    pyspark = pytest.importorskip("pyspark")
    if not _java_available():
        pytest.skip("Java runtime not available for Spark")
    from nyctaxi.config import SparkSettings
    from nyctaxi.spark.session import get_spark

    s = get_spark(SparkSettings(master="local[2]", driver_memory="2g", shuffle_partitions=4), app_name="tests")
    yield s
    s.stop()
