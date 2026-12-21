import numpy as np
import pandas as pd
import pytest

from conftest import TRIPS, WEATHER
from nyctaxi import definitions as D
from nyctaxi.pandas_pipeline import pipeline as P


@pytest.fixture(scope="module")
def table():
    return P.build_feature_table(TRIPS, WEATHER, keep_id=True)


def test_columns_match_original_order(table):
    assert list(table.columns[:31]) == D.ORIGINAL_FEATURE_TABLE_COLUMNS
    assert list(table.columns[31:]) == ["id", "source_row"]


def test_invalid_records_removed(table):
    ids = set(table["id"])
    for bad in ("idEDGE0001", "idEDGE0002", "idEDGE0003", "idEDGE0004", "idEDGE0006", "idEDGE0007", "idEDGE0008"):
        assert bad not in ids, bad
    assert "idEDGE0005" in ids  # 6 passengers is allowed (<= 6)
    assert table["trip_duration"].between(1, 7199).all()
    assert ((table["speed_kmph"] > 1) & (table["speed_kmph"] < 100)).all()


def test_haversine_known_distance():
    # Times Square -> Wall Street, ~6.0 km great-circle
    d = P.haversine(40.7580, -73.9855, 40.7060, -74.0086)
    assert d == pytest.approx(6.13, abs=0.05)


def test_peak_hour_and_day_type(table):
    peak = table["pickup_hour"].isin([7, 8, 9, 10, 17, 18, 19, 20]).astype(int)
    assert (table["is_peak_hour"] == peak).all()
    assert ((table["pickup_day"] >= 5) == (table["day_type"] == "weekend")).all()


def test_zone_key_format(table):
    row = table.loc[table["id"] == "idEDGE0010"].iloc[0]
    lat, lon = np.round(40.765, 2), np.round(-73.985, 2)
    assert row["pickup_zone"] == f"{lat}_{lon}"


def test_weather_trace_values_become_zero():
    w = P.load_weather(WEATHER)
    assert w["precipitation"].dtype.kind == "f"
    jan24 = w.loc[w["date"] == pd.Timestamp("2016-01-24")].iloc[0]
    assert jan24["precipitation"] == 0.0  # "T" in the file
    assert jan24["snow depth"] == 22


def test_temp_category_matches_pd_cut_codes(table):
    t = table["temperature"]
    expected = np.where((t > -10) & (t <= 5), 0, np.where((t > 5) & (t <= 15), 1,
               np.where((t > 15) & (t <= 25), 2, np.where((t > 25) & (t <= 40), 3, -1))))
    assert (table["temp_category"].to_numpy() == expected).all()


def test_congestion_labels_are_tercile_like(table):
    lab = P.congestion_labels(table)
    assert set(lab["congestion_level"]) <= {"High", "Medium", "Low"}
    assert lab["speed_rank"].between(0, 1).all()
