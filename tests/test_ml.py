import numpy as np
import pandas as pd
import pytest

from conftest import TRIPS, WEATHER
from nyctaxi.ml import trip_duration as M
from nyctaxi.pandas_pipeline import build_feature_table


def _spark_shaped(table):
    df = table.copy()
    df["speed_rank"] = 0.5
    df["congestion_level"] = "High"
    df["source_row"] = np.arange(len(df))
    return df


def test_select_features_ignores_spark_only_and_leaky_columns():
    df = _spark_shaped(build_feature_table(TRIPS, WEATHER))
    X, y, num, cat = M.select_features(df)
    assert len(num) == 24 and sorted(cat) == ["day_type", "pickup_zone"]
    for leak in ("speed_kmph", "speed_rank", "congestion_level", "source_row", "trip_duration"):
        assert leak not in X.columns
    assert (y == df["trip_duration"]).all()


def test_leakage_safe_refit_uses_training_rows_only():
    df = build_feature_table(TRIPS, WEATHER)
    X, y, _, _ = M.select_features(df)
    X_tr, X_te = X.iloc[:1000], X.iloc[1000:]
    a, b = M.refit_dataset_level_features(X_tr, X_te)
    counts = X_tr.groupby("pickup_hour").size()
    assert (a["pickup_hour_count"] == a["pickup_hour"].map(counts)).all()
    assert (b["pickup_hour_count"] == b["pickup_hour"].map(counts).fillna(0)).all()
    assert a["temp_deviation"].mean() == pytest.approx(0, abs=1e-9)
    # test rows must not influence the training statistics
    X_te2 = X_te.copy()
    X_te2["temperature"] += 100
    a2, _ = M.refit_dataset_level_features(X_tr, X_te2)
    pd.testing.assert_series_equal(a["temp_deviation"], a2["temp_deviation"])


def test_spark_source_restores_file_order(tmp_path, monkeypatch):
    df = build_feature_table(TRIPS, WEATHER, keep_id=True)
    shuffled = df.sample(frac=1, random_state=0).rename(columns={"date": "pickup_date"})
    shuffled = shuffled.rename(columns={"maximum temperature": "max_temperature", "minimum temperature": "min_temperature",
                                        "snow fall": "snow_fall", "snow depth": "snow_depth"})
    p = tmp_path / "trips"
    p.mkdir()
    shuffled.to_parquet(p / "part-0.parquet", index=False)
    out = M.load_feature_table("spark", None, spark_trips=str(p))
    assert out["source_row"].is_monotonic_increasing
    X1, *_ = M.select_features(out)
    X2, *_ = M.select_features(df)
    pd.testing.assert_frame_equal(X1.reset_index(drop=True), X2.reset_index(drop=True), check_dtype=False)
