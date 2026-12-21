from nyctaxi import definitions as D


def test_task1_feature_list_matches_notebook():
    feats = D.task1_feature_columns()
    # cell 8 printed "Numeric features: 24 | Categorical features: 2"
    assert len(feats) == 26
    assert set(D.TASK1_CATEGORICAL) <= set(feats)
    for leak in ("speed_kmph", "trip_duration", "pickup_datetime", "dropoff_datetime", "date"):
        assert leak not in feats


def test_original_table_has_31_columns():
    # 1,445,005 x 31 after cells 4 and 6
    assert len(D.ORIGINAL_FEATURE_TABLE_COLUMNS) == 31
    assert len(set(D.ORIGINAL_FEATURE_TABLE_COLUMNS)) == 31
