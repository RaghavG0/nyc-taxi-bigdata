import pandas as pd

from nyctaxi.compare import compare_frames


def test_compare_detects_differences():
    a = pd.DataFrame({"id": ["a", "b", "c"], "x": [1.0, 2.0, 3.0], "s": ["p", "q", "r"]})
    b = pd.DataFrame({"id": ["a", "b", "d"], "x": [1.0, 2.5, 3.0], "s": ["p", "q", "r"]})
    r = compare_frames(a, b)
    assert r["only_in_pandas"] == 1 and r["only_in_spark"] == 1
    assert r["columns"]["x"]["mismatches"] == 1
    assert r["columns"]["s"]["mismatches"] == 0
