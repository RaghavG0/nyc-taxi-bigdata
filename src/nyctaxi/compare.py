"""Record-level consistency check: original Pandas pipeline vs Spark output.

Joins both outputs on the trip ``id`` and compares every shared column:
exact equality for integers/strings/timestamps, ``abs(diff) <= atol + rtol*|x|``
for floats. Also compares the row sets (ids only in one side) and,
optionally, the Task 3 congestion labels.

Run:  python -m nyctaxi.compare --spark-trips data/processed/trips
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from nyctaxi import definitions as D
from nyctaxi.config import load_settings, setup_logging
from nyctaxi.pandas_pipeline import build_feature_table, congestion_labels

log = logging.getLogger(__name__)

# pandas column name -> spark column name (weather columns with spaces were renamed)
PANDAS_TO_SPARK = {k: v for k, v in D.WEATHER_COLUMN_RENAMES.items()}


def compare_frames(pdf: pd.DataFrame, sdf: pd.DataFrame, rtol: float = 1e-9, atol: float = 1e-9) -> dict:
    p = pdf.rename(columns=PANDAS_TO_SPARK)
    p_ids, s_ids = set(p["id"]), set(sdf["id"])
    merged = p.merge(sdf, on="id", suffixes=("_pd", "_sp"), how="inner")
    result = {
        "pandas_rows": len(p),
        "spark_rows": len(sdf),
        "matched_rows": len(merged),
        "only_in_pandas": len(p_ids - s_ids),
        "only_in_spark": len(s_ids - p_ids),
        "columns": {},
    }
    shared = [c for c in p.columns if c in sdf.columns and c != "id"]
    for c in shared:
        a, b = merged[f"{c}_pd"], merged[f"{c}_sp"]
        if pd.api.types.is_float_dtype(a) or pd.api.types.is_float_dtype(b):
            a_, b_ = a.astype("float64").to_numpy(), b.astype("float64").to_numpy()
            both_nan = np.isnan(a_) & np.isnan(b_)
            close = np.isclose(a_, b_, rtol=rtol, atol=atol) | both_nan
            mism = int((~close).sum())
            max_abs = float(np.nanmax(np.abs(a_ - b_))) if len(a_) else 0.0
            result["columns"][c] = {"type": "float", "mismatches": mism, "max_abs_diff": max_abs}
        else:
            if pd.api.types.is_datetime64_any_dtype(a) or pd.api.types.is_datetime64_any_dtype(b):
                a, b = pd.to_datetime(a), pd.to_datetime(b)
            elif c == "pickup_date" or c == "date":
                a, b = pd.to_datetime(a), pd.to_datetime(b)
            else:
                a, b = a.astype(str), b.astype(str)
            mism = int((a.to_numpy() != b.to_numpy()).sum())
            entry = {"type": "exact", "mismatches": mism}
            if mism:
                idx = np.flatnonzero(a.to_numpy() != b.to_numpy())[:5]
                entry["examples"] = [
                    {"id": merged["id"].iloc[i], "pandas": str(a.iloc[i]), "spark": str(b.iloc[i])} for i in idx
                ]
            result["columns"][c] = entry
    result["columns_compared"] = len(shared)
    result["columns_with_mismatches"] = sorted(c for c, v in result["columns"].items() if v["mismatches"])
    return result


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spark-trips", help="processed trips parquet dir (default <processed_dir>/trips)")
    ap.add_argument("--out", help="JSON output (default results/pandas_vs_spark_consistency.json)")
    ap.add_argument("--with-congestion", action="store_true", help="also compare the Task 3 labels")
    args = ap.parse_args(argv)
    setup_logging()
    s = load_settings()
    spark_path = args.spark_trips or str(Path(s.processed_dir) / "trips")

    t0 = time.perf_counter()
    pdf = build_feature_table(s.trips_csv, s.weather_csv, keep_id=True)
    if args.with_congestion:
        pdf = congestion_labels(pdf)
    log.info("pandas pipeline: %d rows in %.1fs", len(pdf), time.perf_counter() - t0)
    sdf = pd.read_parquet(spark_path)
    if not args.with_congestion:
        sdf = sdf.drop(columns=[c for c in ("speed_rank", "congestion_level") if c in sdf.columns])
    if "date" in pdf.columns:
        pdf = pdf.rename(columns={"date": "pickup_date"})
    res = compare_frames(pdf, sdf)
    res["spark_trips"] = spark_path
    out = Path(args.out or Path(s.results_dir) / "pandas_vs_spark_consistency.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, default=str))
    print(json.dumps({k: v for k, v in res.items() if k != "columns"}, indent=2, default=str))
    for c, v in res["columns"].items():
        if v["mismatches"]:
            print("MISMATCH", c, v)


if __name__ == "__main__":
    main()
