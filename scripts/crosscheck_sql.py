"""Cross-check BigQuery SQL results against an independent Pandas computation.

Reads the CSVs written by ``python -m nyctaxi.bigquery.queries`` and recomputes
every query in Pandas from the Spark Parquet output. Exact columns (counts,
averages) must agree to the rounding used in the SQL; APPROX_QUANTILES columns
are compared with exact quantiles and only reported (they are approximate by
definition).

    python scripts/crosscheck_sql.py --sql-results results/bigquery/emulator
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

APPROX = {"median_duration_s", "p50_duration_s", "p90_duration_s"}


def period(h: pd.Series) -> pd.Series:
    return pd.cut(h, [-1, 6, 10, 16, 20, 23], labels=[
        "1_night (0-6)", "2_morning_peak (7-10)", "3_midday (11-16)", "4_evening_peak (17-20)", "5_late_evening (21-23)"
    ]).astype(str)


def expected(t: pd.DataFrame) -> dict[str, tuple[pd.DataFrame, list[str]]]:
    t = t.copy()
    t["pickup_date"] = pd.to_datetime(t["pickup_date"])
    out = {}

    d = t.groupby("pickup_date").agg(trips=("id", "size"), avg_duration_s=("trip_duration", "mean")).reset_index()
    d["trips_7d_avg"] = d["trips"].rolling(7, min_periods=1).mean()
    d["pickup_date"] = d["pickup_date"].dt.strftime("%Y-%m-%d")
    out["01_daily_trip_volume"] = (d, ["pickup_date"])

    h = t.groupby("pickup_hour").agg(trips=("id", "size"), days=("pickup_date", "nunique"),
                                     avg_duration_s=("trip_duration", "mean")).reset_index()
    h["avg_trips_per_day"] = h["trips"] / h["days"]
    h["pct_of_trips"] = 100 * h["trips"] / h["trips"].sum()
    out["02_hourly_trip_volume"] = (h.drop(columns="days"), ["pickup_hour"])

    z = t.groupby("pickup_zone").agg(trips=("id", "size"), centroid_lat=("pickup_latitude", "mean"),
                                     centroid_lon=("pickup_longitude", "mean"),
                                     avg_duration_s=("trip_duration", "mean"),
                                     avg_distance_km=("distance_km", "mean")).reset_index()
    z["pct_of_trips"] = 100 * z["trips"] / z["trips"].sum()
    out["03_top_pickup_zones"] = (z.nlargest(20, "trips"), ["pickup_zone"])

    w = t.groupby(["day_type", "pickup_hour"]).agg(trips=("id", "size"), n=("pickup_date", "nunique"),
                                                   dur=("trip_duration", "mean")).reset_index()
    w["tpd"] = w["trips"] / w["n"]
    p = w.pivot(index="pickup_hour", columns="day_type", values=["tpd", "dur"])
    q4 = pd.DataFrame({
        "pickup_hour": p.index,
        "weekday_trips_per_day": p[("tpd", "weekday")].values,
        "weekend_trips_per_day": p[("tpd", "weekend")].values,
        "weekend_to_weekday_ratio": (p[("tpd", "weekend")] / p[("tpd", "weekday")]).values,
        "weekday_avg_duration_s": p[("dur", "weekday")].values,
        "weekend_avg_duration_s": p[("dur", "weekend")].values,
    })
    out["04_weekday_vs_weekend"] = (q4, ["pickup_hour"])

    top15 = t["pickup_zone"].value_counts().nlargest(15).index
    s = t[t["pickup_zone"].isin(top15)].assign(time_period=lambda x: period(x["pickup_hour"]))
    q5 = s.groupby(["pickup_zone", "time_period"]).agg(
        trips=("id", "size"), avg_duration_s=("trip_duration", "mean"),
        median_duration_s=("trip_duration", "median"), dur=("trip_duration", "sum"), km=("distance_km", "sum")
    ).reset_index()
    q5["seconds_per_km"] = q5["dur"] / q5["km"]
    out["05_zone_period_duration"] = (q5.drop(columns=["dur", "km"]), ["pickup_zone", "time_period"])

    t["period"] = np.where(t["is_peak_hour"] == 1, "peak", "off_peak")
    q6 = t.groupby(["day_type", "period"]).agg(
        trips=("id", "size"), avg_duration_s=("trip_duration", "mean"),
        p50_duration_s=("trip_duration", "median"), p90_duration_s=("trip_duration", lambda x: x.quantile(0.9)),
        avg_distance_km=("distance_km", "mean"), dur=("trip_duration", "sum"), km=("distance_km", "sum"),
        avg_speed_kmph=("speed_kmph", "mean"),
    ).reset_index()
    q6["seconds_per_km"] = q6["dur"] / q6["km"]
    out["06_peak_hour_duration"] = (q6.drop(columns=["dur", "km"]), ["day_type", "period"])

    b = t.groupby(["pickup_zone", "pickup_hour"]).agg(
        trips=("id", "size"),
        thr=("speed_kmph", lambda x: np.nan),  # placeholder replaced below
        avg_speed=("speed_kmph", "mean"),
    ).reset_index()
    high_max = t[t["congestion_level"] == "High"].groupby(["pickup_zone", "pickup_hour"])["speed_kmph"].max()
    high_n = t[t["congestion_level"] == "High"].groupby(["pickup_zone", "pickup_hour"]).size()
    b = b.set_index(["pickup_zone", "pickup_hour"])
    b["thr"] = high_max
    b["hs"] = (high_n / b["trips"]).fillna(0)
    b = b[b["trips"] >= 30].reset_index()
    b["w_thr"], b["w_sp"], b["w_hs"] = b["thr"] * b["trips"], b["avg_speed"] * b["trips"], b["hs"] * b["trips"]
    q7 = b.groupby("pickup_zone").agg(zone_trips=("trips", "sum"), hours_covered=("trips", "size"),
                                      w_thr=("w_thr", "sum"), w_sp=("w_sp", "sum"), w_hs=("w_hs", "sum")).reset_index()
    q7["high_congestion_speed_threshold_kmph"] = q7["w_thr"] / q7["zone_trips"]
    q7["avg_speed_kmph"] = q7["w_sp"] / q7["zone_trips"]
    q7["high_label_share"] = q7["w_hs"] / q7["zone_trips"]
    q7 = q7[q7["zone_trips"] >= 5000].nsmallest(20, "high_congestion_speed_threshold_kmph")
    out["07_zone_congestion"] = (q7.drop(columns=["w_thr", "w_sp", "w_hs"]), ["pickup_zone"])

    dd = t.groupby("pickup_date").agg(is_rain=("is_rain", "first"), precipitation=("precipitation", "first"),
                                      trips=("id", "size"), sp=("speed_kmph", "mean"),
                                      du=("trip_duration", "mean")).reset_index()
    dd["day_weather"] = np.where(dd["is_rain"] == 1, "rain", "dry")
    q8 = dd.groupby("day_weather").agg(days=("trips", "size"), avg_trips_per_day=("trips", "mean"),
                                       avg_speed_kmph=("sp", "mean"), avg_duration_s=("du", "mean"),
                                       avg_precip_in=("precipitation", "mean")).reset_index()
    out["08_weather_impact"] = (q8, ["day_weather"])

    t["month"] = t["pickup_date"].dt.to_period("M").dt.to_timestamp().dt.strftime("%Y-%m-%d")
    q9 = t.groupby("month").agg(trips=("id", "size"), v2=("vendor_id", lambda x: 100 * (x == 2).mean()),
                                avg_passengers=("passenger_count", "mean"),
                                solo=("passenger_count", lambda x: 100 * (x == 1).mean()),
                                avg_distance_km=("distance_km", "mean")).reset_index()
    q9 = q9.rename(columns={"v2": "vendor2_pct", "solo": "solo_trip_pct"})
    out["09_monthly_vendor_mix"] = (q9, ["month"])

    q10 = pd.DataFrame([{"rows_total": len(t), "distinct_ids": t["id"].nunique(), "bad_duration": 0,
                         "bad_passengers": 0, "bad_speed": 0, "bad_partition_key": 0,
                         "missing_weather": int(t["temperature"].isna().sum()), "k": 1}])
    out["10_data_quality"] = (q10, ["k"])
    return out


def compare(name: str, got: pd.DataFrame, exp: pd.DataFrame, keys: list[str]) -> dict:
    if keys == ["k"]:
        got = got.assign(k=1)
    for k in keys:
        got[k] = got[k].astype(str)
        exp[k] = exp[k].astype(str)
    m = got.merge(exp, on=keys, suffixes=("_sql", "_pd"), how="outer", indicator=True)
    res = {"rows_sql": len(got), "rows_expected": len(exp), "unmatched_keys": int((m["_merge"] != "both").sum()),
           "exact_columns": {}, "approx_quantile_columns": {}}
    m = m[m["_merge"] == "both"]
    for c in exp.columns:
        if c in keys or f"{c}_sql" not in m:
            continue
        a, b = m[f"{c}_sql"].astype(float), m[f"{c}_pd"].astype(float)
        if c in APPROX:
            rel = (a - b).abs() / b.abs().clip(lower=1)
            res["approx_quantile_columns"][c] = {"max_rel_error": round(float(rel.max()), 4),
                                                 "median_rel_error": round(float(rel.median()), 4)}
        else:
            # SQL rounds to 1-4 decimals; allow half a unit of the coarsest rounding used (0.05)
            # or 1e-6 relative, whichever is larger.
            tol = np.maximum(0.051, 1e-6 * b.abs())
            bad = int(((a - b).abs() > tol).sum())
            res["exact_columns"][c] = {"mismatches": bad, "max_abs_diff": round(float((a - b).abs().max()), 6)}
    res["ok"] = res["unmatched_keys"] == 0 and all(v["mismatches"] == 0 for v in res["exact_columns"].values())
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sql-results", default="results/bigquery/emulator")
    ap.add_argument("--trips", default="data/processed/trips")
    args = ap.parse_args()
    t = pd.read_parquet(args.trips)
    exp = expected(t)
    report = {}
    for name, (e, keys) in exp.items():
        f = Path(args.sql_results) / f"{name}.csv"
        if not f.exists():
            report[name] = {"ok": False, "error": "missing result file"}
            continue
        report[name] = compare(name, pd.read_csv(f), e.copy(), keys)
    out = Path(args.sql_results) / "crosscheck_vs_pandas.json"
    out.write_text(json.dumps(report, indent=2))
    for k, v in report.items():
        approx = {c: x["max_rel_error"] for c, x in v.get("approx_quantile_columns", {}).items()}
        print(f"{k:28s} ok={v['ok']}  approx-quantile max rel err={approx}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
