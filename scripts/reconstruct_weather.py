"""Rebuild ``weather_data_nyc_centralpark_2016.csv`` from NOAA GHCN-Daily.

The original notebook used the Kaggle file
``weather_data_nyc_centralpark_2016.csv`` (Central Park, NY, 2016). That file is
itself a reformatting of NOAA GHCN-Daily station USW00094728 (NY Central Park).
Kaggle is not reachable from every environment, so this script rebuilds the
same file from NOAA's public copy on AWS Open Data:

    https://noaa-ghcn-pds.s3.amazonaws.com/csv/by_station/USW00094728.csv

Output format matches the Kaggle file the notebook expects:
    date                 d-m-YYYY (parsed with dayfirst=True in the notebook)
    maximum temperature  integer °F
    minimum temperature  integer °F
    average temperature  (max + min) / 2, °F
    precipitation        inches, 2 decimals, "T" for trace
    snow fall            inches, 1 decimal, "T" for trace
    snow depth           inches, integer, "T" for trace

If you have the original Kaggle CSV, use it instead; ``scripts/download_data.sh``
prefers it when present. The reconstruction was checked against the first rows
the original notebook printed (1-5 Jan 2016) and matches them exactly.

Usage:
    python scripts/reconstruct_weather.py --ghcn data/raw/USW00094728.csv \
        --out data/raw/weather_data_nyc_centralpark_2016.csv
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from datetime import date, timedelta

ELEMENTS = {"TMAX", "TMIN", "PRCP", "SNOW", "SNWD"}


def c_tenths_to_f(v: int) -> int:
    f = v / 10.0 * 9.0 / 5.0 + 32.0
    return int(math.floor(f + 0.5))  # NOAA LCD rounding: half up


def fmt_amount(value_mm: float | None, flag: str, mm_per_unit: float, decimals: int) -> str:
    if flag == "T":
        return "T"
    if value_mm is None:
        return ""
    inches = value_mm / mm_per_unit
    if decimals == 0:
        return str(int(math.floor(inches + 0.5)))
    return f"{inches:.{decimals}f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ghcn", required=True, help="GHCN by_station CSV for USW00094728")
    ap.add_argument("--out", required=True)
    ap.add_argument("--year", type=int, default=2016)
    args = ap.parse_args()

    rows: dict[str, dict[str, tuple[int, str]]] = defaultdict(dict)
    prefix = str(args.year)
    with open(args.ghcn, newline="") as fh:
        for rec in csv.DictReader(fh):
            if not rec["DATE"].startswith(prefix) or rec["ELEMENT"] not in ELEMENTS:
                continue
            if rec["Q_FLAG"]:  # failed NOAA quality check -> treat as missing
                continue
            rows[rec["DATE"]][rec["ELEMENT"]] = (int(rec["DATA_VALUE"]), rec["M_FLAG"])

    out_rows = []
    d = date(args.year, 1, 1)
    while d.year == args.year:
        key = d.strftime("%Y%m%d")
        r = rows.get(key, {})
        if "TMAX" not in r or "TMIN" not in r:
            raise SystemExit(f"missing temperature for {key}")
        tmax = c_tenths_to_f(r["TMAX"][0])
        tmin = c_tenths_to_f(r["TMIN"][0])
        prcp = r.get("PRCP", (None, ""))
        snow = r.get("SNOW", (None, ""))
        snwd = r.get("SNWD", (None, ""))
        out_rows.append(
            {
                "date": f"{d.day}-{d.month}-{d.year}",
                "maximum temperature": tmax,
                "minimum temperature": tmin,
                "average temperature": (tmax + tmin) / 2.0,
                # PRCP is tenths of mm; SNOW and SNWD are mm.
                "precipitation": fmt_amount(None if prcp[0] is None else prcp[0] / 10.0, prcp[1], 25.4, 2),
                "snow fall": fmt_amount(snow[0], snow[1], 25.4, 1),
                "snow depth": fmt_amount(snwd[0], snwd[1], 25.4, 0),
            }
        )
        d += timedelta(days=1)

    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    print(f"wrote {len(out_rows)} days to {args.out}")


if __name__ == "__main__":
    main()
