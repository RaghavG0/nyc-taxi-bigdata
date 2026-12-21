"""Charts from the real BigQuery run (results/bigquery/real) for the report.

    python scripts/plot_bigquery_results.py [--results results/bigquery/real] [--out docs/figures]

Writes bq_bytes_per_query.png, bq_daily_volume.png and bq_hourly_weekday_weekend.png.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

SLOT1, SLOT2 = "#257de0", "#f47230"  # categorical slots 1-2 (same palette as the benchmark charts)
TEXT, TEXT2, GRID, MUTED = "#191919", "#666666", "#e6e6e6", "#b3b3b3"


def _style():
    plt.rcParams.update({
        "font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
        "ytick.color": TEXT2, "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
    })


def bytes_per_query(stats: dict, table_bytes: int, out: Path) -> None:
    q = pd.DataFrame(stats["queries"])
    q = q[q["status"] == "ok"].copy()
    q["mb"] = q["total_bytes_processed"] / 1e6
    q["pct"] = 100 * q["total_bytes_processed"] / table_bytes
    q["label"] = q["query"].str.replace("_", " ", n=1).str.replace("_", " ")
    q = q.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 3.8), dpi=200)
    ax.barh(q["label"], q["mb"], color=SLOT1, height=0.6, edgecolor="white", linewidth=2)
    for y, (mb, pct) in enumerate(zip(q["mb"], q["pct"])):
        ax.text(mb, y, f" {mb:.0f} MB ({pct:.0f}%)", va="center", fontsize=8, color=TEXT)
    ax.set_xlim(0, q["mb"].max() * 1.3)
    ax.set_xlabel("bytes processed per query (MB)")
    ax.grid(True, axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.set_title(f"Bytes processed per query; % of the {table_bytes / 1e6:.0f} MB trips table",
                 loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "bq_bytes_per_query.png")
    plt.close(fig)


def daily_volume(d: pd.DataFrame, out: Path) -> None:
    d = d.copy()
    d["pickup_date"] = pd.to_datetime(d["pickup_date"])
    fig, ax = plt.subplots(figsize=(7.5, 3.4), dpi=200)
    ax.plot(d["pickup_date"], d["trips"], color=MUTED, lw=1.2)
    ax.plot(d["pickup_date"], d["trips_7d_avg"], color=SLOT1, lw=2)
    last = d.iloc[-1]
    ax.annotate("7-day average", (last["pickup_date"], last["trips_7d_avg"]), xytext=(6, 0),
                textcoords="offset points", va="center", fontsize=9, color=TEXT)
    peak = d.loc[d["trips"].idxmax()]
    ax.annotate("daily trips", (peak["pickup_date"], peak["trips"]), xytext=(0, 8),
                textcoords="offset points", ha="center", fontsize=9, color=TEXT2)
    low = d.loc[d["trips"].idxmin()]
    ax.annotate(f"{low['pickup_date']:%d %b}: {int(low['trips']):,}", (low["pickup_date"], low["trips"]),
                xytext=(8, 0), textcoords="offset points", va="center", fontsize=8, color=TEXT2)
    ax.set_ylabel("trips per day")
    ax.set_ylim(0, d["trips"].max() * 1.12)
    ax.grid(True, axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlim(d["pickup_date"].min(), d["pickup_date"].max() + pd.Timedelta(days=22))
    ax.set_title("Daily cleaned trips, Jan-Jun 2016 (query 01)", loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "bq_daily_volume.png")
    plt.close(fig)


def hourly_weekday_weekend(h: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 3.4), dpi=200)
    # direct labels where the two lines are far apart: weekday at its evening peak, weekend at midnight
    for col, color, name, hour, off, ha in (
        ("weekday_trips_per_day", SLOT1, "weekday", 19, (0, 9), "center"),
        ("weekend_trips_per_day", SLOT2, "weekend", 0, (8, 4), "left"),
    ):
        ax.plot(h["pickup_hour"], h[col], color=color, lw=2, marker="o", ms=4, markeredgecolor="white")
        y = h.loc[h["pickup_hour"] == hour, col].iloc[0]
        ax.annotate(name, (hour, y), xytext=off, textcoords="offset points", ha=ha, fontsize=9, color=TEXT)
    ax.set_xticks(range(0, 24, 3))
    ax.set_xlim(-0.5, 23.5)
    ax.set_xlabel("pickup hour")
    ax.set_ylabel("trips per day in that hour")
    ax.set_ylim(0)
    ax.grid(True, axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_title("Trips by hour, weekday vs weekend (query 04)", loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "bq_hourly_weekday_weekend.png")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results/bigquery/real")
    ap.add_argument("--out", default="docs/figures")
    a = ap.parse_args()
    res, out = Path(a.results), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    _style()
    stats = json.loads((res / "query_stats.json").read_text())
    load = json.loads((res / "load_stats.json").read_text())
    bytes_per_query(stats, load["trips"]["bytes_in_table"], out)
    daily_volume(pd.read_csv(res / "01_daily_trip_volume.csv"), out)
    hourly_weekday_weekend(pd.read_csv(res / "04_weekday_vs_weekend.csv"), out)
    print(f"wrote 3 charts to {out}")


if __name__ == "__main__":
    main()
