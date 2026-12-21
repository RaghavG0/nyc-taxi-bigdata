"""Draw the architecture and data-flow diagrams used in the report (docs/figures/)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "docs" / "figures"
TEXT, TEXT2, LINE = "#191919", "#666666", "#9c9c9c"
FILL = {"orig": "#eef4fc", "new": "#fdf0e8", "store": "#f3f3f3"}
EDGE = {"orig": "#257de0", "new": "#f47230", "store": "#9c9c9c"}


def box(ax, x, y, w, h, title, body, kind):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                facecolor=FILL[kind], edgecolor=EDGE[kind], linewidth=1.6))
    ax.text(x + w / 2, y + h - 0.16, title, ha="center", va="top", fontsize=9.5, weight="bold", color=TEXT)
    ax.text(x + w / 2, y + h - 0.48, body, ha="center", va="top", fontsize=7.6, color=TEXT2, linespacing=1.35)


def arrow(ax, a, b, label=None):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12, color=LINE, linewidth=1.4))
    if label:
        ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + 0.08, label, ha="center", va="bottom", fontsize=7, color=TEXT2)


def architecture():
    fig, ax = plt.subplots(figsize=(11, 5.6), dpi=200)
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 5.6)
    ax.axis("off")
    box(ax, 0.1, 3.3, 1.9, 1.6, "Raw data", "train.csv\n1,458,644 trips\nCentral Park weather\n366 days", "store")
    box(ax, 2.5, 3.0, 2.7, 2.2, "PySpark processing", "explicit schema ingest\nnulls + de-duplication\noriginal filters\n"
        "time / space / weather features\nzone-hour congestion label\ndemand aggregates", "new")
    box(ax, 5.7, 3.3, 1.9, 1.6, "Parquet", "trips: 8 files,\nsorted by time (97 MB)\n5 aggregate tables", "store")
    box(ax, 8.1, 3.0, 2.8, 2.2, "BigQuery warehouse", "nyc_taxi.trips\nPARTITION BY pickup_date\n"
        "CLUSTER BY zone, hour, day_type\n10 SQL analyses\n+ job statistics", "new")
    box(ax, 5.4, 0.35, 2.5, 1.9, "Task 1 ML (original)", "same 26 features + split\nLinearRegression\n"
        "XGBoost + RandomizedSearchCV", "orig")
    box(ax, 2.3, 0.35, 2.6, 1.9, "Pandas reference", "notebook cells 4/6/14\nas functions\n"
        "record-level comparison\n(34 columns, join on id)", "orig")
    box(ax, 8.4, 0.35, 2.5, 1.9, "Benchmark", "Pandas vs PySpark\nload, clean, features,\nwindow, aggregate, write\n"
        "fresh process per run", "new")
    arrow(ax, (2.0, 4.1), (2.5, 4.1))
    arrow(ax, (5.2, 4.1), (5.7, 4.1))
    arrow(ax, (7.6, 4.1), (8.1, 4.1), "load job")
    arrow(ax, (6.65, 3.3), (6.65, 2.25))
    ax.text(6.73, 2.75, "read Parquet", fontsize=7, color=TEXT2, va="center")
    arrow(ax, (4.9, 1.3), (5.4, 1.3))
    ax.annotate("", xy=(3.6, 2.25), xytext=(3.6, 3.0),
                arrowprops=dict(arrowstyle="<|-|>", color=LINE, lw=1.4, linestyle=(0, (3, 2))))
    ax.text(3.68, 2.62, "same definitions\n(nyctaxi.definitions)", fontsize=7, color=TEXT2, va="center")
    for kind, label, x in (("orig", "original logic (preserved)", 0.15), ("new", "new Big Data components", 2.9),
                           ("store", "data at rest", 5.65)):
        ax.add_patch(FancyBboxPatch((x, 5.25), 0.22, 0.18, boxstyle="round,pad=0.01", facecolor=FILL[kind],
                                    edgecolor=EDGE[kind]))
        ax.text(x + 0.32, 5.34, label, fontsize=8, va="center", color=TEXT)
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "architecture.png")
    plt.close(fig)


def spark_flow():
    steps = [
        ("read_trips", "explicit schema,\nsource_row"),
        ("nulls + dedupe", "dropna, row_number\nper content key"),
        ("original filters", "duration, passengers,\nbounding box"),
        ("trip features", "hour/day/month, haversine,\nspeed filter, zone, direction"),
        ("weather join", "broadcast on\npickup_date"),
        ("congestion label", "rank within\nzone-hour"),
        ("write", "Parquet trips +\naggregates"),
    ]
    fig, ax = plt.subplots(figsize=(11, 1.9), dpi=200)
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 1.9)
    ax.axis("off")
    w, gap = 1.36, 0.2
    for i, (t, b) in enumerate(steps):
        x = 0.1 + i * (w + gap)
        box(ax, x, 0.25, w, 1.4, t, b, "new")
        if i:
            arrow(ax, (x - gap, 0.95), (x, 0.95))
    fig.tight_layout()
    fig.savefig(OUT / "spark_flow.png")
    plt.close(fig)


if __name__ == "__main__":
    architecture()
    spark_flow()
    print("figures ->", OUT)
