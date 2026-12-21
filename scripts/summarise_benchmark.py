"""Summarise results/benchmark/benchmark_results.json into tables and two PNG charts.

Medians over repetitions. Synthetic (replicated) datasets are labelled as such
in every table and chart.

    python scripts/summarise_benchmark.py [--in results/benchmark/benchmark_results.json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

STAGES = ["load", "clean", "features", "window", "aggregate", "write"]
COLORS = {"pandas": "#257de0", "spark": "#f47230"}  # categorical slots 1-2 (validated default palette)
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def load(path: Path) -> tuple[dict, pd.DataFrame]:
    payload = json.loads(path.read_text())
    rows = []
    for r in payload["runs"]:
        base = {k: r.get(k) for k in ("engine", "scale", "rep", "input_rows", "synthetic", "input_mb", "status",
                                      "total_s", "peak_mem_mb", "spark_startup_s", "wall_s_incl_startup")}
        for s in STAGES:
            base[f"{s}_s"] = (r.get("stage_s") or {}).get(s)
        parts = r.get("spark_shuffle_partitions")
        if r.get("engine") == "spark" and parts not in (None, 16):
            base["engine"] = f"spark ({parts} shuffle partitions)"
        rows.append(base)
    return payload["environment"], pd.DataFrame(rows)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    ok = df[df["status"] == "ok"]
    cols = ["total_s", "peak_mem_mb", "spark_startup_s"] + [f"{s}_s" for s in STAGES]
    g = ok.groupby(["scale", "engine", "input_rows", "synthetic", "input_mb"], as_index=False)
    med = g[cols].median()
    med["runs"] = g.size()["size"].values
    med["min_total_s"] = g["total_s"].min()["total_s"].values
    med["max_total_s"] = g["total_s"].max()["total_s"].values
    failed = df[df["status"] != "ok"][["scale", "engine", "input_rows", "synthetic", "status"]]
    return med.sort_values(["input_rows", "engine"]), failed


def to_markdown(env: dict, med: pd.DataFrame, failed: pd.DataFrame) -> str:
    lines = ["# Pandas vs PySpark benchmark (generated)", "", "## Environment", ""]
    lines += [f"- **{k}**: {v}" for k, v in env.items()]
    lines += ["", "## Total time and peak memory (median of runs)", "",
              "| dataset | rows | synthetic | engine | runs | total s (min-max) | Spark startup s | peak memory MB (RssAnon) |",
              "|---|---:|---|---|---:|---:|---:|---:|"]
    for _, r in med.iterrows():
        start = "" if pd.isna(r["spark_startup_s"]) else f"{r['spark_startup_s']:.1f}"
        lines.append(
            f"| {r['scale']} | {int(r['input_rows']):,} | {'yes' if r['synthetic'] else 'no'} | {r['engine']} | {int(r['runs'])} "
            f"| {r['total_s']:.2f} ({r['min_total_s']:.2f}-{r['max_total_s']:.2f}) | {start} | {r['peak_mem_mb']:.0f} |"
        )
    lines += ["", "## Stage times in seconds (median)", "",
              "| dataset | engine | " + " | ".join(STAGES) + " |", "|---|---|" + "---:|" * len(STAGES)]
    for _, r in med.iterrows():
        lines.append(f"| {r['scale']} | {r['engine']} | " + " | ".join(f"{r[f'{s}_s']:.2f}" for s in STAGES) + " |")
    lines += ["", "## Speed ratio (Pandas total / Spark total; >1 means Spark faster)", "",
              "| dataset | rows | ratio |", "|---|---:|---:|"]
    piv = med.pivot_table(index=["scale", "input_rows"], columns="engine", values="total_s").reset_index()
    piv = piv.sort_values("input_rows")
    for _, r in piv.iterrows():
        if "pandas" in piv and "spark" in piv and pd.notna(r.get("pandas")) and pd.notna(r.get("spark")):
            lines.append(f"| {r['scale']} | {int(r['input_rows']):,} | {r['pandas'] / r['spark']:.2f} |")
    if len(failed):
        lines += ["", "## Runs that did not finish", "", "| dataset | engine | rows | status |", "|---|---|---:|---|"]
        for _, r in failed.iterrows():
            lines.append(f"| {r['scale']} | {r['engine']} | {int(r['input_rows']):,} | {r['status']} |")
    return "\n".join(lines) + "\n"


def plot(med: pd.DataFrame, out_dir: Path, failed: pd.DataFrame | None = None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT2,
                         "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.edgecolor": GRID})

    # 1) scaling: total time vs rows (log-log), real = filled, synthetic = hollow
    fig, ax = plt.subplots(figsize=(7.5, 4.4), dpi=200)
    med = med.assign(engine=med["engine"].str.replace(r" \(.*", "", regex=True))
    for eng in ("pandas", "spark"):
        d = med[med["engine"] == eng].sort_values("input_rows")
        if d.empty:
            continue
        ax.plot(d["input_rows"] / 1e6, d["total_s"], color=COLORS[eng], lw=2, zorder=2)
        real, syn = d[~d["synthetic"]], d[d["synthetic"]]
        ax.scatter(real["input_rows"] / 1e6, real["total_s"], s=64, color=COLORS[eng], edgecolor="white",
                   linewidth=2, zorder=3)
        ax.scatter(syn["input_rows"] / 1e6, syn["total_s"], s=64, facecolor="white", edgecolor=COLORS[eng],
                   linewidth=2, zorder=3)
        last = d.iloc[-1]
        off = (8, -14) if eng == "pandas" else (8, 0)
        ax.annotate("Pandas" if eng == "pandas" else "PySpark (local[*])", (last["input_rows"] / 1e6, last["total_s"]),
                    xytext=off, textcoords="offset points", va="center", color=TEXT, fontsize=10)
    # runs that did not finish: mark where Pandas ran out of memory
    if failed is not None and len(failed):
        oom = failed[failed["engine"] == "pandas"]
        if len(oom):
            first = oom["input_rows"].min() / 1e6
            ax.axvline(first, color=COLORS["pandas"], lw=1, ls=(0, (1, 2)), zorder=1)
            from matplotlib.transforms import blended_transform_factory

            ax.text(first, 0.04, " Pandas: out of memory\n (12 GB cap) from 16x",
                    transform=blended_transform_factory(ax.transData, ax.transAxes),
                    color=TEXT, fontsize=8, va="bottom", ha="left")
    real_max = med[~med["synthetic"]]["input_rows"].max() / 1e6
    ax.axvline(real_max, color=TEXT2, lw=1, ls=(0, (3, 3)), zorder=1)
    ax.text(real_max, ax.get_ylim()[1], "  real data ends (1.46 M rows)\n  hollow = replicated (synthetic)",
            va="top", ha="left", color=TEXT2, fontsize=8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("input rows (millions, log scale)")
    ax.set_ylabel("total workload time, s (log scale)")
    ax.grid(True, which="major", color=GRID, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title("End-to-end processing time, median of runs", loc="left", color=TEXT, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_dir / "benchmark_scaling.png")
    plt.close(fig)

    # 2) stage breakdown on the full real dataset (small multiples: one panel per engine, shared axis)
    full = med[med["scale"] == "real_1.0"].set_index("engine")
    if len(full) == 2:
        fig, ax = plt.subplots(figsize=(7.5, 3.6), dpi=200)
        y = range(len(STAGES))
        h = 0.38
        for i, eng in enumerate(("pandas", "spark")):
            vals = [full.loc[eng, f"{s}_s"] for s in STAGES]
            pos = [p + (i - 0.5) * (h + 0.04) for p in y]
            ax.barh(pos, vals, height=h, color=COLORS[eng], edgecolor="white", linewidth=2)
            for p, v in zip(pos, vals):
                ax.text(v, p, f" {v:.1f}s", va="center", fontsize=8, color=TEXT)
        ax.set_yticks(list(y), STAGES)
        ax.invert_yaxis()
        ax.set_xlabel("seconds (median, full real dataset 1,458,644 rows)")
        ax.grid(True, axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        from matplotlib.patches import Patch

        ax.legend(handles=[Patch(color=COLORS["pandas"], label="Pandas"), Patch(color=COLORS["spark"], label="PySpark")],
                  frameon=False, loc="lower right")
        ax.set_title("Where the time goes, by stage", loc="left", color=TEXT, fontsize=11)
        fig.tight_layout()
        fig.savefig(out_dir / "benchmark_stages.png")
        plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="results/benchmark/benchmark_results.json")
    args = ap.parse_args()
    path = Path(args.inp)
    env, df = load(path)
    med, failed = summarise(df)
    out_dir = path.parent
    (out_dir / "summary.md").write_text(to_markdown(env, med, failed))
    med.to_csv(out_dir / "summary.csv", index=False)
    plot(med, out_dir, failed)
    print((out_dir / "summary.md").read_text())


if __name__ == "__main__":
    main()
