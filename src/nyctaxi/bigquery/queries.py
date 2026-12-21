"""Run the analytical SQL in ``sql/`` against BigQuery and record job statistics.

For every query: a dry run (estimated bytes, real BigQuery only), then the real
run with the query cache disabled. Saved per query: result rows (CSV) and job
statistics (bytes processed/billed, slot-ms, elapsed time, cache hit).

``--demo-storage`` adds two measured experiments on real BigQuery:

* partition pruning: dry-run bytes for the same aggregate over the full table
  vs one month (``pickup_date`` filter);
* clustering: actual bytes processed for a single-zone query on the clustered
  ``trips`` table vs an unclustered copy (dry runs ignore clustering, so the
  query must run to show the effect).

Run:  python -m nyctaxi.bigquery.queries [--demo-storage]
"""

from __future__ import annotations

import argparse
import json
import logging
import string
import time
from pathlib import Path

from nyctaxi.bigquery.client import BigQueryUnavailable, BQContext, get_context
from nyctaxi.config import REPO_ROOT, load_settings, setup_logging

log = logging.getLogger(__name__)

SQL_DIR = REPO_ROOT / "sql"
DEFAULT_PARAMS = {"START_DATE": "2016-01-01", "END_DATE": "2016-06-30"}


def render(sql_text: str, **params) -> str:
    """Substitute ``${NAME}`` placeholders; unknown placeholders raise KeyError."""
    return string.Template(sql_text).substitute(**params)


def list_queries(sql_dir: Path = SQL_DIR) -> list[Path]:
    return sorted(p for p in sql_dir.glob("[0-9][0-9]_*.sql"))


def _job_stats(job) -> dict:
    elapsed = (job.ended - job.started).total_seconds() if job.ended and job.started else None
    return {
        "job_id": job.job_id,
        "total_bytes_processed": job.total_bytes_processed,
        "total_bytes_billed": job.total_bytes_billed,
        "slot_millis": job.slot_millis,
        "cache_hit": job.cache_hit,
        "server_elapsed_s": elapsed,
    }


def dry_run_bytes(ctx: BQContext, sql: str) -> int | None:
    if ctx.emulator:
        return None  # the emulator does not estimate bytes
    from google.cloud import bigquery

    job = ctx.client.query(sql, job_config=bigquery.QueryJobConfig(dry_run=True, use_query_cache=False))
    return job.total_bytes_processed


def run_query(ctx: BQContext, sql: str):
    from google.cloud import bigquery

    t0 = time.perf_counter()
    # The emulator reports SQL errors as HTTP 500, which the client would retry
    # forever; disable retries there so errors surface immediately.
    kw = {"retry": None, "job_retry": None} if ctx.emulator else {}
    job = ctx.client.query(sql, job_config=bigquery.QueryJobConfig(use_query_cache=False), **kw)
    df = job.result(**({"retry": None} if ctx.emulator else {})).to_dataframe(create_bqstorage_client=False)
    stats = _job_stats(job)
    stats["client_elapsed_s"] = round(time.perf_counter() - t0, 3)
    stats["rows_returned"] = len(df)
    return df, stats


def run_all(ctx: BQContext, trips_table: str, out_dir: Path, params: dict | None = None) -> list[dict]:
    params = {**DEFAULT_PARAMS, **(params or {}), "TRIPS": ctx.table_id(trips_table)}
    out_dir.mkdir(parents=True, exist_ok=True)
    all_stats = []
    for path in list_queries():
        sql = render(path.read_text(), **params)
        name = path.stem
        try:
            est = dry_run_bytes(ctx, sql)
            df, stats = run_query(ctx, sql)
            df.to_csv(out_dir / f"{name}.csv", index=False)
            stats.update({"query": name, "dry_run_bytes": est, "status": "ok"})
        except Exception as exc:  # keep going; record the failure honestly
            log.error("%s failed: %s", name, exc)
            stats = {"query": name, "status": "error", "error": str(exc)[:500]}
        log.info("%s", stats)
        all_stats.append(stats)
    return all_stats


def storage_demo(ctx: BQContext, trips_table: str) -> dict:
    """Measured partition-pruning and clustering effects (real BigQuery only).

    With the partitioned layout, partition pruning is shown with dry-run byte
    estimates (exact for partition filters). With the unpartitioned layout used in
    the BigQuery sandbox, the date is the first clustering column; dry runs do not
    reflect block pruning, so the date filters are executed and their processed
    bytes compared with an unclustered copy.
    """
    if ctx.emulator:
        return {"skipped": "emulator does not implement partition pruning, clustering or byte accounting"}
    trips = ctx.table_id(trips_table)
    unclustered = ctx.table_id(trips_table + "_unclustered")
    table = ctx.client.get_table(trips)
    partitioned = table.time_partitioning is not None
    agg = "SELECT COUNT(*) AS trips, AVG(trip_duration) AS avg_dur FROM `{t}`"
    month_f = " WHERE pickup_date BETWEEN '2016-03-01' AND '2016-03-31'"
    day_f = " WHERE pickup_date = '2016-03-14'"
    res = {
        "layout": "partitioned" if partitioned else "clustered (no partitions)",
        "clustering_fields": table.clustering_fields,
    }

    # unclustered copy with the same partitioning (only clustering differs)
    part_clause = f" PARTITION BY {table.time_partitioning.field}" if partitioned else ""
    # drop first: CREATE OR REPLACE cannot change the partitioning of an existing table
    ctx.client.delete_table(unclustered, not_found_ok=True)
    ctx.client.query(f"CREATE OR REPLACE TABLE `{unclustered}`{part_clause} AS SELECT * FROM `{trips}`").result()

    def bytes_run(sql):
        return run_query(ctx, sql)[1]["total_bytes_processed"]

    if partitioned:
        full = dry_run_bytes(ctx, agg.format(t=trips))
        month = dry_run_bytes(ctx, agg.format(t=trips) + month_f)
        day = dry_run_bytes(ctx, agg.format(t=trips) + day_f)
        res["partition_pruning"] = {
            "full_table_dry_run_bytes": full,
            "one_month_dry_run_bytes": month,
            "one_day_dry_run_bytes": day,
            "month_fraction": round(month / full, 4) if full else None,
            "day_fraction": round(day / full, 4) if full else None,
        }
    else:
        rows = {}
        for label, where in (("full_table", ""), ("one_month", month_f), ("one_day", day_f)):
            rows[label] = {
                "clustered_bytes_processed": bytes_run(agg.format(t=trips) + where),
                "unclustered_bytes_processed": bytes_run(agg.format(t=unclustered) + where),
            }
        res["date_filter_block_pruning"] = {
            **rows,
            "note": "no partitions; pruning comes from clustering on pickup_date (executed queries, not dry runs)",
        }

    zone_q = (
        "SELECT pickup_hour, COUNT(*) AS trips, AVG(trip_duration) AS avg_dur FROM `{t}` "
        "WHERE pickup_zone = '40.75_-73.99' GROUP BY pickup_hour"
    )
    _, s_cl = run_query(ctx, zone_q.format(t=trips))
    _, s_un = run_query(ctx, zone_q.format(t=unclustered))
    res["clustering"] = {
        "query": zone_q.format(t="<table>"),
        "clustered_bytes_processed": s_cl["total_bytes_processed"],
        "unclustered_bytes_processed": s_un["total_bytes_processed"],
        "clustered_bytes_billed": s_cl["total_bytes_billed"],
        "unclustered_bytes_billed": s_un["total_bytes_billed"],
        "clustered_slot_ms": s_cl["slot_millis"],
        "unclustered_slot_ms": s_un["slot_millis"],
        "note": "BigQuery bills at least 10 MB per table referenced; bytes_processed shows the scan difference.",
    }
    return res


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start-date", default=DEFAULT_PARAMS["START_DATE"])
    ap.add_argument("--end-date", default=DEFAULT_PARAMS["END_DATE"])
    ap.add_argument("--demo-storage", action="store_true")
    ap.add_argument("--out-dir", help="default results/bigquery/<real|emulator>")
    ap.add_argument("--print-sql", action="store_true", help="only print rendered SQL (no connection needed)")
    args = ap.parse_args(argv)
    setup_logging()
    s = load_settings()
    params = {"START_DATE": args.start_date, "END_DATE": args.end_date}
    if args.print_sql:
        table = f"{s.bigquery.project or 'YOUR_PROJECT'}.{s.bigquery.dataset}.{s.bigquery.trips_table}"
        for p in list_queries():
            print(f"-- {p.name}\n{render(p.read_text(), TRIPS=table, **params)};\n")
        return
    try:
        ctx = get_context(s.bigquery)
    except BigQueryUnavailable as exc:
        raise SystemExit(f"BigQuery stage skipped: {exc}")
    out_dir = Path(args.out_dir or Path(s.results_dir) / "bigquery" / ("emulator" if ctx.emulator else "real"))
    stats = run_all(ctx, s.bigquery.trips_table, out_dir, params)
    summary = {"emulator": ctx.emulator, "project": ctx.project, "dataset": ctx.dataset, "queries": stats}
    if args.demo_storage:
        try:
            summary["storage_demo"] = storage_demo(ctx, s.bigquery.trips_table)
        except Exception as exc:  # the ten queries already ran; keep their results
            log.error("storage demo failed: %s", exc)
            summary["storage_demo"] = {"status": "error", "error": str(exc)[:500]}
    (out_dir / "query_stats.json").write_text(json.dumps(summary, indent=2, default=str))
    ok = sum(1 for q in stats if q["status"] == "ok")
    print(f"{ok}/{len(stats)} queries succeeded -> {out_dir}")
    if ok != len(stats):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
