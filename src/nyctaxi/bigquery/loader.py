"""Load the Spark output (Parquet) into BigQuery.

Three load paths, chosen automatically:

1. ``--gcs-uri gs://bucket/prefix`` (recommended for the full table): upload the
   Parquet files to GCS yourself (``gsutil -m cp``), then one load job reads
   ``gs://.../*.parquet``. Load jobs from GCS are free of charge.
2. local Parquet files (default with real BigQuery): one load job per file,
   first file WRITE_TRUNCATE, the rest WRITE_APPEND.
3. emulator: the open-source emulator cannot ingest Parquet, so files are
   converted to newline-delimited JSON in chunks. Only used when
   ``BQ_EMULATOR_HOST`` is set.

After loading, the table row count is compared with the Parquet row count and
the load fails if they differ.

Run:  python -m nyctaxi.bigquery.loader            (see --help)
"""

from __future__ import annotations

import argparse
import glob
import io
import json
import logging
import time
from pathlib import Path

from nyctaxi.bigquery.client import (
    BigQueryUnavailable,
    BQContext,
    PartitionExpirationError,
    blocking_partition_expiration_days,
    check_partition_expiration,
    ensure_dataset,
    get_context,
)
from nyctaxi.bigquery.schema import (
    TABLE_LAYOUTS,
    TRIPS_CLUSTERING,
    TRIPS_CLUSTERING_UNPARTITIONED,
    TRIPS_PARTITION_FIELD,
    trips_schema,
)
from nyctaxi.config import load_settings, setup_logging

log = logging.getLogger(__name__)

OLDEST_PARTITION = "2016-01-01"  # first pickup date in the dataset

AGGREGATE_TABLES = ["zone_demand", "hourly_demand", "hour_of_week_demand", "zone_hour_demand", "daily_weather_demand"]


def parquet_files(directory: str) -> list[str]:
    files = sorted(glob.glob(str(Path(directory) / "*.parquet")))
    if not files:
        raise FileNotFoundError(f"no Parquet files in {directory}; run the Spark pipeline first")
    return files


def parquet_row_count(files: list[str]) -> int:
    import pyarrow.parquet as pq

    return sum(pq.ParquetFile(f).metadata.num_rows for f in files)


def resolve_layout(ctx: BQContext, requested: str) -> str:
    """Pick the trips table layout: "partitioned" or "clustered" (no partitions)."""
    if requested not in TABLE_LAYOUTS:
        raise ValueError(f"BQ_TABLE_LAYOUT must be one of {TABLE_LAYOUTS}, got {requested!r}")
    if requested == "partitioned":
        check_partition_expiration(ctx, OLDEST_PARTITION)
        return "partitioned"
    if requested == "clustered":
        return "clustered"
    exp_days = blocking_partition_expiration_days(ctx, OLDEST_PARTITION)
    if exp_days is None:
        return "partitioned"
    log.warning(
        "dataset %s.%s expires partitions after %d days (BigQuery sandbox default), which would drop "
        "every 2016 partition; using the unpartitioned layout clustered by %s instead. "
        "Link billing and clear the dataset defaults to get date partitions (docs/reproduction.md 6a).",
        ctx.project, ctx.dataset, exp_days, ", ".join(TRIPS_CLUSTERING_UNPARTITIONED),
    )
    return "clustered"


def create_trips_table(ctx: BQContext, table: str, replace: bool = False, layout: str = "partitioned"):
    from google.cloud import bigquery

    table_id = ctx.table_id(table)
    if replace:
        ctx.client.delete_table(table_id, not_found_ok=True)
    t = bigquery.Table(table_id, schema=trips_schema())
    if layout == "partitioned":
        t.time_partitioning = bigquery.TimePartitioning(
            type_=bigquery.TimePartitioningType.DAY, field=TRIPS_PARTITION_FIELD
        )
        t.clustering_fields = TRIPS_CLUSTERING
    else:
        t.clustering_fields = TRIPS_CLUSTERING_UNPARTITIONED
    t.description = "Cleaned NYC yellow taxi trips (2016-01..06) produced by the PySpark pipeline"
    t = ctx.client.create_table(t, exists_ok=True)
    log.info("table %s: partition=%s cluster=%s", table_id, t.time_partitioning, t.clustering_fields)
    return t


def _json_chunks(files: list[str], chunk_rows: int = 20_000):
    """Yield NDJSON byte buffers (emulator path; small chunks because the
    emulator mishandles multi-chunk resumable uploads)."""
    import pyarrow.parquet as pq

    for f in files:
        pf = pq.ParquetFile(f)
        for batch in pf.iter_batches(batch_size=chunk_rows):
            df = batch.to_pandas()
            for c in df.columns:
                if str(df[c].dtype).startswith("datetime64"):
                    df[c] = df[c].dt.strftime("%Y-%m-%dT%H:%M:%S")
                elif c.endswith("_date") or c == "pickup_date":
                    df[c] = df[c].astype(str)
            yield io.BytesIO(df.to_json(orient="records", lines=True, double_precision=15).encode())


def load_table(
    ctx: BQContext,
    table: str,
    files: list[str] | None = None,
    gcs_uri: str | None = None,
    schema=None,
    partition_field: str | None = None,
    clustering: list[str] | None = None,
) -> dict:
    """Load Parquet into ``table`` (replacing its contents). Returns load statistics."""
    from google.cloud import bigquery

    table_id = ctx.table_id(table)
    t0 = time.perf_counter()
    jobs = []

    def cfg(disposition, fmt="PARQUET"):
        c = bigquery.LoadJobConfig(source_format=fmt, write_disposition=disposition)
        if schema is not None:
            c.schema = schema
        if partition_field:
            c.time_partitioning = bigquery.TimePartitioning(field=partition_field)
        if clustering:
            c.clustering_fields = clustering
        if fmt == "PARQUET":
            c.parquet_options = bigquery.format_options.ParquetOptions()
            c.parquet_options.enable_list_inference = True
        return c

    if gcs_uri:
        uri = gcs_uri.rstrip("/") + "/*.parquet"
        job = ctx.client.load_table_from_uri(uri, table_id, job_config=cfg("WRITE_TRUNCATE"))
        job.result()
        jobs.append(job)
    elif ctx.emulator:
        for i, buf in enumerate(_json_chunks(files)):
            job = ctx.client.load_table_from_file(
                buf, table_id, job_config=cfg("WRITE_TRUNCATE" if i == 0 else "WRITE_APPEND", "NEWLINE_DELIMITED_JSON")
            )
            job.result()
            jobs.append(job)
    else:
        for i, f in enumerate(files):
            with open(f, "rb") as fh:
                job = ctx.client.load_table_from_file(
                    fh, table_id, job_config=cfg("WRITE_TRUNCATE" if i == 0 else "WRITE_APPEND")
                )
            job.result()
            jobs.append(job)

    t = ctx.client.get_table(table_id)
    stats = {
        "table": table_id,
        "jobs": len(jobs),
        "rows_in_table": t.num_rows,
        "bytes_in_table": t.num_bytes,
        "partitioning": str(t.time_partitioning) if t.time_partitioning else None,
        "clustering": t.clustering_fields,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "emulator": ctx.emulator,
    }
    if files is not None:
        expected = parquet_row_count(files)
        stats["rows_in_parquet"] = expected
        if t.num_rows != expected:
            hint = ""
            if t.time_partitioning is not None and t.time_partitioning.expiration_ms:
                hint = (
                    f" (the table expires partitions after {int(t.time_partitioning.expiration_ms) // 86_400_000}"
                    " days, so old partitions were dropped; see docs/reproduction.md section 6a)"
                )
            raise RuntimeError(f"{table_id}: loaded {t.num_rows} rows but Parquet has {expected}{hint}")
    log.info("loaded %s", stats)
    return stats


def run(processed_dir: str, gcs_uri: str | None = None, include_aggregates: bool = True, settings=None) -> dict:
    s = settings or load_settings()
    ctx = get_context(s.bigquery)
    ensure_dataset(ctx)
    layout = resolve_layout(ctx, s.bigquery.table_layout)
    partitioned = layout == "partitioned"
    create_trips_table(ctx, s.bigquery.trips_table, replace=True, layout=layout)
    trips_files = None if gcs_uri else parquet_files(str(Path(processed_dir) / "trips"))
    out = {
        "trips": load_table(
            ctx,
            s.bigquery.trips_table,
            files=trips_files,
            gcs_uri=gcs_uri,
            schema=trips_schema(),
            partition_field=TRIPS_PARTITION_FIELD if partitioned else None,
            clustering=TRIPS_CLUSTERING if partitioned else TRIPS_CLUSTERING_UNPARTITIONED,
        )
    }
    out["trips"]["layout"] = layout
    if include_aggregates:
        for name in AGGREGATE_TABLES:
            files = parquet_files(str(Path(processed_dir) / "aggregates" / name))
            if ctx.emulator:
                _create_from_parquet_schema(ctx, name, files[0])
            out[name] = load_table(ctx, name, files=files)
    return out


def _create_from_parquet_schema(ctx: BQContext, name: str, file: str) -> None:
    """Emulator only: JSON loads need an explicit schema, derive it from Parquet."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from google.cloud import bigquery

    mapping = [
        (pa.types.is_integer, "INT64"),
        (pa.types.is_floating, "FLOAT64"),
        (pa.types.is_string, "STRING"),
        (pa.types.is_date, "DATE"),
        (pa.types.is_timestamp, "DATETIME"),
        (pa.types.is_boolean, "BOOL"),
    ]
    fields = []
    for f in pq.read_schema(file):
        bq_type = next((t for pred, t in mapping if pred(f.type)), "STRING")
        fields.append(bigquery.SchemaField(f.name, bq_type))
    ctx.client.delete_table(ctx.table_id(name), not_found_ok=True)
    ctx.client.create_table(bigquery.Table(ctx.table_id(name), schema=fields))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--processed-dir", help="Spark output dir (default from config)")
    ap.add_argument("--gcs-uri", help="gs:// prefix holding the trips Parquet files")
    ap.add_argument("--no-aggregates", action="store_true")
    ap.add_argument("--out", help="JSON stats output")
    args = ap.parse_args(argv)
    setup_logging()
    s = load_settings()
    try:
        stats = run(
            args.processed_dir or s.processed_dir,
            gcs_uri=args.gcs_uri or s.bigquery.gcs_staging_uri,
            include_aggregates=not args.no_aggregates,
            settings=s,
        )
    except BigQueryUnavailable as exc:
        raise SystemExit(f"BigQuery stage skipped: {exc}")
    except PartitionExpirationError as exc:
        raise SystemExit(f"BigQuery load stopped before uploading: {exc}")
    out = Path(args.out or Path(s.results_dir) / "bigquery" / "load_stats.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(stats, indent=2, default=str))
    print(json.dumps(stats, indent=2, default=str))


if __name__ == "__main__":
    main()
