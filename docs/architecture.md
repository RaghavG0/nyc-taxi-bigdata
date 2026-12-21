# Architecture

## Original project (unchanged, `original/`)

```
train.csv ─┐
           ├─► Colab notebook (Pandas) ─► Task 1 LinearRegression / XGBoost
weather ───┘        one process,            Task 2 KMeans / DBSCAN
                    everything in RAM        Task 3 LR / RF / GB / XGBoost
```

## Extended architecture

```mermaid
flowchart LR
    subgraph Ingest
      A[train.csv<br/>1,458,644 trips] --> I[Spark CSV reader<br/>explicit schema]
      W[Central Park weather<br/>366 days] --> IW[Spark weather reader]
    end
    subgraph Spark["PySpark processing (nyctaxi.spark)"]
      I --> C[nulls + de-duplication]
      C --> F[original invalid-record filters]
      F --> FE[temporal + spatial features<br/>speed filter, zone key]
      IW --> J[broadcast join on pickup_date]
      FE --> J --> WF[weather features]
      WF --> L[zone-hour congestion label]
      L --> P[(Parquet<br/>trips, 8 files,<br/>range-sorted by time)]
      L --> AG[(Parquet aggregates<br/>zone, hour, zone-hour,<br/>day-of-week, daily)]
    end
    subgraph Warehouse["BigQuery (nyctaxi.bigquery)"]
      P --> BQ[(nyc_taxi.trips<br/>PARTITION BY pickup_date<br/>CLUSTER BY zone, hour, day_type)]
      AG --> BQA[(aggregate tables)]
      BQ --> SQL[sql/*.sql analytics<br/>+ job statistics]
    end
    subgraph ML["Original ML (nyctaxi.ml)"]
      P --> T1[Task 1: same features, split,<br/>LinearRegression + XGBoost]
    end
    PD[Pandas reference port<br/>nyctaxi.pandas_pipeline] -. record-level comparison .- P
    DEF[nyctaxi.definitions<br/>shared thresholds and features] --- PD
    DEF --- Spark
```

Plain-text version of the same flow:

```
Raw CSV ─► Spark ingest (schema) ─► clean (nulls, duplicates, original filters)
        ─► features (time, space, weather, congestion label)
        ─► Parquet (trips + aggregates) ─┬─► BigQuery (partitioned, clustered) ─► SQL analytics
                                         └─► Task 1 ML (scikit-learn / XGBoost, unchanged)
Pandas reference pipeline ──(join on id, compare 34 columns)──► consistency report
```

## Components

| Package / folder | Responsibility | Runs without cloud? |
|---|---|---|
| `nyctaxi.definitions` | every threshold, bin, peak range, column list used by both engines | yes |
| `nyctaxi.pandas_pipeline` | the notebook's cells 4/6/14 as functions (reference implementation) | yes |
| `nyctaxi.spark.ingest` | explicit CSV schemas, timestamp parsing, file-order row number | yes |
| `nyctaxi.spark.transforms` | cleaning, features, weather join, congestion label | yes |
| `nyctaxi.spark.aggregates` | demand aggregates (zone, hour, zone-hour, day-of-week, daily) | yes |
| `nyctaxi.spark.pipeline` | orchestration, validation, Parquet output, run summary | yes |
| `nyctaxi.compare` | record-level Pandas vs Spark comparison | yes |
| `nyctaxi.benchmark` | Pandas vs PySpark timing and memory, one process per run | yes |
| `nyctaxi.bigquery.client` | connection from env/ADC, emulator support, clean errors | needs GCP or emulator |
| `nyctaxi.bigquery.schema` | table schema, partitioning, clustering, DDL | yes (definitions only) |
| `nyctaxi.bigquery.loader` | Parquet -> BigQuery (local files or GCS), row-count check | needs GCP or emulator |
| `nyctaxi.bigquery.queries` | runs `sql/*.sql`, dry-run bytes, job stats, storage experiments | needs GCP or emulator |
| `nyctaxi.ml.trip_duration` | original Task 1 code, input from Pandas or Spark | yes |
| `configs/pipeline.yaml`, `.env.example` | non-secret settings; secrets only via env / ADC | |

## Design decisions

**One definition module.** The biggest risk of re-implementing a pipeline is
silent drift (a `<` that becomes `<=`). All thresholds live in
`nyctaxi.definitions`, both engines import them, and
`tests/test_spark_transforms.py::test_spark_matches_pandas_record_for_record`
fails if any of the 34 shared columns differ.

**Semantics that differ between Pandas and Spark, handled explicitly.**

| Operation | Pandas | Spark default | What the Spark pipeline does |
|---|---|---|---|
| `round(x, 2)` | `rint(x*100)/100` (half-even on the binary value) | HALF_UP on the decimal expansion | `F.rint(x*100)/100`; a test shows Spark's `round` would give different zones |
| weekday | `dt.dayofweek`, Mon=0 | `dayofweek`, Sun=1 | `F.weekday` (Mon=0) |
| percentile rank | `rank(pct=True)`: mean of tied ranks / n | `percent_rank`: (min rank - 1)/(n - 1) | rebuilt from `rank()` + tie counts |
| timestamps | zone-less | session-zone `TIMESTAMP` | `TIMESTAMP_NTZ` + UTC session, BigQuery `DATETIME` |
| bad values | NaN | ANSI mode raises (Spark 4 default) | ANSI off, `try_to_timestamp`, nulls counted and dropped |
| NaN comparisons | `NaN > 0` is False | null | `fillna(0)` on `is_rain`, `heavy_rain` |

**Dataset-level features without full-table windows.** `pickup_hour_count`
(trips per hour-of-day) and `temp_deviation` (minus the global mean) are
computed as tiny aggregates and broadcast-joined back, instead of
`Window.partitionBy()` over 1.4 M rows.

**File-order row number.** `train_test_split` depends on row order, so the
Spark output carries `source_row`. It is derived from
`monotonically_increasing_id` plus per-partition offsets (one small aggregate),
which stays in the JVM and does not need a global sort or a Python round-trip.

**Output format.** Parquet (snappy), 8 files range-partitioned and sorted by
pickup time (≈ 12 MB each, 97 MB total vs 200 MB CSV). Directory-partitioning
by day would create 182 small directories; sorted files give the same
min/max-statistics pruning for date filters, and BigQuery does its own
partitioning on load.

**BigQuery table design.** Partition by `pickup_date` because every query in
`sql/` is bounded by date. Cluster by `pickup_zone, pickup_hour, day_type`
because the zone is the most common filter/group key (730 values) and hour /
day type are the next grouping keys. At 1.4 M rows the table is small (its
estimated logical size is in `docs/experiments.md`), so clustering gains are
expected to be modest; `nyctaxi.bigquery.queries --demo-storage` measures them
rather than assuming them. In the BigQuery sandbox (no billing) date partitions
are impossible for 2016 data (the forced 60-day partition expiration deletes
them on load), so `BQ_TABLE_LAYOUT=auto` falls back to an unpartitioned table
clustered by `pickup_date, pickup_zone, pickup_hour, day_type`; the real run in
`results/bigquery/real/` used that layout.

**Why no Airflow / Kafka / Hive / Databricks.** The input is a static 200 MB
file processed in batch. A scheduler, a message bus or a metastore would add
moving parts without solving a problem this project has. A `Makefile` gives
reproducible, ordered stage commands.
