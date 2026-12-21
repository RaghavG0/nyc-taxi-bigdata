---
title: "Smart City Traffic Analysis: Big Data Extension"
subtitle: "NYC Yellow Taxi 2016: the original ML project extended with PySpark and Google BigQuery"
date: "December 2026"
---

**How to read this report.** Sections 1 and 2 summarise the original group
project (its report and Colab notebook are kept unchanged in `original/`).
Sections 3 to 10 describe the Big Data extension added afterwards, and the
appendices give the code layout, the commands, the test suite and every SQL
query. Every number in sections 5 to 9 was produced by the code in this
repository; nothing is estimated. Original contributors, as listed in the
original report: Abhishek Verma (data preprocessing, feature engineering,
high-demand zones), Alex Antony (trip-duration prediction), Tanmay Goel
(congestion classification).

# Executive summary

The original project cleaned 1.46 million NYC taxi trips in a single Pandas
notebook and trained three models. The extension turns it into a batch data
pipeline:

**Raw CSV → PySpark (schema, cleaning, features, aggregates) → Parquet →
Google BigQuery (clustered fact table + 5 aggregate tables) → SQL analytics**,
with the original trip-duration model reading the Spark output.

| What was checked | Result |
|---|---|
| Spark reproduces the notebook's preprocessing | 1,445,005 rows and 730 zones, identical to the notebook; all 34 shared columns equal on every row (largest float difference 6.4e-9) |
| Original Task 1 model on the Spark output | Linear Regression MAE 268.27 s / R² 0.638 (report: identical); XGBoost MAE 166.93 s / R² 0.8397 (report: 167.05 / 0.84) |
| Pandas vs PySpark, real data (1.46 M rows, 4 cores) | Pandas 12.8 s, Spark 34.9 s: Pandas is faster at this size |
| Pandas vs PySpark, 8x to 32x replicated data | equal at 8x (120 s vs 123 s); at 16x and 32x Pandas runs out of its 12 GB memory limit, Spark finishes (244 s, 489 s) |
| Load into Google BigQuery (real project) | 1,445,000 trips in 8 load jobs, 183 s; row count verified against the Parquet files; 5 aggregate tables loaded |
| 10 analytical SQL queries on BigQuery | 10/10 succeeded in each of two runs, 0.2 to 1.3 s each, 23 to 85 MB processed each (6 to 20 % of the table); every exact column matches an independent Pandas recomputation; approximate medians within 0.16 % of exact |
| Automated tests | 38 pass, plus a BigQuery round-trip test against a local emulator |

The main lesson is a measured one: for this dataset Pandas is the faster tool,
and Spark's advantage on one machine is bounded memory, not speed. BigQuery's
benefit is that the cleaned data becomes a shared, queryable table where each
query reads only the columns it needs.

# 1. Original project and objectives

The project uses the 2016 NYC Yellow Taxi trip records (Kaggle *NYC Taxi Trip
Duration* training set, 1,458,644 trips, January to June 2016) and daily Central
Park weather to address three problems:

1. **Trip-duration prediction** (Task 1): regression of `trip_duration` in seconds.
2. **High-demand zone identification** (Task 2): clustering of pickup zones.
3. **Congestion-level classification** (Task 3): High / Medium / Low congestion.

Original results (from the original report):

| Task | Model | Result |
|---|---|---|
| 1 | Linear Regression | MAE 268.27 s, RMSE 392.82 s, R² 0.638 |
| 1 | XGBoost (RandomizedSearchCV, GPU) | MAE 167.05 s, RMSE 261.60 s, R² 0.84 |
| 2 | K-Means (k = 4) on 730 zones | silhouette ≈ 0.35; DBSCAN found one cluster |
| 3 | Gradient Boosting / XGBoost | accuracy 83.5 %, macro F1 ≈ 0.83 |

# 2. Existing implementation and baseline architecture

The original system is one Colab notebook running Pandas in a single process:

```
train.csv + weather.csv --> Pandas cleaning and features (1,445,005 rows x 31 columns)
        |-- Task 1: ColumnTransformer + LinearRegression / XGBoost, 80/20 split
        |-- Task 2: zone aggregates -> KMeans / DBSCAN
        `-- Task 3: zone-hour speed-rank labels -> 4 classifiers (150k sample)
```

Cleaning keeps trips with 0 < duration < 7,200 s, 1 to 6 passengers,
coordinates inside longitude [-80, -70] and latitude [35, 45], and
1 < speed < 100 km/h. Features: pickup hour, weekday and month, a
weekday/weekend flag, haversine distance, speed, a peak-hour flag (7-10 h and
17-20 h), a pickup zone of about 1 km² (`round(lat, 2)_round(lon, 2)`), trips
per hour of day, travel direction, and daily weather (temperature,
precipitation, snow, rain flags).

An audit of the notebook was written before any code
(`docs/implementation_audit.md`, 11 findings). The most important:

* Task 1 cells have **no saved outputs**, so the report's XGBoost numbers could
  not be checked from the notebook (re-run here, see section 8).
* Task 3 uses `speed_kmph` as an input while the label is the rank of
  `speed_kmph` inside its zone-hour, so its 83.5 % accuracy mostly measures how
  well a model recovers one of its own inputs.
* `temp_category` applies Celsius bins to Fahrenheit temperatures (72.8 % of
  trips fall outside every bin), and `heavy_rain` (> 5 inches) is never true.
* 7 pairs of trips are identical except for their `id`; the notebook's
  duplicate check included `id` and reported none.

These quirks are documented and **kept**, so that the original results stay
comparable.

# 3. Why a Big Data extension

The notebook works for 200 MB on one machine, but it has properties that do not
scale or cannot be shared:

* everything is held in memory at once, and peak memory grows linearly with
  input (measured in section 6: about 0.9 GB per million rows);
* the processed data exists only inside a Colab session, so nobody can query it
  without re-running the notebook;
* there is no schema, no validation and no record of row counts per step.

The extension adds a distributed processing engine (Apache Spark) whose memory
use does not grow with the input, a columnar hand-off format (Parquet), and an
analytical warehouse (Google BigQuery) for SQL reporting. It deliberately does
**not** add orchestration or streaming systems (Airflow, Kafka, Hadoop): the
input is one static batch file, and a `Makefile` is enough to run the stages in
order.

# 4. New architecture and data flow

![Extended architecture. Blue: original logic, preserved. Orange: new components.](../figures/architecture.png)

```
Raw CSV --> PySpark ingest (explicit schema) --> clean --> features --> congestion label
        --> Parquet (trips + 5 aggregates) --+--> BigQuery: clustered fact table --> SQL analytics
                                             `--> original Task 1 model (scikit-learn / XGBoost)
```

**Design principles.**

* **One source of truth for the rules.** Every threshold and feature
  definition (duration, passenger and speed limits, bounding box, peak hours,
  zone rounding, temperature bins, congestion terciles, the Task 1 feature
  list) lives in `nyctaxi.definitions`. Both the Pandas port of the notebook
  and the Spark pipeline import it, so the two cannot drift apart.
* **Original logic is ported, not rewritten.** The notebook's cleaning and
  Task 1 code were moved into modules with the same behaviour, and the Spark
  version is checked against them record by record.
* **Runs without the cloud.** Spark, the ML model, the benchmark and all tests
  except one run locally with no Google Cloud account. BigQuery is an optional
  last stage that reports clearly when it has no project or credentials.
* **No secrets in the repository.** Credentials come only from Google's
  Application Default Credentials (a login stored in the user's home folder).
  `.env` is git-ignored, `.env.example` is the template, and `.gitignore`
  blocks key and credential JSON files.

**Components.**

| Stage | Module | Input | Output |
|---|---|---|---|
| Data download | `scripts/download_data.sh`, `scripts/reconstruct_weather.py` | Hugging Face mirror of the Kaggle file; NOAA daily weather | `data/raw/` (row count and first row verified) |
| Spark processing | `nyctaxi.spark.*` | raw CSVs | `data/processed/trips` (8 Parquet files), 5 aggregate tables |
| Reference port | `nyctaxi.pandas_pipeline` | raw CSVs | the notebook's 31-column table, in memory |
| Consistency check | `nyctaxi.compare` | both outputs | per-column mismatch report (JSON) |
| ML | `nyctaxi.ml.trip_duration` | Pandas or Spark output | Task 1 metrics (JSON + log) |
| Benchmark | `nyctaxi.benchmark.*` | real and replicated data | timings, memory, charts |
| Warehouse | `nyctaxi.bigquery.*`, `sql/` | Parquet | BigQuery tables, query results, job statistics |

# 5. Apache Spark implementation

![Spark pipeline stages.](../figures/spark_flow.png)

## 5.1 Session and configuration

`nyctaxi.spark.session` builds a local Spark 4.0.1 session (`local[*]`, 8 GB
driver memory, 16 shuffle partitions by default, all overridable through
environment variables). Two settings make Spark behave like Pandas: the session
time zone is UTC and timestamps are `TIMESTAMP_NTZ` (local NYC time without a
zone), and ANSI mode is off so that invalid casts produce nulls rather than
errors. Settings are read from `configs/pipeline.yaml`, then `.env`, then
environment variables (`nyctaxi.config`).

## 5.2 Ingestion

The trip CSV is read with an explicit `StructType` (no schema inference, which
would scan the file twice). Timestamps are read as strings and parsed with
`try_to_timestamp`, so a malformed value becomes a counted null instead of
failing the job; a test feeds malformed rows to check this. Each record keeps
its file position (`source_row`), computed from `monotonically_increasing_id`
plus per-partition offsets, because the original train/test split depends on
row order.

## 5.3 Cleaning

Rows with nulls in required columns are dropped. Duplicates are removed either
by `id` (the notebook's behaviour) or by content (default, which also removes
the 7 hidden duplicate pairs); within a duplicate group the first row in file
order is kept, using a window `row_number` over `source_row`. Then the
original filters run. Row counts after every step are recorded:

| step | rows | removed |
|---|---:|---:|
| raw | 1,458,644 | |
| nulls removed | 1,458,644 | 0 |
| duplicates removed (content) | 1,458,637 | 7 |
| 0 < trip_duration < 7200 | 1,456,385 | 2,252 |
| 1 ≤ passengers ≤ 6 | 1,456,321 | 64 |
| NYC bounding box | 1,456,311 | 10 |
| 1 < speed < 100 km/h | **1,445,000** | 11,311 |

With `dedupe_mode: id` the result is 1,445,005 rows, exactly the notebook's count.

## 5.4 Features

All notebook features are rebuilt with Spark column expressions (no Python
UDFs, which would move every row through Python). Three Pandas behaviours
needed explicit handling:

* **Rounding.** NumPy rounds half to even on the binary value
  (`rint(x·100)/100`), while Spark's `round` is half-up on the decimal value.
  The two give different zones for some coordinates, so the zone key uses the
  NumPy formula.
* **Weekday numbering.** Monday is 0, as in Pandas (`F.weekday`).
* **Percentile rank with ties.** The congestion label uses Pandas'
  `rank(pct=True)`, which gives tied values their average rank. Spark's
  `percent_rank` does not, so the label computes
  `(min_rank + (ties − 1)/2) / n` over a window per zone-hour.

Dataset-level features (`pickup_hour_count`, `temp_deviation`) are small
aggregates joined back with a broadcast join rather than windows over all
rows; weather is a broadcast join on pickup date.

## 5.5 Aggregates and output

Five demand tables are produced: by zone (730 rows), by date and hour (4,358),
by zone and hour (6,545), by day of week and hour (168), and daily with weather
(182). The trip table (35 columns) is written as 8 Parquet files,
range-partitioned and sorted by pickup time (97 MB, against 200 MB of CSV). The
sort makes each file cover a contiguous time range, so Parquet min/max
statistics allow date filtering without creating 182 small per-day
directories. `validate_trips` then checks the output: unique ids, no nulls in
key columns, every rule satisfied.

A full run takes about 56 s on the 4-core build machine. The same code run on
the project owner's MacBook produced identical row counts at every step
(242 s on that machine).

## 5.6 Consistency with the original pipeline

Both outputs were joined on `id` and all 34 shared columns compared:

| mode | rows (Pandas / Spark / matched) | columns differing |
|---|---|---|
| `dedupe_mode: id` | 1,445,005 / 1,445,005 / 1,445,005 | none beyond float rounding: `speed_kmph` (3 rows, max 6.4e-9) and `direction` (1 row, 1.5e-9) |
| `dedupe_mode: content` | 1,445,005 / 1,445,000 / 1,445,000 | as above, plus the dataset-level features that depend on the 5 removed duplicates (`pickup_hour_count` lower by 1-2 in 4 of 24 hours, `temp_deviation` by ≤ 2.1e-5, `speed_rank` in the affected zone-hours, congestion label for 6 trips) |

# 6. Pandas vs PySpark benchmark

**Method.** The same six-stage workload (load, clean, features, window rank,
five aggregations, Parquet write) is implemented once per engine using the
project's own code. Every run is a fresh process, and each stage is fully
materialised before its timer stops (`cache().count()` for Spark). Peak
anonymous resident memory (`RssAnon`) is sampled every 50 ms (for Spark, the
Python driver plus the JVM). Real data sizes are prefixes of the real file
(which is in random order). Larger sizes are **synthetic**: the real file
replicated with new ids and a ~1 cm drop-off offset, so that replicas are not
removed as duplicates. Pandas runs under a 12 GB address-space limit so that a
run that does not fit fails cleanly.

| Item | Value |
|---|---|
| cpu | Intel(R) Xeon(R) Processor @ 2.10GHz |
| logical_cores | 4 |
| ram_gb | 15.7 |
| os | Linux-6.18.44-fc-v3140-x86_64-with-glibc2.39 |
| python | 3.12.3 |
| java | openjdk version "21.0.13.1" 2026-11-17 |
| spark_master | local[*] |
| spark_driver_memory | 8g |
| spark_shuffle_partitions | 16 (64 for the 32x Spark run) |
| pandas / numpy / pyarrow / pyspark | 2.2.3 / 2.2.6 / 26.0.1 / 4.0.1 |

**Total time and peak memory** (median of runs; Spark session start-up of
~5 s is reported separately and not included in the total)

| dataset | rows | synth. | engine | runs | total s (min-max) | startup s | peak MB |
|---|---:|---|---|---:|---:|---:|---:|
| real_0.1 | 145,864 | no | pandas | 3 | 1.39 (1.38-1.41) |  | 284 |
| real_0.1 | 145,864 | no | spark | 3 | 16.54 (16.48-17.80) | 5.1 | 1,911 |
| real_0.25 | 364,661 | no | pandas | 3 | 3.31 (3.23-3.37) |  | 466 |
| real_0.25 | 364,661 | no | spark | 3 | 21.41 (20.81-22.57) | 4.9 | 2,184 |
| real_0.5 | 729,322 | no | pandas | 3 | 6.07 (6.03-6.81) |  | 780 |
| real_0.5 | 729,322 | no | spark | 3 | 25.70 (24.84-26.11) | 4.9 | 2,308 |
| real_1.0 | 1,458,644 | no | pandas | 3 | 12.83 (12.77-13.23) |  | 1,375 |
| real_1.0 | 1,458,644 | no | spark | 3 | 34.91 (34.46-34.98) | 4.6 | 3,221 |
| x2 | 2,917,288 | yes | pandas | 1 | 25.91 |  | 2,646 |
| x2 | 2,917,288 | yes | spark | 1 | 51.04 | 5.1 | 4,766 |
| x4 | 5,834,576 | yes | pandas | 1 | 59.15 |  | 5,174 |
| x4 | 5,834,576 | yes | spark | 1 | 81.34 | 5.4 | 6,989 |
| x8 | 11,669,152 | yes | pandas | 1 | 120.14 |  | 10,421 |
| x8 | 11,669,152 | yes | spark | 1 | 122.59 | 5.5 | 8,967 |
| x16 | 23,338,304 | yes | pandas | 1 | MemoryError |  |  |
| x16 | 23,338,304 | yes | spark | 1 | 244.42 | 5.7 | 9,015 |
| x32 | 46,676,608 | yes | pandas | 1 | MemoryError |  |  |
| x32 | 46,676,608 | yes | spark, 16 partitions | 1 | out of memory |  |  |
| x32 | 46,676,608 | yes | spark, 64 partitions | 1 | 488.53 | 5.4 | 8,915 |

**Stage times in seconds (median)**

| dataset | engine | load | clean | features | window | aggregate | write |
|---|---|---:|---:|---:|---:|---:|---:|
| real_0.1 | pandas | 0.33 | 0.16 | 0.50 | 0.09 | 0.07 | 0.24 |
| real_0.1 | spark | 4.47 | 2.40 | 3.14 | 2.34 | 2.12 | 2.20 |
| real_1.0 | pandas | 3.10 | 2.23 | 4.91 | 0.90 | 0.47 | 1.31 |
| real_1.0 | spark | 6.92 | 5.45 | 8.21 | 7.11 | 2.83 | 4.13 |
| x4 | pandas | 14.16 | 10.23 | 22.26 | 4.39 | 2.52 | 5.58 |
| x4 | spark | 17.47 | 14.42 | 17.63 | 19.34 | 3.77 | 8.71 |
| x8 | pandas | 29.39 | 20.71 | 47.15 | 8.86 | 4.33 | 9.69 |
| x8 | spark | 23.96 | 20.80 | 25.31 | 34.69 | 4.45 | 13.39 |
| x16 | spark | 44.84 | 40.12 | 47.24 | 80.29 | 7.06 | 24.88 |
| x32 | spark (64 partitions) | 92.21 | 80.43 | 87.26 | 157.64 | 25.48 | 45.52 |

The full stage table for every size is in `docs/experiments.md`.

**Speed ratio** (Pandas total / Spark total; above 1 would mean Spark is faster):
0.08 at 146k rows, 0.15 at 365k, 0.24 at 729k, 0.37 at 1.46 M (the real
data), 0.51 at 2x, 0.73 at 4x, 0.98 at 8x.

![End-to-end time vs input size (log-log). Hollow markers are synthetic data.](../../results/benchmark/benchmark_scaling.png)

![Stage times on the full real dataset.](../../results/benchmark/benchmark_stages.png)

**Findings.**

* **On the real dataset Pandas is the better tool.** At 1,458,644 rows Pandas
  takes 12.8 s against 34.9 s for Spark (2.7x faster) and uses 1.4 GB against
  3.2 GB. At 146k rows the gap is 12x. Spark pays a fixed cost per stage for
  planning, task scheduling and shuffles, plus ~5 s to start the session.
* **Spark's time per row stops improving at about 8x, and both engines then
  scale linearly.** Pandas costs ~9-10 µs per row at every size; Spark falls
  from 113 µs per row at 146k rows to ~10.5 µs at 16x and 32x. The two meet at
  8x (11.7 M rows: 120.1 s vs 122.6 s). On this 4-core machine Spark is not
  faster at any size that both engines can process.
* **Memory is the deciding difference.** Pandas needs ~0.9 GB per million rows
  (10.4 GB at 8x) and fails at 16x and 32x under the 12 GB cap. Spark's memory
  rises to ~9 GB (8 GB heap plus overhead) and stays there at 16x and 32x
  because it spills to disk: it processed 23.3 M rows in 244 s and 46.7 M rows
  in 489 s on a 16 GB machine.
* **Spark still needs tuning to scale.** At 32x the default 16 shuffle
  partitions failed twice (`UNABLE_TO_ACQUIRE_MEMORY` in a sort/shuffle task);
  with 64 partitions the run succeeded. The window rank (a sort by zone-hour)
  is Spark's most expensive stage at scale (158 of 489 s at 32x). For Pandas the
  feature stage dominates, because the original code uses row-wise
  `apply(lambda ...)` for `day_type` and `is_peak_hour`.
* **When to use which.** For this project's real data (200 MB, 1.46 M rows)
  Pandas is sufficient and faster. Spark becomes necessary when the data no
  longer fits comfortably in one machine's memory (here, beyond ~12 M rows on
  16 GB) or when a cluster is available; the full 2016 NYC TLC yellow-taxi data
  (~130 M trips) would be such a case. All scaling results above 1.46 M rows use
  replicated synthetic data.

# 7. BigQuery warehouse

## 7.1 Schema and table design

`nyc_taxi.trips` holds one row per cleaned trip: the 35 columns of the Spark
output, with timestamps as `DATETIME` because the source has no time zone. The
loader supports two physical layouts, chosen by `BQ_TABLE_LAYOUT`:

| Layout | Partitioning | Clustering | Used when |
|---|---|---|---|
| partitioned (design target) | `pickup_date`, one partition per day (182) | `pickup_zone, pickup_hour, day_type` | project with billing enabled |
| clustered (used for this run) | none | `pickup_date, pickup_zone, pickup_hour, day_type` | BigQuery sandbox |

Why two layouts: the run was made in the free **BigQuery sandbox** (a project
without a billing account). The sandbox gives every dataset a 60-day default
partition expiration that cannot be removed, and BigQuery expires a partition
by its partition date, not its load date. Every 2016 partition would therefore
be deleted as soon as it was loaded. The first load attempt showed this
(`expiration_ms=5184000000` on the new table), so the loader was changed:
with the default `auto` setting it reads the dataset's partition expiration
before uploading, and if the expiration would drop the data it creates the
table without partitions and puts `pickup_date` first in the clustering
columns, so date filters can still skip storage blocks. The SQL is identical
for both layouts. With billing enabled and the dataset defaults cleared, the
same command builds the date-partitioned layout.

The five Spark aggregates are loaded as small unpartitioned tables.

## 7.2 Loading

`nyctaxi.bigquery.loader` creates the dataset and table, then loads Parquet
from local files (one load job per file, the first replacing the table and the
rest appending) or from a Cloud Storage prefix (one job). After loading, it
compares the table's row count with the row count in the Parquet metadata and
fails if they differ.

| table | rows in BigQuery | rows in Parquet | logical size | load time |
|---|---:|---:|---:|---:|
| trips (8 load jobs) | 1,445,000 | 1,445,000 | 416.4 MB | 183.4 s |
| zone_demand | 730 | 730 | 62.6 KB | 5.0 s |
| hourly_demand | 4,358 | 4,358 | 244.0 KB | 7.0 s |
| hour_of_week_demand | 168 | 168 | 13.6 KB | 5.2 s |
| zone_hour_demand | 6,545 | 6,545 | 456.8 KB | 5.3 s |
| daily_weather_demand | 182 | 182 | 14.6 KB | 6.5 s |

The trips load time is dominated by uploading 97 MB of Parquet from a home
connection; loading from Cloud Storage would avoid that. BigQuery reports
416 MB for the table because it counts uncompressed logical bytes (for example
8 bytes per `INT64` or `DATE` value), which is also what queries are billed on.

## 7.3 Query performance

The ten queries were run twice (`make bq-queries`), both times with the query
cache disabled. Bytes and slot time below are from the first run; the last
column is the second run's server time.

| # | query | MB processed | % of table | MB billed | slot ms | rows | server s, run 1 | server s, run 2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 01 | daily trip volume | 23.1 | 5.6 | 24.1 | 128 | 182 | 0.24 | 0.24 |
| 02 | hourly trip volume | 46.2 | 11.1 | 47.2 | 261 | 24 | 0.21 | 0.20 |
| 03 | top pickup zones | 77.8 | 18.7 | 78.6 | 388 | 20 | 0.20 | 0.34 |
| 04 | weekday vs weekend | 47.7 | 11.5 | 48.2 | 261 | 24 | 0.20 | 0.21 |
| 05 | zone × period duration | 66.3 | 15.9 | 67.1 | 662 | 75 | 0.27 | 0.25 |
| 06 | peak-hour duration | 70.8 | 17.0 | 71.3 | 680 | 4 | 0.20 | 0.96 |
| 07 | zone congestion | 63.8 | 15.3 | 64.0 | 300 | 20 | 0.22 | 0.19 |
| 08 | weather impact | 57.8 | 13.9 | 58.7 | 352 | 2 | 0.22 | 0.17 |
| 09 | monthly vendor mix | 46.2 | 11.1 | 47.2 | 337 | 6 | 0.20 | 0.19 |
| 10 | data quality | 85.3 | 20.5 | 86.0 | 3,917 | 1 | 0.82 | 1.28 |
| | **total** | **585.1** | | **592.4** | | | | |

![Bytes processed per query, as a share of the 416 MB trips table.](../figures/bq_bytes_per_query.png)

**What the numbers show.**

* **Columnar storage is the measured saving.** No query read more than 20.5 %
  of the table, because BigQuery reads only the columns a query references.
  The bytes are exactly rows × column widths: query 01 touches two 8-byte
  columns (`pickup_date`, `trip_duration`), and 1,445,000 × 16 bytes =
  23,120,000 bytes, the reported figure.
* **Every query finished in under 1.3 s** of server time (0.17 to 1.28 s
  across both runs); the client-side time of 1.5 to 2.9 s is network and job
  set-up. Times vary between runs (query 06: 0.20 s, then 0.96 s) because they
  depend on BigQuery's shared capacity at that moment.
* **The bytes are deterministic.** The second run processed exactly the same
  number of bytes as the first for all ten queries, so cost is predictable;
  run time is not.
* **The dry-run estimate equalled the processed bytes for all ten queries.**
  All ten queries cover the full date range (January to June), so no storage
  blocks could be skipped, and none were.
* **Cost.** The ten queries processed 585 MB together, which is about 0.06 % of
  BigQuery's free 1 TB of queries per month.
* **Not measured.** Partition pruning (the sandbox prevents date partitions)
  and the saving from clustering (the storage experiment, which compares a
  clustered table with an unclustered copy, failed in both runs on a leftover
  table from the first sandbox attempt; the fix, which drops that table first,
  was merged after the second run, and the experiment can be re-run with
  `python -m nyctaxi.bigquery.queries --demo-storage`). No performance gain
  from partitioning or clustering is claimed.

## 7.4 Correctness of the SQL results

The results were checked in three ways:

1. **Against an independent Pandas computation.** `scripts/crosscheck_sql.py`
   recomputes all ten queries in Pandas from the Parquet output. Every exact
   column (counts, sums, averages, ratios) in all ten queries matched, to the
   rounding used in the SQL.
2. **Approximate quantiles.** Queries 05 and 06 use `APPROX_QUANTILES` for
   medians and 90th percentiles. On real BigQuery the largest error against the
   exact value was 0.16 % (median duration by zone and period) and 0.07 % (90th
   percentile), so these columns are reported.
3. **Against the local emulator run.** Before a Google Cloud project was
   available, the same loader and SQL were run on the open-source
   `goccy/bigquery-emulator`. Seven of the ten result files are byte-identical
   to the real BigQuery ones. Query 07 differs only in the order of two tied
   rows. Queries 05 and 06 differ only in the approximate-quantile columns, where
   the emulator was up to 316 % off; this is why the emulator's medians were never
   reported. The emulator run also exposed a real SQL bug (an alias that
   shadowed a column inside `HAVING SUM(...)`), fixed before the real run.

## 7.5 Analytical results

| # | Question | Result (January to June 2016, 1,445,000 trips) |
|---|---|---|
| 1 | Daily volume + 7-day average | 182 days, 7,940 trips per day on average; lowest 23 January (1,627 trips) |
| 2 | Hour-of-day volume | busiest hour 18:00 (496 trips per day), quietest 05:00 |
| 3 | Top pickup zones | top zone 40.76_-73.97 holds 6.2 % of all trips; the top 4 zones hold 22.7 % |
| 4 | Weekday vs weekend | at 07:00, 3x more trips on weekdays; 01:00 to 03:00, 3 to 4x more on weekends |
| 5 | Duration by zone and period | in 14 of the 15 busiest zones, time per km is highest at midday (11-16 h, median 327 s/km), not in the peaks (297 s/km); the typical zone's median trip is 649 s at midday and 523 s at night |
| 6 | Peak vs off-peak duration | weekday peak 273 s/km vs 238 s/km off-peak; weekend almost flat (223 vs 216); median weekday trip about 11 minutes (683 s off-peak, 679 s peak), 90th percentile 27 to 29 minutes |
| 7 | Zone congestion (original label) | every zone has 33 % "High" trips by construction; ranking by the speed at which a trip becomes "High" puts 40.76_-73.98 (Midtown) slowest at 9.2 km/h |
| 8 | Rain vs dry days | 58 rain days: no measurable change in trips per day (7,928 vs 7,945) or speed (14.6 vs 14.5 km/h) |
| 9 | Monthly vendor and passenger mix | vendor 2 share 53-54 %, 71 % solo trips, stable across months |
| 10 | Data-quality checks | 1,445,000 rows, 1,445,000 distinct ids, 0 violations on every rule, dates 2016-01-01 to 2016-06-30 |

![Daily trip volume from query 01. The dip on 23 January is the day of the January 2016 blizzard.](../figures/bq_daily_volume.png)

![Trips per day in each hour, weekday vs weekend, from query 04.](../figures/bq_hourly_weekday_weekend.png)

# 8. Integration with the original ML pipeline

The Task 1 code (feature selection, `ColumnTransformer`, 80/20 split with
`random_state=42`, Linear Regression, XGBoost with the same
`RandomizedSearchCV` space) was moved unchanged into
`nyctaxi.ml.trip_duration`. It can read the feature table from the original
Pandas code or from the Spark Parquet output (reordered by `source_row` so the
split is the same). The feature list is explicit and asserted, so Spark-only
columns (`speed_rank`, `congestion_level`, `id`, `source_row`) cannot leak into
the model; `speed_kmph` stays excluded as in the original. The model was not
rewritten in Spark MLlib: the data fits in memory for training, and keeping
scikit-learn and XGBoost keeps the original results comparable.

| input | rows | model | MAE (s) | RMSE (s) | R² |
|---|---:|---|---:|---:|---:|
| original report | 1,445,005 | Linear Regression | 268.27 | 392.82 | 0.638 |
| original report | 1,445,005 | XGBoost (GPU, tuned) | 167.05 | 261.60 | 0.84 |
| Pandas (re-run, CPU) | 1,445,005 | Linear Regression | 268.27 | 392.82 | 0.6381 |
| Pandas (re-run, CPU) | 1,445,005 | XGBoost (tuned) | 166.93 | 261.44 | 0.8397 |
| Spark, `dedupe: id` | 1,445,005 | Linear Regression | 268.27 | 392.81 | 0.6381 |
| Spark, `dedupe: id` | 1,445,005 | XGBoost (best params) | 166.93 | 261.44 | 0.8397 |
| Spark, `dedupe: content` | 1,445,000 | Linear Regression | 268.59 | 393.24 | 0.6369 |
| Spark, `dedupe: content` | 1,445,000 | XGBoost (tuned) | 166.82 | 262.01 | 0.8388 |
| Pandas, leakage-safe | 1,445,005 | XGBoost (best params) | 166.96 | 261.59 | 0.8395 |

The search picked the same parameters in every run (max_depth 10, 700 trees,
learning rate 0.03, subsample 0.8, colsample 1.0, min_child_weight 1, lambda 1).
The Linear Regression baseline reproduces the original report to two decimals,
which also confirms that the rebuilt weather data matches the original. The
small XGBoost differences come from CPU vs GPU histogram construction. Segment
analysis reproduces the original finding: R² 0.32 on the longest 10 % of trips.

**Leakage check.** `pickup_hour_count` and `temp_deviation` are computed from
the whole table in the original. Neither uses the target, but test rows feed a
training feature. Recomputing both from the training split only
(`--leakage-safe`) changes MAE by 0.03 s, so the original result is not
inflated by this.

# 9. Experiments and measured results

The full experiment log, with hardware, software versions, every benchmark
run and all errors met during the work, is `docs/experiments.md`. All raw
outputs are committed under `results/`.

| Experiment | Result | Evidence |
|---|---|---|
| Data integrity | 1,458,644 raw rows, first row id2875421, as in the Kaggle file | `scripts/download_data.sh` |
| Spark vs notebook | 1,445,005 rows, 730 zones, 34 columns equal record by record | `results/pandas_vs_spark_consistency_idmode.json` |
| Task 1 reproduction | LR identical to the report; XGBoost within 0.12 s MAE | `results/trip_duration_*.json` |
| Benchmark | Pandas faster up to 8x; Spark alone completes 16x and 32x | `results/benchmark/` |
| BigQuery load | 1,445,000 rows + 5 aggregates, counts verified | `results/bigquery/real/load_stats.json` |
| BigQuery SQL | 10/10 queries in two runs, 585 MB processed per run (identical bytes), all exact columns match Pandas | `results/bigquery/real/` |
| Tests | 38 passed; emulator round-trip test passes | `pytest -q` |

**Errors found and fixed during the work** (details in `docs/experiments.md`):
a column clash when keeping `id` in the Pandas port; an XGBoost device probe that
wrongly selected a GPU; the emulator rejecting Parquet and large uploads
(worked around with chunked JSON); a SQL alias bug found by the emulator; a
first benchmark in which synthetic replicas were removed as duplicates (fixed
and re-run); memory double-counted across JVM helper processes (fixed and
re-run); Spark running out of memory at 32x with 16 shuffle partitions (64
partitions succeeded); the sandbox partition expiration described in 7.1; and
the storage experiment failing on a leftover table (fixed).

# 10. Limitations and future work

* **BigQuery ran in the sandbox.** The date-partitioned layout, partition
  pruning and the clustering saving were not measured on real BigQuery; the
  sandbox also deletes the tables 60 days after creation. With billing enabled
  (usage stays inside the free tier), the same commands build the partitioned
  layout and `--demo-storage` measures both effects.
* **The real dataset is small for Spark.** At 1.46 M rows Pandas is faster on
  one machine; Spark's advantage here is bounded memory, not speed. Scaling
  beyond the real data uses replicated synthetic data, which has the same value
  distribution and therefore the same skew and group sizes as the real data,
  and may compress and aggregate differently from genuinely new trips.
* **Single machine.** Spark ran in local mode on 4 cores; no cluster run was made.
* **Weather data** was rebuilt from NOAA; it matches the original rows that
  could be checked and the reproduced Linear Regression metrics, but the full
  Kaggle file was not available for comparison.
* **Original quirks kept**: Celsius bins on Fahrenheit temperatures, a
  heavy-rain threshold that never fires, and Task 3's use of speed as both
  feature and label source. Fixing them would change the original results, so
  they are documented instead.
* Tasks 2 and 3 were not re-run; their inputs are now produced by the pipeline.
* **Future work:** enable billing and record the partitioned layout and the
  storage experiment; load from Cloud Storage instead of local upload; run on
  the full 2016 TLC data (~130 M trips), where Spark's advantage would be
  measurable on real data; replace Task 3's speed feature with non-leaky inputs.

# Appendix A. Repository layout

```
original/                 notebook + original report, unchanged
src/nyctaxi/
  definitions.py          shared thresholds, feature lists, column orders
  config.py               YAML + .env + environment settings, logging
  pandas_pipeline/        faithful port of the notebook's cleaning and features
  spark/                  session, ingest, transforms, aggregates, pipeline CLI
  compare.py              record-level Pandas vs Spark comparison
  ml/trip_duration.py     original Task 1 (Pandas or Spark input)
  benchmark/              workloads + driver (fresh process per run, memory sampling)
  bigquery/               client (ADC / emulator), schema, loader, query runner
sql/                      10 parameterised analytical queries
scripts/                  data download, weather rebuild, benchmark summary,
                          SQL cross-check, figures, report build
tests/                    39 tests (pytest) + small real-data fixtures
configs/pipeline.yaml     default settings
docs/                     audit, architecture, reproduction, experiments, this report
results/                  committed outputs of every experiment
```

| Module | Lines | Responsibility |
|---|---:|---|
| `definitions.py` | 149 | every rule shared by both pipelines |
| `config.py` | 121 | settings dataclasses; env vars `NYC_*`, `SPARK_*`, `GCP_PROJECT_ID`, `BQ_*` |
| `pandas_pipeline/pipeline.py` | 159 | notebook cells 4, 6 and 14 as functions |
| `spark/ingest.py` | 111 | explicit schema, contiguous row numbers, weather reader |
| `spark/transforms.py` | 255 | cleaning report, filters, features, congestion label |
| `spark/aggregates.py` | 76 | five demand tables |
| `spark/pipeline.py` | 201 | orchestration, validation, Parquet output, CLI |
| `compare.py` | 106 | joins both outputs on id, per-column tolerance report |
| `ml/trip_duration.py` | 329 | Task 1 search, fixed-params and leakage-safe modes |
| `benchmark/run.py`, `workloads.py` | 474 | benchmark driver and the two workloads |
| `bigquery/client.py` | 138 | context, credentials, dataset, expiration check |
| `bigquery/schema.py` | 84 | BigQuery schema, layouts, DDL |
| `bigquery/loader.py` | 280 | layout choice, load jobs, row-count verification |
| `bigquery/queries.py` | 212 | rendering, dry runs, job statistics, storage experiment |

# Appendix B. Reproduction

```bash
python -m venv .venv && source .venv/bin/activate   # Python 3.10+, Java 17 or 21
make setup        # install requirements and the package
make data         # download trips (verified), rebuild weather
make spark        # PySpark pipeline -> data/processed (~1 min)
make compare      # Pandas vs Spark, record by record
make ml-fast      # Task 1 from Spark output with the best parameters
make benchmark    # Pandas vs PySpark (~30 min)
make test         # pytest

# BigQuery (needs a Google Cloud project; no key files in the repository)
gcloud auth application-default login
cp .env.example .env              # set GCP_PROJECT_ID
make bq-load                      # dataset, trips table, 5 aggregates
make bq-queries                   # 10 queries + storage experiment
python scripts/crosscheck_sql.py --sql-results results/bigquery/real
```

Permissions for the identity used: `roles/bigquery.jobUser` on the project and
`roles/bigquery.dataEditor` on the dataset (a project owner has both), plus
`roles/storage.objectViewer` on the bucket when loading from Cloud Storage.

# Appendix C. Test suite

| File | What it checks |
|---|---|
| `test_definitions.py` | the Task 1 feature list and the 31-column order match the notebook |
| `test_pandas_pipeline.py` | column order, invalid records removed, haversine distance, peak hours and day type, zone format, weather trace values, temperature bins, congestion terciles |
| `test_spark_transforms.py` | NumPy rounding parity, zone strings, temperature bins, percentile rank with ties, contiguous row numbers, malformed timestamps, both dedupe modes, Spark = Pandas record for record on a 2,000-row real sample with edge cases, validation and aggregates |
| `test_compare.py` | the comparison detects injected differences |
| `test_ml.py` | Spark-only and leaky columns are never selected, the leakage-safe refit uses training rows only, Spark input restores file order |
| `test_bigquery.py` | schema = Spark columns, DDL has partition and cluster, every SQL file renders and filters by date, missing project and missing credentials fail cleanly, partition-expiration check and layout choice, and (with an emulator) a full load and query round trip |
