# Experiment log

All runs on 2026-12-20, in the environment below, from the code at the commit
that adds this file. Raw outputs are in `results/` (paths given per section).

## 1. Environment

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
| pandas | 2.2.3 |
| numpy | 2.2.6 |
| pyarrow | 26.0.1 |
| pyspark | 4.0.1 |

Other software: scikit-learn 1.6.1, XGBoost 2.1.4 (CPU build; the original used
a Colab GPU), google-cloud-bigquery 3.47.2, goccy/bigquery-emulator built from
source (`go install ...@latest`, 2026-12-20).

Concurrency note: the ML runs (section 4) overlapped with BigQuery-emulator
loading, so their fit times are indicative only. The benchmark (section 5) ran
with nothing else active.

## 2. Data

| Item | Value | Source / check |
|---|---|---|
| Raw trips | 1,458,644 rows, 11 columns, 200.6 MB CSV | HF mirror of Kaggle `train.csv`; first row `id2875421` = notebook's `df.head()` |
| Unique ids | 1,458,644 | |
| Content duplicates (all columns but id) | 7 | not visible to the notebook's `duplicated()` |
| `dropoff - pickup != trip_duration` | 0 rows | consistent source |
| Date range | 2016-01-01 00:00:17 to 2016-06-30 23:59:39 | |
| Weather | 366 days, rebuilt from NOAA GHCN-Daily USW00094728 | 1-5 Jan identical to notebook output |
| Cleaned rows (notebook / Spark `id` mode) | 1,445,005 | identical |
| Cleaned rows (Spark default `content` mode) | 1,445,000 | 5 surviving duplicates removed |
| Pickup zones | 730 | as in the report |

Per-step counts: `results/spark_pipeline_summary_content.json` and
`results/spark_pipeline_summary_id.json`.

| step | rows (content mode) | rows (id mode) |
|---|---:|---:|
| raw | 1,458,644 | 1,458,644 |
| after null removal | 1,458,644 | 1,458,644 |
| after duplicate removal | 1,458,637 | 1,458,644 |
| 0 < trip_duration < 7200 | 1,456,385 | 1,456,391 |
| 0 < passenger_count ≤ 6 | 1,456,321 | 1,456,327 |
| NYC bounding box | 1,456,311 | 1,456,317 |
| 1 < speed_kmph < 100 | 1,445,000 | 1,445,005 |

Spark pipeline wall time (full run incl. per-step counts, validation and
writing trips + 5 aggregates): 56.0 s (content) / 52.2 s (id), local[*] on 4 cores.
Output: 8 Parquet files, 97 MB.

## 3. Pandas vs Spark output consistency

`python -m nyctaxi.compare` joins the original Pandas output and the Spark
output on `id` and compares all shared columns (34). Floats: `|a-b| <= 1e-9 +
1e-9·|b|`; everything else exact.

| | id mode (`results/pandas_vs_spark_consistency_idmode.json`) | content mode (`results/pandas_vs_spark_consistency.json`) |
|---|---|---|
| rows Pandas / Spark / matched | 1,445,005 / 1,445,005 / 1,445,005 | 1,445,005 / 1,445,000 / 1,445,000 |
| ids only on one side | 0 / 0 | 5 / 0 (the removed duplicates) |
| `pickup_zone`, time features, weather, `congestion_level` | identical | identical except as below |
| `speed_kmph` | 3 rows differ, max 6.4e-9 | same |
| `direction` | 1 row differs, max 1.5e-9 | same |
| `pickup_hour_count` | identical | 298,183 rows differ by 1-2 (4 hours lost a duplicate) |
| `temp_deviation` | identical | all rows shift by ≤ 2.1e-5 (mean over 5 fewer trips) |
| `speed_rank` / `congestion_level` | identical | 3,093 ranks / 6 labels differ in the affected zone-hours |

The float differences are last-bit differences between NumPy's and the JVM's
`sin/cos/asin/atan2`. Content-mode differences are the intended effect of
removing duplicates, not drift.

## 4. Task 1 (trip duration) reproduction and integration

Outputs: `results/trip_duration_*.json` (metrics, CV results, best parameters,
segment analysis, top features), logs `results/logs_ml_*.txt`.

| run | input rows | train / test | LR MAE / RMSE / R² | XGB MAE / RMSE / R² | XGB fit |
|---|---:|---|---|---|---|
| report (original, GPU) | 1,445,005 | 1,156,004 / 289,001 | 268.27 / 392.82 / 0.638 | 167.05 / 261.60 / 0.84 | n/a |
| Pandas, full RandomizedSearchCV | 1,445,005 | 1,156,004 / 289,001 | 268.27 / 392.82 / 0.6381 | 166.93 / 261.44 / 0.8397 | 724 s (16 fits) |
| Spark id mode, best params | 1,445,005 | same split | 268.27 / 392.81 / 0.6381 | 166.93 / 261.44 / 0.8397 | 51 s |
| Spark content mode, full search | 1,445,000 | 1,156,000 / 289,000 | 268.59 / 393.24 / 0.6369 | 166.82 / 262.01 / 0.8388 | 536 s |
| Pandas, best params | 1,445,005 | same split | 268.27 / 392.82 / 0.6381 | 166.93 / 261.44 / 0.8397 | 53 s |
| Pandas, best params, leakage-safe | 1,445,005 | same split | 268.28 / 392.83 / 0.6381 | 166.96 / 261.59 / 0.8395 | 57 s |

CV RMSE of the 5 sampled configurations (Pandas run): 271.41, 271.97, 267.34,
269.06, **263.48** (best: max_depth 10, n_estimators 700, learning_rate 0.03,
subsample 0.8, colsample_bytree 1.0, min_child_weight 1, reg_lambda 1). The
Spark content-mode search selected the same configuration.

Segments (Pandas tuned model, test set): rainy trips R² 0.840, non-rainy
0.840, peak 0.843, off-peak 0.837, **long trips (≥ 90th percentile) R² 0.321**,
short/medium 0.746. Top features: `distance_km` (0.32 gain share), then
`pickup_hour`, `pickup_day`, `direction`, zone 40.77_-73.95.

Observations:

* Linear Regression matches the report to all printed digits, which also
  validates the rebuilt weather file (weather features enter the model).
* XGBoost differs from the report by 0.12 s MAE; the report's own RMSE appears
  as both 261.60 and 261.20. CPU vs GPU histogram building explains differences
  of this size.
* The id-mode Spark output gives the same XGBoost metrics as Pandas; the
  Linear Regression RMSE differs in the second decimal (392.81 vs 392.82), from
  the 1e-9 float differences above.
* Leakage-safe recomputation of dataset-level features changes MAE by 0.03 s.

## 5. Pandas vs PySpark benchmark

Method: `nyctaxi.benchmark` (see `docs/architecture.md` and the module
docstrings). Fresh process per run; stages materialised; peak anonymous
resident memory (`RssAnon`) sampled every 50 ms (Spark: driver + JVM); Pandas
under a 12 GB address-space cap. Real data:
3 runs per size, medians reported. Synthetic (replicated, ~1 cm drop-off
offset per replica): 1 run per size. Raw: `results/benchmark/benchmark_results.json`;
tables: `results/benchmark/summary.md`.

**Total time and peak memory (median of runs; Spark session start-up of ~5 s is reported separately and not included in the total)**

| dataset | rows | synthetic | engine | runs | total s (min-max) | Spark startup s | peak memory MB (RssAnon) |
|---|---:|---|---|---:|---:|---:|---:|
| real_0.1 | 145,864 | no | pandas | 3 | 1.39 (1.38-1.41) |  | 284 |
| real_0.1 | 145,864 | no | spark | 3 | 16.54 (16.48-17.80) | 5.1 | 1911 |
| real_0.25 | 364,661 | no | pandas | 3 | 3.31 (3.23-3.37) |  | 466 |
| real_0.25 | 364,661 | no | spark | 3 | 21.41 (20.81-22.57) | 4.9 | 2184 |
| real_0.5 | 729,322 | no | pandas | 3 | 6.07 (6.03-6.81) |  | 780 |
| real_0.5 | 729,322 | no | spark | 3 | 25.70 (24.84-26.11) | 4.9 | 2308 |
| real_1.0 | 1,458,644 | no | pandas | 3 | 12.83 (12.77-13.23) |  | 1375 |
| real_1.0 | 1,458,644 | no | spark | 3 | 34.91 (34.46-34.98) | 4.6 | 3221 |
| synthetic_x2 | 2,917,288 | yes | pandas | 1 | 25.91 (25.91-25.91) |  | 2646 |
| synthetic_x2 | 2,917,288 | yes | spark | 1 | 51.04 (51.04-51.04) | 5.1 | 4766 |
| synthetic_x4 | 5,834,576 | yes | pandas | 1 | 59.15 (59.15-59.15) |  | 5174 |
| synthetic_x4 | 5,834,576 | yes | spark | 1 | 81.34 (81.34-81.34) | 5.4 | 6989 |
| synthetic_x8 | 11,669,152 | yes | pandas | 1 | 120.14 (120.14-120.14) |  | 10421 |
| synthetic_x8 | 11,669,152 | yes | spark | 1 | 122.59 (122.59-122.59) | 5.5 | 8967 |
| synthetic_x16 | 23,338,304 | yes | spark | 1 | 244.42 (244.42-244.42) | 5.7 | 9015 |
| synthetic_x32 | 46,676,608 | yes | spark (64 shuffle partitions) | 1 | 488.53 (488.53-488.53) | 5.4 | 8915 |

**Stage times in seconds (median)**

| dataset | engine | load | clean | features | window | aggregate | write |
|---|---|---:|---:|---:|---:|---:|---:|
| real_0.1 | pandas | 0.33 | 0.16 | 0.50 | 0.09 | 0.07 | 0.24 |
| real_0.1 | spark | 4.47 | 2.40 | 3.14 | 2.34 | 2.12 | 2.20 |
| real_0.25 | pandas | 0.79 | 0.47 | 1.24 | 0.22 | 0.14 | 0.41 |
| real_0.25 | spark | 5.14 | 3.17 | 4.25 | 3.86 | 2.43 | 2.64 |
| real_0.5 | pandas | 1.59 | 0.93 | 2.34 | 0.41 | 0.23 | 0.64 |
| real_0.5 | spark | 5.53 | 3.94 | 5.42 | 4.79 | 2.65 | 3.22 |
| real_1.0 | pandas | 3.10 | 2.23 | 4.91 | 0.90 | 0.47 | 1.31 |
| real_1.0 | spark | 6.92 | 5.45 | 8.21 | 7.11 | 2.83 | 4.13 |
| synthetic_x2 | pandas | 6.09 | 4.48 | 9.67 | 2.05 | 1.08 | 2.53 |
| synthetic_x2 | spark | 9.53 | 7.67 | 12.01 | 11.97 | 4.07 | 5.79 |
| synthetic_x4 | pandas | 14.16 | 10.23 | 22.26 | 4.39 | 2.52 | 5.58 |
| synthetic_x4 | spark | 17.47 | 14.42 | 17.63 | 19.34 | 3.77 | 8.71 |
| synthetic_x8 | pandas | 29.39 | 20.71 | 47.15 | 8.86 | 4.33 | 9.69 |
| synthetic_x8 | spark | 23.96 | 20.80 | 25.31 | 34.69 | 4.45 | 13.39 |
| synthetic_x16 | spark | 44.84 | 40.12 | 47.24 | 80.29 | 7.06 | 24.88 |
| synthetic_x32 | spark (64 shuffle partitions) | 92.21 | 80.43 | 87.26 | 157.64 | 25.48 | 45.52 |

**Speed ratio (Pandas total / Spark total; > 1 would mean Spark faster)**

| dataset | rows | ratio |
|---|---:|---:|
| real_0.1 | 145,864 | 0.08 |
| real_0.25 | 364,661 | 0.15 |
| real_0.5 | 729,322 | 0.24 |
| real_1.0 | 1,458,644 | 0.37 |
| synthetic_x2 | 2,917,288 | 0.51 |
| synthetic_x4 | 5,834,576 | 0.73 |
| synthetic_x8 | 11,669,152 | 0.98 |

**Runs that did not finish**

| dataset | engine | rows | status |
|---|---|---:|---|
| synthetic_x16 | pandas | 23,338,304 | MemoryError |
| synthetic_x32 | pandas | 46,676,608 | MemoryError |
| synthetic_x32 | spark | 46,676,608 | SparkOutOfMemory |

**Findings.**

* **On the real dataset Pandas is the better tool.** At 1,458,644 rows Pandas
  takes 12.8 s against 34.9 s for Spark (2.7x faster) and uses 1.4 GB against
  3.2 GB. At 146k rows the gap is 12x. Spark pays a fixed cost per stage for
  planning, task scheduling and shuffles, plus ~5 s to start the session.
* **Spark's time per row stops improving at ~8x and both engines then scale
  linearly.** Pandas costs ~9-10 µs per row at every size; Spark falls from
  113 µs per row at 146k rows to ~10.5 µs at 16x and 32x. The two meet at 8x
  (11.7 M rows: 120.1 s vs 122.6 s, ratio 0.98). On this 4-core machine Spark
  is not faster at any size that both engines can process.
* **Memory is the deciding difference.** Pandas needs ~0.9 GB per million rows
  (10.4 GB at 8x) and fails at 16x and 32x under the 12 GB cap. Spark's memory
  rises to ~9 GB (8 GB heap plus overhead) and stays there at 16x and 32x
  because it spills to disk: it processed 23.3 M rows in 244 s and 46.7 M rows
  in 489 s on a 16 GB machine.
* **Spark still needs tuning to scale.** At 32x the default 16 shuffle
  partitions failed twice (`UNABLE_TO_ACQUIRE_MEMORY` in a sort/shuffle task); with
  64 partitions the run succeeded. The window rank (a sort by zone-hour) is
  Spark's most expensive stage at scale (158 of 489 s at 32x); for Pandas the
  feature stage dominates because the original code uses row-wise
  `apply(lambda ...)` for `day_type` and `is_peak_hour`.
* **When to use which.** For this project's real data (200 MB, 1.46 M rows)
  Pandas is sufficient and faster. Spark becomes necessary when the data no
  longer fits comfortably in one machine's memory (here, beyond ~12 M rows on
  16 GB) or when a cluster is available; the full 2016 NYC TLC yellow-taxi data
  (~130 M trips) would be such a case. All scaling results above 1.46 M rows use
  replicated synthetic data.

### Errors and corrections during benchmarking

* First synthetic pass (discarded): replicas differed only by id, so the
  content de-duplication removed them and every later stage ran on 1x data
  (Pandas `features` took ~3.3 s at 4x, 8x and 16x alike). The generator now
  shifts each replica's drop-off longitude by `i·1e-7` degrees; `rows_out`
  in the raw results confirms that replicas survive cleaning.
* Memory measurement was changed twice before the final run, and all reported
  numbers come from the final method (peak of `RssAnon`, anonymous resident
  memory, from `/proc/<pid>/status`, summed over the Python driver and the JVM):
  1. Summed per-process memory (plain RSS, and RssAnon at first) reported up to
     18 GB on a 16 GB machine. Diagnosis: when
     the JVM forks helpers (`jspawnhelper`, `rm -rf` of block-manager dirs), the
     child briefly maps the JVM's pages copy-on-write and was counted as a second
     JVM. JVM-forked children are now excluded.
  2. Sampling PSS from `smaps` avoided double counting but slowed Spark runs by
     ~20-30 % (reading `smaps` walks the JVM's address space). Dropped.
  Final table: Pandas from the `RssAnon` pass (one process, unaffected by forks),
  Spark from a full re-run after JVM-forked children were excluded.
* The final run was on a different (slower) host session than the first
  passes: Pandas at 1x took 12.8 s here vs 9.6 s earlier, Spark 34.9 s vs 31 s.
  Only the final, complete run is reported; superseded raw files are not kept.
* Spark at 32x with 16 shuffle partitions failed twice with
  `SparkOutOfMemoryError: UNABLE_TO_ACQUIRE_MEMORY` in a sort/shuffle task;
  it succeeded with `SPARK_SHUFFLE_PARTITIONS=64`. Both outcomes are in
  `benchmark_results.json`.

## 6. BigQuery (emulator)

Outputs: `results/bigquery/emulator/` (load stats, query stats, one CSV per
query, `crosscheck_vs_pandas.json`).

* Load: `trips` 1,445,000 rows (= Parquet row count, checked by the loader) in
  76 NDJSON jobs, 172 s; 5 aggregate tables (730, 4,358, 168, 6,545, 182 rows).
  The emulator cannot ingest Parquet and mishandles multi-chunk uploads, hence
  20k-row JSON chunks on this path only; real BigQuery loads the Parquet files.
* Table metadata as created: `TimePartitioning(field='pickup_date', type_='DAY')`,
  clustering `['pickup_zone', 'pickup_hour', 'day_type']`.
* Queries: 10/10 succeeded. Client-side times on the emulator (SQLite-backed,
  not meaningful for BigQuery): 9 to 49 s per query.
* Cross-check (`scripts/crosscheck_sql.py`): every exact column of all 10
  queries matches Pandas recomputed from the Parquet output (tolerance: SQL
  rounding). `APPROX_QUANTILES` on the emulator deviates from exact quantiles by
  up to 316 % (Q5 medians) and 83 % (Q6 p90): the emulator's approximate
  quantile is unreliable at this size, so those columns are not used.
* Bug found: Q7 originally aliased `SUM(trips) AS trips` and then used
  `HAVING SUM(trips)`, which BigQuery resolves to the alias ("aggregations of
  aggregations are not allowed"). Fixed by renaming the alias.
* Emulator behaviour worth knowing: SQL errors come back as HTTP 500, which the
  Python client retries forever; the query runner disables retries in emulator
  mode.
* Not measured (needs a real project): dry-run bytes, bytes billed, slot time,
  partition pruning, clustering. `--demo-storage` implements these measurements.

## 6b. BigQuery (real Google Cloud project, sandbox)

Run by the project owner on 2026-12-21 from a MacBook (`make bq-load`,
`make bq-queries`) against a BigQuery **sandbox** project (no billing
account). Outputs: `results/bigquery/real/`.

* Sandbox constraint: the dataset's default partition expiration is 60 days and
  cannot be removed; BigQuery expires partitions by partition date, so a
  `pickup_date`-partitioned table loses every 2016 partition at once. The first
  attempt created the table with `expiration_ms=5184000000`. The loader now
  detects this (`BQ_TABLE_LAYOUT=auto`) and builds `trips` without partitions,
  clustered by `pickup_date, pickup_zone, pickup_hour, day_type`.
* Load: `trips` 1,445,000 rows (= Parquet) in 8 Parquet load jobs, 183.4 s
  (upload-bound), logical size 416,415,485 bytes; 5 aggregates loaded with
  matching row counts (5.0 to 7.0 s each).
* Queries: 10/10 succeeded in two runs (`query_stats.json`, `query_stats_run2.json`); server time 0.17 to 1.28 s (run-to-run variation up to 0.76 s, Q06); identical bytes in both runs; 23.1 to 85.3 MB
  processed per query (5.6 to 20.5 % of the table), 585.1 MB in total; dry-run
  bytes equal processed bytes for every query (all cover the full date range).
  Bytes = rows x referenced column widths (Q01: 1,445,000 x 16 B = 23,120,000).
* Cross-check (`scripts/crosscheck_sql.py --sql-results results/bigquery/real`):
  every exact column of all 10 queries matches Pandas; `APPROX_QUANTILES` max
  relative error 0.16 % (Q05 median) and 0.07 % (Q06 p90).
* Emulator vs real: 7 of 10 CSVs byte-identical; Q07 differs only in the order
  of two tied rows; Q05/Q06 differ only in the approximate-quantile columns.
* Storage experiment (`--demo-storage`) failed: `CREATE OR REPLACE` could not
  replace a `trips_unclustered` table left partitioned by the first attempt.
  Fixed (the table is dropped first); the second run used the code from before
  the fix and failed the same way, so no clustering or pruning saving is reported.
* The owner's Spark run on the Mac produced identical row counts at every
  cleaning step (242 s on that machine).

## 7. Tests

`pytest -q`: 38 passed, 1 skipped (BigQuery round-trip, needs `BQ_EMULATOR_HOST`).
With a fresh bigquery-emulator running (`BQ_EMULATOR_HOST=http://127.0.0.1:9050 pytest -m bigquery`),
the round-trip test passes as well: 1 passed in 31 s (loads the fixture through the
real loader, runs all 10 queries, compares top zones with the Spark aggregates).

## 8. Deviations from the original implementation

| Deviation | Why | Effect |
|---|---|---|
| Content de-duplication by default | 7 hidden duplicate pairs | 5 fewer rows; `dedupe_mode: id` restores exact parity |
| Null handling, malformed timestamps -> dropped and counted | robustness; raw data has none | no effect on this data |
| XGBoost on CPU | no GPU available | MAE 166.93 vs 167.05 |
| pandas pinned to 2.2.3 | pandas 3 breaks categorical detection | none |
| Weather rebuilt from NOAA | Kaggle unreachable | LR metrics identical to report |
