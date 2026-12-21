---
title: "Smart City Traffic Analysis: Big Data Extension"
subtitle: "NYC Yellow Taxi 2016: original ML project extended with PySpark and BigQuery"
date: "December 2026"
---

**How to read this report.** Sections 1 and 2 summarise the original group
project (report and Colab notebook in `original/`, unchanged). Sections 3 to 10
describe the Big Data extension added afterwards. Every number in sections 6 to
9 was measured by the code in this repository; the commands are in
`docs/reproduction.md`. Original contributors (from the original report):
Abhishek Verma (data preprocessing, feature engineering, high-demand zones),
Alex Antony (trip-duration prediction), Tanmay Goel (congestion classification).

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
train.csv + weather.csv ──► Pandas cleaning and features (1,445,005 rows x 31 columns)
        ├─► Task 1: ColumnTransformer + LinearRegression / XGBoost, 80/20 split
        ├─► Task 2: zone aggregates -> KMeans / DBSCAN
        └─► Task 3: zone-hour speed-rank labels -> 4 classifiers (150k sample)
```

Cleaning keeps trips with 0 < duration < 7,200 s, 1 to 6 passengers,
coordinates inside lon [-80, -70] and lat [35, 45], and 1 < speed < 100 km/h.
Features: pickup hour / weekday / month, weekday-weekend flag, haversine
distance, speed, peak-hour flag (7-10 and 17-20), a ~1 km² pickup zone
(`round(lat, 2)_round(lon, 2)`), trips per hour of day, travel direction, and
daily weather (temperature, precipitation, snow, rain flags).

An audit of the notebook before extending it (`docs/implementation_audit.md`)
found, among others:

* Task 1 cells have **no saved outputs**, so the report's XGBoost numbers could
  not be checked from the notebook (re-run here, see section 8).
* Task 3 uses `speed_kmph` as an input while the label is the rank of
  `speed_kmph` inside its zone-hour, so its 83.5 % accuracy mostly measures how
  well a model recovers one of its own inputs.
* `temp_category` applies Celsius bins to Fahrenheit temperatures (72.8 % of
  trips fall outside every bin) and `heavy_rain` (> 5 inches) is never true.
* 7 pairs of trips are identical except for their `id`; the notebook's
  duplicate check included `id` and reported none.

These quirks are documented and **kept** in the reproduction so that original
results stay comparable.

# 3. Why a Big Data extension

The notebook works for 200 MB on one machine, but it has properties that do not
scale or cannot be shared:

* everything is held in memory at once; peak memory grows linearly with input
  (measured in section 6);
* the processed data exists only inside a Colab session, so analysis cannot be
  repeated or queried by others without re-running the notebook;
* there is no schema, no validation and no record of row counts per step.

The extension adds a distributed processing engine (Apache Spark) whose memory
use does not grow with the input, a columnar hand-off format (Parquet), and an
analytical warehouse (Google BigQuery) for SQL reporting. It deliberately does
**not** add orchestration or streaming systems: the input is a static batch
file and a `Makefile` is enough to run the stages in order.

# 4. New architecture and data flow

![Extended architecture. Blue: original logic, preserved. Orange: new components.](../figures/architecture.png)

```
Raw CSV ─► PySpark ingest (explicit schema) ─► clean ─► features ─► congestion label
       ─► Parquet (trips + 5 aggregates) ─┬─► BigQuery: partitioned, clustered fact table ─► SQL analytics
                                          └─► original Task 1 model (scikit-learn / XGBoost)
```

All thresholds and feature definitions live in one module
(`nyctaxi.definitions`) imported by both the Pandas port of the notebook and the
Spark pipeline, so the two cannot drift apart.

# 5. Apache Spark implementation

![Spark pipeline stages.](../figures/spark_flow.png)

**Ingestion.** The trip CSV is read with an explicit `StructType`; timestamps
are read as strings and parsed with `try_to_timestamp`, so a malformed value
becomes a counted null instead of failing the job. Timestamps are
`TIMESTAMP_NTZ` (local NYC time without zone), which matches Pandas and maps to
BigQuery `DATETIME`. Each record keeps its file position (`source_row`),
computed from `monotonically_increasing_id` plus per-partition offsets, because
the original train/test split depends on row order.

**Cleaning.** Rows with nulls in required columns are dropped; duplicates are
removed either by `id` (the notebook's behaviour) or by content (default, which
also removes the 7 hidden duplicate pairs); then the original filters. Row
counts after every step are recorded:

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

**Features.** All notebook features are rebuilt with Spark column
expressions. Three Pandas behaviours needed explicit handling: NumPy rounding
(`rint(x·100)/100`, because Spark's `round` is half-up on the decimal value and
gives different zones for some coordinates), Monday-first weekday numbering,
and Pandas' average-tie percentile rank for the congestion label. Dataset-level
features (`pickup_hour_count`, `temp_deviation`) are small aggregates joined
back with a broadcast join rather than windows over all rows; weather is a
broadcast join on pickup date.

**Aggregates and output.** Five demand tables are produced (zone, date-hour,
zone-hour, day-of-week × hour, daily with weather). The trip table is written as
8 Parquet files range-partitioned and sorted by pickup time (97 MB, versus
200 MB of CSV), so Parquet min/max statistics allow date pruning without
creating 182 small per-day directories.

**Consistency with the original pipeline.** Both outputs were joined on `id`
and all 34 shared columns compared:

| mode | rows (Pandas / Spark / matched) | columns differing |
|---|---|---|
| `dedupe_mode: id` | 1,445,005 / 1,445,005 / 1,445,005 | none beyond float rounding: `speed_kmph` (3 rows, max 6.4e-9) and `direction` (1 row, 1.5e-9) |
| `dedupe_mode: content` | 1,445,005 / 1,445,000 / 1,445,000 | as above, plus the dataset-level features that depend on the 5 removed duplicates (`pickup_hour_count` lower by 1-2 in 4 of 24 hours, `temp_deviation` by ≤ 2.1e-5, `speed_rank` in the affected zone-hours, congestion label for 6 trips) |

# 6. Pandas vs PySpark benchmark

**Method.** The same six-stage workload (load, clean, features, window rank,
five aggregations, Parquet write) is implemented once per engine using the
project's own code. Every run is a fresh process; each stage is fully
materialised before its timer stops (`cache().count()` for Spark). Peak
anonymous resident memory (`RssAnon`) is sampled every 50 ms (for Spark, the
Python driver plus the JVM). Real data
sizes are prefixes of the real file (which is in random order); larger sizes are
**synthetic**: the real file replicated with new ids and a ~1 cm drop-off
offset so that replicas are not removed as duplicates. Pandas runs under a
12 GB address-space limit so that a run that does not fit fails cleanly.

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

![End-to-end time vs input size (log-log). Hollow markers are synthetic data.](../../results/benchmark/benchmark_scaling.png)

![Stage times on the full real dataset.](../../results/benchmark/benchmark_stages.png)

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

# 7. BigQuery warehouse

**Schema.** `nyc_taxi.trips` holds one row per cleaned trip (35 columns, the
Spark output). It is **partitioned by `pickup_date`** (182 daily partitions;
every analytical query is bounded by date) and **clustered by `pickup_zone,
pickup_hour, day_type`** (the zone is the main filter and grouping key; hour
and day type are the next ones). Timestamps are `DATETIME` because the source
has no time zone. The five Spark aggregates are loaded as small unpartitioned
tables.

**Loading.** `nyctaxi.bigquery.loader` creates the dataset and table, loads
Parquet from local files or from a GCS prefix, and fails if the table row count
differs from the Parquet row count. Credentials come only from Application
Default Credentials; nothing secret is in the repository.

**SQL analytics** (`sql/`, all parameterised by table and date range):

| # | Question | Key result (Jan-Jun 2016) |
|---|---|---|
| 1 | Daily volume + 7-day average | 182 days, 7,940 trips/day on average |
| 2 | Hour-of-day volume | busiest hour 18:00 (496 trips/day), quietest 05:00 |
| 3 | Top pickup zones | top zone 40.76_-73.97 holds 6.2 % of all trips; top 4 zones 22.7 % |
| 4 | Weekday vs weekend | 07:00 has 3x more trips on weekdays; 01:00-03:00 has 3-4x more on weekends |
| 5 | Duration by zone and period | in 14 of the 15 busiest zones, time per km is highest at midday (11-16 h, median 327 s/km), not in the peaks (297 s/km) |
| 6 | Peak vs off-peak duration | weekday peak: 273 s/km vs 238 s/km off-peak; weekend almost flat (223 vs 216) |
| 7 | Zone congestion (original label) | every zone has 33 % "High" trips by construction; ranking by the speed at which a trip becomes "High" puts 40.76_-73.98 (Midtown) slowest at 9.2 km/h |
| 8 | Rain vs dry days | 58 rain days: no measurable change in trips/day (7,928 vs 7,945) or speed |
| 9 | Monthly vendor and passenger mix | vendor 2 share 53-54 %, 71 % solo trips, stable across months |
| 10 | Data-quality checks | 1,445,000 rows, 0 violations on every rule |

**Execution status.** No Google Cloud credentials were available while this
extension was built. The loader and all ten queries were therefore run against
a **local BigQuery emulator** (`goccy/bigquery-emulator`) holding all 1,445,000
trips. All ten queries ran, and every exact column (counts, sums, averages,
ratios) matched an independent Pandas recomputation from the Parquet output.
The emulator's `APPROX_QUANTILES` results were up to 80 % off at this data size,
so median/p90 columns from the emulator are not reported. Running the queries on
the emulator also exposed a real bug (an outer alias that shadowed a column
inside `HAVING SUM(...)`), which was fixed. The emulator does not prune
partitions, use clustering or report real bytes scanned, so **no BigQuery
performance figures are claimed**. `python -m nyctaxi.bigquery.queries
--demo-storage` measures partition pruning (dry-run bytes for full table vs one
month vs one day) and clustering (bytes processed on the clustered table vs an
unclustered copy) once a project is configured.

# 8. Integration with the original ML pipeline

The Task 1 code (feature selection, `ColumnTransformer`, 80/20 split with
`random_state=42`, Linear Regression, XGBoost with the same
`RandomizedSearchCV` space) was moved unchanged into
`nyctaxi.ml.trip_duration`. It can read the feature table from the original
Pandas code or from the Spark Parquet output (reordered by `source_row` so the
split is the same). The feature list is explicit and asserted, so Spark-only
columns (`speed_rank`, `congestion_level`, `id`, `source_row`) cannot leak into
the model; `speed_kmph` stays excluded as in the original.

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

The full experiment log, including hardware, software versions, every
benchmark run, query timings on the emulator and all errors met during the
work, is `docs/experiments.md`. Main measured results:

* Spark reproduces the notebook's 1,445,005 rows and 730 zones; 34 columns
  match record by record.
* Task 1 reproduces from both pipelines (section 8).
* Benchmark: see section 6.
* SQL: 10/10 queries run on the emulator; exact columns verified against Pandas.
* 29 automated tests pass (one BigQuery round-trip test runs only with an emulator or project).

# 10. Limitations and future work

* **BigQuery was not run on Google Cloud.** Schema, loading and SQL are tested
  against an emulator only; bytes scanned, partition pruning and clustering
  effects remain to be measured with `--demo-storage` on a real project.
* **The real dataset is small for Spark.** At 1.46 M rows Pandas is faster on
  one machine; Spark's advantage here is bounded memory, not speed. Scaling
  beyond the real data uses replicated synthetic data, which has the same value
  distribution and therefore the same skew and group sizes as the real data,
  and may compress and aggregate differently from genuinely new trips.
* **Single machine.** Spark ran in local mode on 4 cores; no cluster run was made.
* **Weather data** was rebuilt from NOAA; it matches the original rows that
  could be checked and the reproduced Linear Regression metrics, but the full
  Kaggle file was not available for comparison.
* **Original quirks kept**: Celsius bins on Fahrenheit temperatures, a heavy-rain
  threshold that never fires, and Task 3's use of speed as both feature and label
  source. Fixing them would change the original results, so they are documented
  instead.
* Tasks 2 and 3 were not re-run; their inputs are now produced by the pipeline.
* Future work: run the warehouse stage on BigQuery and record the storage
  experiment; load the full 2016 TLC data (~130 M trips) where Spark's advantage
  would be measurable on real data; replace Task 3's speed feature with
  non-leaky inputs.
