# NYC Taxi Analytics: Big Data extension (PySpark + BigQuery)

A 2016 NYC Yellow Taxi analytics project (1,458,644 trips) originally built as a
Pandas / scikit-learn / XGBoost Colab notebook, extended into a batch data
engineering pipeline:

```
Raw CSV ─► PySpark (schema, cleaning, features, aggregates) ─► Parquet ─┬─► BigQuery (partitioned + clustered) ─► SQL analytics
                                                                        └─► original Task 1 model (scikit-learn / XGBoost)
```

* **Original work is preserved.** `original/` holds the notebook and report
  exactly as submitted. The notebook logic is ported (not rewritten) into
  `nyctaxi.pandas_pipeline` and `nyctaxi.ml.trip_duration`.
* **The Spark pipeline reproduces the original preprocessing record for record**:
  same 1,445,005 rows, same 730 zones, and 34 shared columns equal on every
  row (floats within 7e-9), including the Task 3 congestion labels.
* **The original Task 1 result reproduces.** Linear Regression gives exactly
  the report's numbers (MAE 268.27 s, RMSE 392.82 s, R² 0.638); the tuned
  XGBoost gives MAE 166.93 s, RMSE 261.44 s, R² 0.8397 (report: 167.05 / 261.6 /
  0.8395). Training from Spark output gives the same metrics.
* **Measured, not assumed:** Pandas vs PySpark timings and memory at four real
  data sizes plus replicated (synthetic) sizes; see
  [`docs/experiments.md`](docs/experiments.md). On the real data (1.46 M rows,
  4-core machine) Pandas is faster: 12.8 s vs 34.9 s end to end. The gap closes
  as data grows (8x: 120.1 s vs 122.6 s); at 16x and 32x (23 M and 47 M rows)
  Pandas hits its 12 GB memory cap while Spark finishes in 244 s and 489 s
  (32x needed 64 shuffle partitions). Spark never got faster per row on this
  single machine; its value here is bounded memory.

![Pandas vs PySpark scaling](results/benchmark/benchmark_scaling.png)

**BigQuery runs on Google Cloud.** All 1,445,000 trips and 5 aggregate
tables were loaded into a real BigQuery project, with row counts verified.
The 10 SQL queries ran in 0.2 to 1.3 s each (two runs, identical bytes) and read 23 to 85 MB each (6 to
20 % of the 416 MB table, because only referenced columns are scanned). Every
exact result matches an independent Pandas recomputation
([`results/bigquery/real/`](results/bigquery/real)). The project was a
BigQuery sandbox, whose forced 60-day partition expiration would delete 2016
date partitions, so the table there is clustered by date instead of
partitioned. Partition pruning and the clustering saving are not yet measured,
and none is claimed. Section 6 of [`docs/reproduction.md`](docs/reproduction.md)
gives the commands.

The full write-up is the [extended report (PDF)](docs/report/NYC_Taxi_Analytics_Report_BigData.pdf).

## Documentation

| Document | Contents |
|---|---|
| [`docs/implementation_audit.md`](docs/implementation_audit.md) | the original system, what was reusable, 11 problems found, what reproduces |
| [`docs/architecture.md`](docs/architecture.md) | components, data flow, design decisions, Pandas/Spark semantic differences |
| [`docs/experiments.md`](docs/experiments.md) | experiment log: environment, counts, consistency, ML, benchmark, SQL results |
| [`docs/reproduction.md`](docs/reproduction.md) | step-by-step commands, BigQuery setup and IAM permissions |
| [`docs/report/`](docs/report/) | updated project report (Markdown source + PDF) |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
make setup          # dependencies + editable install (needs Java 17/21 for Spark)
make data           # trips (Kaggle mirror, verified) + weather (NOAA rebuild)
make spark          # PySpark pipeline -> data/processed/   (no cloud needed)
make compare        # Pandas vs Spark record-level consistency
make ml-fast        # original Task 1 model trained from the Spark output
make test           # 29 tests, ~40 s
make benchmark      # Pandas vs PySpark, ~30 min
# BigQuery (needs GCP_PROJECT_ID + `gcloud auth application-default login`)
make bq-load && make bq-queries
```

## Repository layout

```
original/                     untouched notebook + report (source of truth)
configs/pipeline.yaml         non-secret settings (paths, Spark, BigQuery dataset)
.env.example                  template for GCP project / dataset (copy to .env, never commit)
src/nyctaxi/
  definitions.py              every threshold and feature definition, shared by Pandas and Spark
  config.py                   YAML + env configuration, logging
  pandas_pipeline/            notebook cells 4, 6, 14 as functions (reference implementation)
  spark/                      session, ingest (schemas), transforms, aggregates, pipeline CLI
  compare.py                  record-level Pandas vs Spark comparison
  ml/trip_duration.py         original Task 1 (input from Pandas or Spark), leakage-safe variant
  benchmark/                  workloads + driver (fresh process per run, peak RSS sampling)
  bigquery/                   client (ADC / emulator), schema, loader, query runner
sql/                          10 analytical BigQuery queries (templated by table and date range)
scripts/                      data download, weather rebuild, benchmark summary, SQL cross-check, figures
tests/                        unit + Spark integration tests on bundled fixtures
results/                      small committed outputs: JSON/CSV/PNG of every experiment
docs/                         audit, architecture, experiments, reproduction, updated report
```

## What is original and what is new

| Original (Colab notebook, 2026 group project) | New in this extension |
|---|---|
| Pandas cleaning + feature engineering | Same logic as importable functions; PySpark re-implementation with explicit schemas, null handling, content de-duplication, validation |
| Weather merge | Spark broadcast join; weather file rebuild from NOAA |
| Task 1: LinearRegression + XGBoost RandomizedSearchCV | Unchanged model code; runs from Pandas or Spark output; leakage-safe variant; GPU/CPU detection |
| Task 2 / Task 3 (other team members) | Untouched; their inputs (zone aggregates, congestion labels) are produced by Spark and the warehouse |
| — | Parquet outputs, 5 demand aggregates |
| — | BigQuery schema with partitioning/clustering, loader, 10 SQL analyses, job statistics |
| — | Pandas vs PySpark benchmark, consistency checks, tests, docs |

## Security

No credentials are stored in this repository. BigQuery uses Application
Default Credentials; `.env`, key files and data are git-ignored.
