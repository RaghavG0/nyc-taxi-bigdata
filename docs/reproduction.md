# Reproduction guide

Every number in `docs/experiments.md` and the updated report comes from the
commands below. Outputs land in `results/` (small JSON/CSV/PNG, committed) and
`data/` (large, git-ignored).

## 0. Requirements

* Python 3.10+ (tested 3.12), Java 17 or 21 (tested OpenJDK 21) for PySpark 4.
* ~2 GB free disk for data + Parquet; 8 GB RAM is enough for the real data,
  16 GB for the synthetic ×8 benchmark.
* Optional: a Google Cloud project with BigQuery for the warehouse stage.

```bash
git clone https://github.com/RaghavG0/nyc-taxi-bigdata && cd nyc-taxi-bigdata
git checkout feature/spark-bigquery-extension
python -m venv .venv && source .venv/bin/activate
make setup              # pip install -r requirements.txt && pip install -e .
cp .env.example .env    # only needed for BigQuery; never commit .env
```

## 1. Data

```bash
make data               # scripts/download_data.sh
```

Downloads the Kaggle `train.csv` (Hugging Face mirror, row count and first row
verified) and rebuilds the Central Park weather file from NOAA GHCN-Daily. If
you have the original Kaggle weather CSV, copy it to
`data/raw/weather_data_nyc_centralpark_2016.csv` first and it is used as-is.

## 2. Spark pipeline (local, no credentials)

```bash
make spark              # python -m nyctaxi.spark.pipeline
```

Writes `data/processed/trips/*.parquet`, `data/processed/aggregates/*/` and
`results/spark_pipeline_summary_content.json` (row counts after every cleaning
step + validation). Options: `--dedupe-mode id` reproduces the notebook's row
set exactly, `--no-congestion`, `--no-stats`, `--out DIR`.

## 3. Pandas vs Spark consistency

```bash
make compare
```

Runs the original Pandas code and the Spark pipeline and joins them on `id`.
Writes `results/pandas_vs_spark_consistency_idmode.json` (exact-parity mode) and
`results/pandas_vs_spark_consistency.json` (default de-duplication).

## 4. Original Task 1 model on Spark output

```bash
make ml        # full RandomizedSearchCV as in the notebook (~10-15 min on 4 CPU cores)
make ml-fast   # best parameters only (~1 min)
# variants
python -m nyctaxi.ml.trip_duration --source pandas --search original   # original Pandas input
python -m nyctaxi.ml.trip_duration --source spark --search fixed --params '<json>' --leakage-safe
```

A GPU is used automatically if the installed XGBoost has CUDA support.

## 5. Benchmark

```bash
make benchmark   # ~30 min; each run is a fresh process
```

Writes `results/benchmark/benchmark_results.json` (every run),
`summary.md`, `summary.csv`, `benchmark_scaling.png`, `benchmark_stages.png`.
Run it on an otherwise idle machine; the script does not control for other load.

## 6. BigQuery

### 6a. Real BigQuery

1. Create or pick a project and enable the BigQuery API
   (`gcloud services enable bigquery.googleapis.com`).
2. Authenticate without putting a key in the repo:
   `gcloud auth application-default login`
   (or a service-account key stored outside the repo, referenced by
   `GOOGLE_APPLICATION_CREDENTIALS`).
3. Set `GCP_PROJECT_ID` (and optionally `BQ_DATASET`, `BQ_LOCATION`) in `.env`.
4. Permissions needed by the identity you use:
   * `roles/bigquery.jobUser` on the project (run load and query jobs),
   * `roles/bigquery.dataEditor` on the dataset (or on the project, so the
     loader can create the `nyc_taxi` dataset),
   * only for the GCS path: `roles/storage.objectViewer` on the bucket.
5. **BigQuery sandbox (no billing account):** the sandbox gives every dataset a
   60-day default partition expiration that cannot be removed. BigQuery expires a
   partition by its partition date, so every 2016 partition would be dropped as
   soon as it is loaded. With the default `BQ_TABLE_LAYOUT=auto` the loader
   detects this before uploading and creates `trips` **without partitions,
   clustered by `pickup_date, pickup_zone, pickup_hour, day_type`**, so date
   filters can still skip storage blocks. All ten queries are unchanged;
   `--demo-storage` then measures date-filter and zone-filter bytes against an
   unclustered copy instead of partition pruning. Tables in the sandbox expire
   60 days after creation. To get the date-partitioned layout, link a billing
   account (this data stays inside the free tier), clear the dataset defaults
   and load again:

   ```bash
   bq update --default_partition_expiration 0 --default_table_expiration 0 YOUR_PROJECT:nyc_taxi
   ```

   `BQ_TABLE_LAYOUT=partitioned` forces date partitions (and fails early in the
   sandbox); `BQ_TABLE_LAYOUT=clustered` forces the unpartitioned layout.

6. Load and query:

```bash
make bq-load       # creates nyc_taxi.trips (partitioned + clustered) and 5 aggregate tables
make bq-queries    # runs sql/*.sql, saves CSV + job stats, measures pruning/clustering
```

For the full table, staging in GCS is faster than 8 local uploads:

```bash
gsutil -m cp data/processed/trips/*.parquet gs://YOUR_BUCKET/nyc_taxi/trips/
python -m nyctaxi.bigquery.loader --gcs-uri gs://YOUR_BUCKET/nyc_taxi/trips
```

Cost: the table is well under 1 GB, so the ten queries and the storage
experiment together scan a few GB at most (BigQuery bills a 10 MB minimum per
table per query). Load jobs are free.

### 6b. Local emulator (used before a Google Cloud project was available)

No Google Cloud credentials were available, so the warehouse code was exercised
against the open-source
[`goccy/bigquery-emulator`](https://github.com/goccy/bigquery-emulator):

```bash
go install github.com/goccy/bigquery-emulator/cmd/bigquery-emulator@latest
bigquery-emulator --project=local-test --dataset=nyc_taxi --port=9050 --database=/tmp/emu.db &
export BQ_EMULATOR_HOST=http://127.0.0.1:9050 GCP_PROJECT_ID=local-test
python -m nyctaxi.bigquery.loader --out results/bigquery/emulator/load_stats.json
python -m nyctaxi.bigquery.queries
BQ_EMULATOR_HOST=http://127.0.0.1:9050 pytest -m bigquery   # round-trip test
```

The emulator checks that tables, schemas, loads and SQL work and that the
results are right. It does **not** prune partitions, use clustering or report
real bytes processed, so it says nothing about BigQuery performance.

## 7. Tests

```bash
make test           # unit + Spark integration tests on bundled fixtures (~40 s)
```

The BigQuery round-trip test runs only when `BQ_EMULATOR_HOST` is set.
