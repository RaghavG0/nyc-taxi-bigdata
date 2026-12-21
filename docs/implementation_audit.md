# Implementation audit (before the Big Data extension)

Date: 2026-12-20. Scope: everything that existed before this extension, i.e.
`original/Group_Project.ipynb` (15 cells) and `original/NYC_Taxi_Analytics_Report.pdf`
(6 pages, "Smart City Traffic Analysis"). Both are committed unchanged on `main`.
The notebook is the source of truth; the report was checked against it.

## 1. Inventory

| Item | What it is | State |
|---|---|---|
| `Group_Project.ipynb` | Colab notebook: EDA (cell 2), cleaning + features (4), weather merge (6), Task 1 trip duration (8-10), Task 2 demand zones (12), Task 3 congestion (14) | Runs top to bottom on Colab. Uses `google.colab.files.upload/download`, so it does not run elsewhere unchanged. |
| `NYC_Taxi_Analytics_Report.pdf` | Group report, three contributors (Task 1 is credited to one member) | Numbers mostly match the notebook; differences listed in section 5. |
| Data | Kaggle *NYC Taxi Trip Duration* `train.csv` (1,458,644 rows, 11 columns) + Kaggle `weather_data_nyc_centralpark_2016.csv` (366 rows) | **Not included.** Uploaded manually into Colab each run. |
| Dependencies | pandas, numpy, matplotlib, seaborn, scikit-learn, xgboost | No requirements file, no versions recorded. |
| Models / outputs | Confusion-matrix PNGs written to `outputs/` by cell 14 | No saved models, no metrics files. |
| Tests, config, repo | none | The project had no Git repository. |

### Data used for this audit and the extension

* Trips: an exact copy of the Kaggle `train.csv` mirrored on Hugging Face
  (`datasets/Daniela-C/nyc_taxi`, file `nyc_taxi.csv`). Verified: 1,458,644 rows,
  1,458,644 unique ids, first row `id2875421 ... 455` identical to the
  notebook's printed `df.head()`, and the cleaned row count reproduces the
  notebook's printed shape `(1445005, 19)` exactly.
* Weather: Kaggle is not reachable from the build environment, so
  `scripts/reconstruct_weather.py` rebuilds the file from its upstream source,
  NOAA GHCN-Daily station USW00094728 (Central Park). The rebuilt rows for
  1-5 Jan 2016 are identical to the rows the notebook printed (42/34/38.0,
  40/32/36.0, 45/35/40.0, 36/14/25.0, 29/11/20.0, zero precipitation). The rest
  of the year could not be checked against the Kaggle file itself. If you have
  the Kaggle file, put it at `data/raw/weather_data_nyc_centralpark_2016.csv`
  and it is used instead.

## 2. End-to-end workflow of the original project

```
train.csv ──► cell 2 EDA (shape, nulls, duplicates, plots)
          └─► cell 4 cleaning + trip features ─► df (1,445,005 x 19)
weather.csv ─► cell 6 weather cleaning, left merge on date ─► df (1,445,005 x 31)
                     ├─► cells 8-10 Task 1: LinearRegression + XGBoost (RandomizedSearchCV), segment analysis
                     ├─► cell 12   Task 2: zone aggregates -> KMeans(k=4) / DBSCAN
                     └─► cell 14   Task 3: zone-hour speed-rank labels -> 4 classifiers on a 150k sample
```

Cleaning rules (cell 4), in order: drop `id`, `store_and_fwd_flag`;
`0 < trip_duration < 7200`; `0 < passenger_count <= 6`; pickup and drop-off
inside lon [-80, -70], lat [35, 45]; then after computing speed,
`1 < speed_kmph < 100`.

Features (cells 4 and 6): `pickup_hour`, `pickup_day` (Mon=0), `pickup_month`,
`day_type`, haversine `distance_km`, `speed_kmph`, `is_peak_hour` (7-10, 17-20),
`pickup_zone` (`round(lat,2)_round(lon,2)`), `pickup_hour_count` (trips per
hour-of-day over the whole table), `direction` (atan2), weather columns,
`is_rain`, `heavy_rain`, `temp_category`, `temp_deviation`, `weather_impact`.

Task 1 (cells 8-9): features = every column except the target,
`speed_kmph`, `pickup_datetime`, `dropoff_datetime`, `date` (24 numeric +
2 categorical: `day_type`, `pickup_zone`). `ColumnTransformer` (median impute
+ StandardScaler; most-frequent impute + OneHotEncoder), `train_test_split`
80/20 `random_state=42` on all 1,445,005 rows. Linear Regression baseline;
XGBoost with `RandomizedSearchCV(n_iter=5, cv=3, scoring=neg RMSE,
random_state=42)` over 7 hyper-parameters, `device='cuda'`.

## 3. Reusable code

| Original code | Reused as |
|---|---|
| Cell 4 + 6 transformations | `nyctaxi.pandas_pipeline` (line-for-line port, functions instead of cells) and re-implemented in Spark in `nyctaxi.spark.transforms`; all thresholds live in `nyctaxi.definitions` and are read by both |
| Cell 8-10 model code | `nyctaxi.ml.trip_duration` (same preprocessing, models, search space, split, metrics and segment analysis; input can come from either pipeline) |
| Cell 14 label rule | `pandas_pipeline.congestion_labels` and `spark.transforms.add_congestion_label` |
| Cell 12 zone aggregates | `spark.aggregates.zone_demand` (same centroid + trip_count inputs Task 2 clusters on) |

Tasks 2 and 3 were not owned by the requester and are left as they are in the
notebook; the extension only provides their inputs (zone aggregates, congestion
labels) from the Spark pipeline and the warehouse.

## 4. Problems found

Severity: **H** changes a reported conclusion, **M** silently wrong feature or
claim, **L** cosmetic or portability.

| # | Sev | Finding | Evidence | Action taken |
|---|---|---|---|---|
| 1 | H | Task 1 cells 9-10 have **no saved outputs** in the notebook, so the report's XGBoost numbers (MAE 167.05, RMSE 261.60 / 261.20, R² 0.8395 / 0.84) cannot be checked from the notebook. | `outputs: []` for cells 9 and 10 | Re-ran the experiment here on CPU (`results/trip_duration_*.json`); see `docs/experiments.md`. |
| 2 | H | Task 3 uses `speed_kmph` as a feature while the label is the percentile rank of `speed_kmph` inside its zone-hour. The classifier mostly has to recover a monotone function of one of its own inputs, so the 83.5 % accuracy says little about predicting congestion. | cell 14 `FEATURES` and label code | Documented, not changed (not the requester's task). |
| 3 | M | The congestion label is relative by construction: every zone-hour has ~33 % "High" trips (measured: 0.328-0.330 for all zones with ≥ 5,000 trips). Zone-level "share of congested trips" cannot rank zones. | `results` + SQL Q6 | Q6 ranks zones by the speed at which the original label switches to High instead. |
| 4 | M | `temp_category` applies Celsius-looking bins `[-10, 5, 15, 25, 40]` to Fahrenheit temperatures. 72.8 % of trips get code -1 (warmer than 40 °F) and code 3 "hot" means 25-40 °F. | measured on processed data | Kept for reproducibility; flagged in `definitions.py`. |
| 5 | M | `heavy_rain = precipitation > 5` uses inches; no 2016 day exceeds 2.31 in, so the column is constant 0. | measured | Kept; flagged. |
| 6 | L | `pickup_hour_count` and `temp_deviation` are computed on the full table before the train/test split. They do not use the target, so this is not target leakage, but test rows contribute to a training feature. | cell 4, cell 6 | `--leakage-safe` mode recomputes both on the training split; the metric change is reported. |
| 7 | L | The raw file has **7 pairs of trips identical in every column except `id`**. The notebook's `df.duplicated()` included `id`, so it reported 0 duplicates. 5 of them survive the original filters. | `df.drop(columns='id').duplicated().sum() == 7` | Spark pipeline removes them by default (`dedupe_mode: content`); `dedupe_mode: id` reproduces the notebook exactly. |
| 8 | L | XGBoost `device='cuda'` is hard-coded; without a GPU it silently falls back to CPU with a warning. | cell 9 | Device is detected and recorded. |
| 9 | L | Report says the working set has "approximately 1.43 million records with 20 new columns"; the notebook gives 1,445,005 rows and 31 columns (20 added). Report gives KMeans silhouette as 0.33 and 0.35, the notebook prints 0.349. Code comment says k=3, code uses k=4. Cell 14 comment says "stratified sampling" but `sample()` is plain random (the split is stratified). | notebook outputs vs PDF | Noted only. |
| 10 | L | With pandas ≥ 3.0, strings load as the new `str` dtype and `select_dtypes(include=['object','category'])` no longer finds `pickup_zone`/`day_type`, which breaks Task 1 preprocessing. | tested | `requirements.txt` pins pandas 2.2.3; `select_features` asserts the two categorical columns are found. |
| 11 | L | Colab-only I/O (`files.upload`, `files.download`) and a 100k-row `sample_dataset.csv` download in cell 6. | cells 2, 6 | Replaced by file paths from `configs/pipeline.yaml` in the new modules; notebook untouched. |

## 5. What can be reproduced

| Original result | Reproducible here? |
|---|---|
| Raw shape (1,458,644 × 11), no nulls, 0 id-duplicates | Yes, exactly. |
| Cleaned shape 1,445,005 rows | Yes, exactly, in both Pandas and Spark (`dedupe_mode: id`). |
| 730 pickup zones | Yes. |
| Task 1 Linear Regression (report: MAE 268.27, RMSE 392.82, R² 0.638) | Re-run; see `docs/experiments.md`. |
| Task 1 XGBoost (report: MAE 167.05, R² 0.84) | Re-run with the same search on CPU; no original output exists to compare at the decimal level. |
| Task 2 / Task 3 numbers | Not re-run (out of scope); inputs are reproduced. |

## 6. Minimum changes for the extension

1. Move the notebook logic into importable modules without changing it
   (`nyctaxi.pandas_pipeline`, `nyctaxi.ml.trip_duration`).
2. Put every threshold and feature definition in one module
   (`nyctaxi.definitions`) shared by Pandas and Spark.
3. Add a PySpark pipeline with explicit schemas that reproduces the Pandas
   output record-for-record, plus null/duplicate handling and demand aggregates
   (`nyctaxi.spark`).
4. Write Parquet as the hand-off format between Spark, BigQuery and the ML code.
5. Add a BigQuery loader, a partitioned + clustered schema and SQL analytics
   (`nyctaxi.bigquery`, `sql/`).
6. Add a Pandas vs PySpark benchmark (`nyctaxi.benchmark`).
7. Add tests, configuration templates and documentation.

Nothing in `original/` is modified. No technology beyond Spark, Parquet and
BigQuery is introduced (no Airflow, Kafka, Hive or Databricks): the workload
is a batch pipeline over a static 200 MB file, which a scheduler or stream
processor would not improve.
