PY ?= python

.PHONY: setup data spark compare ml ml-fast benchmark bq-load bq-queries bq-sql report test all

setup:            ## install dependencies + package (editable)
	$(PY) -m pip install -r requirements.txt && $(PY) -m pip install -e .

data:             ## download trips, rebuild weather if missing
	PYTHON=$(PY) bash scripts/download_data.sh

spark:            ## PySpark pipeline -> data/processed (no cloud needed)
	$(PY) -m nyctaxi.spark.pipeline

compare:          ## record-level Pandas vs Spark consistency (run after `spark`)
	$(PY) -m nyctaxi.spark.pipeline --dedupe-mode id --out data/processed_idmode
	$(PY) -m nyctaxi.compare --with-congestion --spark-trips data/processed_idmode/trips \
	   --out results/pandas_vs_spark_consistency_idmode.json
	$(PY) -m nyctaxi.compare --with-congestion

ml:               ## original Task 1 experiment (RandomizedSearchCV) from Spark output
	$(PY) -m nyctaxi.ml.trip_duration --source spark --search original

ml-fast:          ## Task 1 with the best parameters found by the search (no search)
	$(PY) -m nyctaxi.ml.trip_duration --source spark --search fixed \
	  --params '{"model__subsample": 0.8, "model__reg_lambda": 1, "model__n_estimators": 700, "model__min_child_weight": 1, "model__max_depth": 10, "model__learning_rate": 0.03, "model__colsample_bytree": 1.0}'

benchmark:        ## Pandas vs PySpark (fresh process per run)
	$(PY) -m nyctaxi.benchmark.run --scales real_0.1 real_0.25 real_0.5 real_1.0 --repeat 3
	$(PY) -m nyctaxi.benchmark.run --scales synthetic_x2 synthetic_x4 synthetic_x8 --repeat-large 1
	$(PY) scripts/summarise_benchmark.py

bq-load:          ## load Spark output into BigQuery (needs GCP_PROJECT_ID + ADC)
	$(PY) -m nyctaxi.bigquery.loader

bq-queries:       ## run sql/*.sql + partition/clustering measurements
	$(PY) -m nyctaxi.bigquery.queries --demo-storage

bq-sql:           ## print rendered SQL (no connection needed)
	$(PY) -m nyctaxi.bigquery.queries --print-sql

report:           ## charts from results/ + extended report (HTML, DOCX, PDF; needs pandoc)
	$(PY) scripts/plot_bigquery_results.py
	$(PY) scripts/build_report.py

test:
	$(PY) -m pytest -q

all: data spark compare ml-fast test
