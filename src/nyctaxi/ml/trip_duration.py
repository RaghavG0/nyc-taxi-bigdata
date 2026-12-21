"""Task 1 (trip-duration prediction), ported from notebook cells 8-10.

The model code, feature selection, preprocessing, split and metrics are the
original ones. What this module adds:

* ``--source``: build the feature table with the original Pandas code
  (``pandas``) or read it from the Spark/Parquet output (``spark``). Spark
  output is put back into source-file order so ``train_test_split`` sees the
  same row order as the notebook.
* ``--search``: ``original`` runs the notebook's RandomizedSearchCV (5 draws x
  3-fold CV). ``fixed`` skips the search and fits one XGBoost with given
  parameters, for machines without a GPU. ``none`` trains only the baseline.
* ``--leakage-safe``: recompute the two dataset-level features
  (``pickup_hour_count``, ``temp_deviation``) from the training split only and
  apply them to the test split. The original computes them on all rows before
  the split. Neither uses the target, so this is a check, not a fix.
* segment-wise failure analysis (cell 10) written to JSON.

Run:  python -m nyctaxi.ml.trip_duration --source spark --search fixed
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from nyctaxi import definitions as D
from nyctaxi.config import load_settings, setup_logging

log = logging.getLogger(__name__)

# cell 9 search space, unchanged
PARAM_DISTRIBUTIONS = {
    "model__n_estimators": [300, 500, 700],
    "model__max_depth": [6, 8, 10],
    "model__learning_rate": [0.03, 0.05, 0.08],
    "model__subsample": [0.8, 0.9, 1.0],
    "model__colsample_bytree": [0.7, 0.9, 1.0],
    "model__min_child_weight": [1, 3, 5],
    "model__reg_lambda": [1, 5, 10],
}

SPARK_TO_PANDAS = {v: k for k, v in D.WEATHER_COLUMN_RENAMES.items()}

# Columns that exist in the Spark output but must never reach the Task 1 model.
# speed_rank / congestion_level are functions of speed_kmph (= target leakage);
# id / source_row are identifiers.
FORBIDDEN_FEATURES = {"speed_kmph", "speed_rank", "congestion_level", "id", "source_row", "trip_duration"}


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def load_feature_table(source: str, settings, spark_trips: str | None = None) -> pd.DataFrame:
    """Return the notebook's ``df`` (cells 4+6) from either pipeline."""
    if source == "pandas":
        from nyctaxi.pandas_pipeline import build_feature_table

        return build_feature_table(settings.trips_csv, settings.weather_csv)
    if source == "spark":
        path = spark_trips or str(Path(settings.processed_dir) / "trips")
        if not Path(path).exists():
            raise SystemExit(f"{path} not found; run `python -m nyctaxi.spark.pipeline` first")
        df = pd.read_parquet(path)
        df = df.sort_values("source_row").reset_index(drop=True)
        df = df.rename(columns=SPARK_TO_PANDAS).rename(columns={"pickup_date": "date"})
        df["date"] = pd.to_datetime(df["date"])
        return df
    raise ValueError(source)


def select_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list[str], list[str]]:
    """Cell 8 feature selection, made explicit so extra Spark columns cannot leak in."""
    feature_cols = D.task1_feature_columns()
    leaked = FORBIDDEN_FEATURES & set(feature_cols)
    if leaked:
        raise AssertionError(f"leaky columns in feature list: {leaked}")
    missing = set(feature_cols) - set(df.columns)
    if missing:
        raise ValueError(f"feature table is missing {sorted(missing)}")
    X = df[feature_cols].copy()
    y = df[D.TARGET].copy()
    categorical_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    numeric_cols = [c for c in X.columns if c not in categorical_cols]
    if sorted(categorical_cols) != sorted(D.TASK1_CATEGORICAL):
        raise AssertionError(
            f"categorical columns {categorical_cols} differ from the notebook's {D.TASK1_CATEGORICAL}"
        )
    return X, y, numeric_cols, categorical_cols


def make_preprocessor(numeric_cols, categorical_cols) -> ColumnTransformer:
    numeric_transformer = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[("num", numeric_transformer, numeric_cols), ("cat", categorical_transformer, categorical_cols)]
    )


def refit_dataset_level_features(X_train: pd.DataFrame, X_test: pd.DataFrame):
    """Leakage-safe variant: dataset-level statistics from the training split only."""
    X_train, X_test = X_train.copy(), X_test.copy()
    hour_counts = X_train.groupby("pickup_hour").size()
    X_train["pickup_hour_count"] = X_train["pickup_hour"].map(hour_counts)
    X_test["pickup_hour_count"] = X_test["pickup_hour"].map(hour_counts).fillna(0)
    mean_t = X_train["temperature"].mean()
    X_train["temp_deviation"] = X_train["temperature"] - mean_t
    X_test["temp_deviation"] = X_test["temperature"] - mean_t
    return X_train, X_test


# ---------------------------------------------------------------------------
# evaluation (cells 9-10)
# ---------------------------------------------------------------------------
def evaluate_regression(model_name, y_true, y_pred) -> dict:
    return {
        "model": model_name,
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }


def segment_analysis(X_test: pd.DataFrame, y_test: pd.Series, preds: np.ndarray) -> list[dict]:
    a = X_test.copy()
    a["actual"] = y_test.values
    a["pred"] = preds
    out = []

    def add(name, mask):
        seg = a.loc[mask]
        if len(seg):
            m = evaluate_regression(name, seg["actual"], seg["pred"])
            m["n_samples"] = int(len(seg))
            out.append(m)

    add("Rainy Trips", a["is_rain"] == 1)
    add("Non-Rainy Trips", a["is_rain"] == 0)
    add("Peak Hour Trips", a["is_peak_hour"] == 1)
    add("Off-Peak Trips", a["is_peak_hour"] == 0)
    q90 = a["actual"].quantile(0.90)
    add("Long Trips (>=90th percentile)", a["actual"] >= q90)
    add("Short/Medium Trips (<90th percentile)", a["actual"] < q90)
    return out


def _xgb_device() -> str:
    """'cuda' only if this XGBoost build has CUDA and a GPU is usable, else 'cpu'.

    The notebook hard-coded device='cuda' (Colab GPU). A CPU-only build would
    silently fall back with a warning, so check explicitly and record the truth.
    """
    import xgboost as xgb

    import warnings

    if not xgb.build_info().get("USE_CUDA"):
        return "cpu"
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            xgb.XGBRegressor(device="cuda", n_estimators=1).fit(np.zeros((2, 1)), np.zeros(2))
        if any("GPU" in str(w.message) or "CUDA" in str(w.message) for w in caught):
            return "cpu"  # XGBoost fell back to CPU
        return "cuda"
    except Exception:
        return "cpu"


def run(
    source: str = "pandas",
    search: str = "original",
    leakage_safe: bool = False,
    sample: int | None = None,
    fixed_params: dict | None = None,
    spark_trips: str | None = None,
    n_iter: int = 5,
    cv: int = 3,
) -> dict:
    import xgboost as xgb

    settings = load_settings()
    t0 = time.perf_counter()
    df = load_feature_table(source, settings, spark_trips)
    t_load = time.perf_counter() - t0
    if sample:
        df = df.sample(n=sample, random_state=D.TASK1_RANDOM_STATE).sort_index()
    X, y, numeric_cols, categorical_cols = select_features(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=D.TASK1_TEST_SIZE, random_state=D.TASK1_RANDOM_STATE
    )
    if leakage_safe:
        X_train, X_test = refit_dataset_level_features(X_train, X_test)
    preprocessor = make_preprocessor(numeric_cols, categorical_cols)
    info = {
        "source": source,
        "search": search,
        "leakage_safe": leakage_safe,
        "sample": sample,
        "rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "n_numeric": len(numeric_cols),
        "n_categorical": len(categorical_cols),
        "feature_table_load_s": round(t_load, 2),
        "python": platform.python_version(),
        "xgboost": xgb.__version__,
    }
    log.info("rows=%d train=%d test=%d", len(df), len(X_train), len(X_test))

    results, timings = [], {}
    t = time.perf_counter()
    linear_model = Pipeline(steps=[("preprocessor", preprocessor), ("model", LinearRegression())])
    linear_model.fit(X_train, y_train)
    results.append(evaluate_regression("Linear Regression (Baseline)", y_test, linear_model.predict(X_test)))
    timings["linear_fit_s"] = round(time.perf_counter() - t, 2)
    log.info("%s", results[-1])

    best_params, segments, importances = None, None, None
    if search != "none":
        device = _xgb_device()
        info["xgb_device"] = device
        base = xgb.XGBRegressor(objective="reg:squarederror", device=device, random_state=42, n_estimators=200)
        xgb_pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", base)])
        t = time.perf_counter()
        if search == "original":
            xgb_search = RandomizedSearchCV(
                estimator=xgb_pipeline,
                param_distributions=PARAM_DISTRIBUTIONS,
                n_iter=n_iter,
                cv=cv,
                scoring="neg_root_mean_squared_error",
                random_state=42,
                verbose=2,
            )
            xgb_search.fit(X_train, y_train)
            best = xgb_search.best_estimator_
            best_params = {k: (v.item() if hasattr(v, "item") else v) for k, v in xgb_search.best_params_.items()}
            info["cv_results"] = [
                {"params": p, "mean_test_rmse": float(-s)}
                for p, s in zip(xgb_search.cv_results_["params"], xgb_search.cv_results_["mean_test_score"])
            ]
            label = "XGBoost (Tuned, RandomizedSearchCV)"
        else:
            params = fixed_params or {}
            best = xgb_pipeline.set_params(**params).fit(X_train, y_train)
            best_params = params
            label = "XGBoost (fixed params)"
        timings["xgb_fit_s"] = round(time.perf_counter() - t, 2)
        preds = best.predict(X_test)
        results.append(evaluate_regression(label, y_test, preds))
        log.info("%s", results[-1])
        segments = segment_analysis(X_test, y_test, preds)
        model = best.named_steps["model"]
        pre = best.named_steps["preprocessor"]
        cat_names = pre.named_transformers_["cat"].named_steps["onehot"].get_feature_names_out(categorical_cols).tolist()
        imp = pd.DataFrame({"feature": numeric_cols + cat_names, "importance": model.feature_importances_})
        importances = imp.sort_values("importance", ascending=False).head(15).to_dict("records")
        importances = [{"feature": r["feature"], "importance": float(r["importance"])} for r in importances]

    info.update(
        {
            "results": results,
            "best_params": best_params,
            "segments": segments,
            "top_features": importances,
            "timings": timings,
        }
    )
    return info


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["pandas", "spark"], default="pandas")
    ap.add_argument("--search", choices=["original", "fixed", "none"], default="original")
    ap.add_argument("--params", help='JSON dict for --search fixed, e.g. \'{"model__n_estimators": 500}\'')
    ap.add_argument("--n-iter", type=int, default=5)
    ap.add_argument("--cv", type=int, default=3)
    ap.add_argument("--leakage-safe", action="store_true")
    ap.add_argument("--sample", type=int, help="random subsample of rows (default: all rows, as in the notebook)")
    ap.add_argument("--spark-trips")
    ap.add_argument("--out", help="JSON output path")
    args = ap.parse_args(argv)
    setup_logging()
    res = run(
        source=args.source,
        search=args.search,
        leakage_safe=args.leakage_safe,
        sample=args.sample,
        fixed_params=json.loads(args.params) if args.params else None,
        spark_trips=args.spark_trips,
        n_iter=args.n_iter,
        cv=args.cv,
    )
    out = Path(
        args.out
        or Path(load_settings().results_dir)
        / f"trip_duration_{args.source}_{args.search}{'_leaksafe' if args.leakage_safe else ''}.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, default=str))
    print(pd.DataFrame(res["results"]).to_string(index=False))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
