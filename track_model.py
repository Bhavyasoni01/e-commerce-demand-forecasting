"""Train, track, and register the tuned 14-day sales forecaster locally."""

from pathlib import Path

import mlflow
import mlflow.xgboost
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

from forecast import (
    FEATURE_COLUMNS,
    REVIEW_DAYS,
    SERIES_KEYS,
    TARGET,
    WEEK_KEYS,
    build_model_features,
    fit_tuned_model,
)


PROJECT_DIR = Path(__file__).resolve().parent
EXPERIMENT_NAME = "Retail_Demand_Forecasting"
MODEL_NAME = "Retail_Demand_XGBoost_14Day"


def main():
    processed_dir = PROJECT_DIR / "data" / "processed"
    features = pd.read_parquet(processed_dir / "m5_features.parquet")
    sales = pd.read_parquet(
        processed_dir / "m5_sales.parquet", columns=[*SERIES_KEYS, "date", TARGET]
    )
    ready = build_model_features(features, sales)
    train = ready.loc[ready["split"].eq("train")]
    backtest = ready.loc[ready["split"].eq("backtest")].copy()

    if train.empty or backtest.empty or train["date"].max() > backtest["forecast_origin"].min():
        raise ValueError("Training data must end on or before the first backtest cutoff.")
    days_per_week = backtest.groupby(WEEK_KEYS)["date"].agg(["size", "nunique"])
    if not days_per_week.eq(REVIEW_DAYS).all().all():
        raise ValueError("The backtest must contain complete SKU–store weeks.")

    tracking_uri = f"sqlite:///{(PROJECT_DIR / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)
    if mlflow.get_experiment_by_name(EXPERIMENT_NAME) is None:
        mlflow.create_experiment(EXPERIMENT_NAME, artifact_location=(PROJECT_DIR / "mlruns").as_uri())
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run(run_name="tuned-14-day-xgboost") as run:
        model = fit_tuned_model(train)
        params = model.get_params()
        names = (
            "objective", "n_estimators", "max_depth", "learning_rate",
            "min_child_weight", "reg_lambda", "random_state", "n_jobs",
        )
        mlflow.log_params({name: params[name] for name in names})
        mlflow.log_params({
            "features": ", ".join(FEATURE_COLUMNS),
            "review_days": REVIEW_DAYS,
            "train_rows": len(train),
            "train_end": train["date"].max().date().isoformat(),
            "backtest_rows": len(backtest),
            "backtest_start": backtest["date"].min().date().isoformat(),
            "backtest_end": backtest["date"].max().date().isoformat(),
        })

        backtest_inputs = backtest[FEATURE_COLUMNS]
        raw_prediction = model.predict(backtest_inputs)
        backtest["forecast"] = raw_prediction.clip(min=0)
        weekly = backtest.groupby(WEEK_KEYS)[[TARGET, "forecast", "lag_7"]].sum()
        error = weekly["forecast"] - weekly[TARGET]
        actual_units = weekly[TARGET].sum()
        metrics = {
            "backtest_weekly_mae": error.abs().mean(),
            "backtest_weekly_rmse": error.pow(2).mean() ** 0.5,
            "backtest_weekly_wape_pct": 100 * error.abs().sum() / actual_units,
            "backtest_weekly_bias_pct": 100 * error.sum() / actual_units,
            "seasonal_weekly_wape_pct": 100 * weekly["lag_7"].sub(weekly[TARGET]).abs().sum() / actual_units,
        }
        mlflow.log_metrics(metrics)
        mlflow.log_text(weekly.to_csv(), "backtest/weekly_forecasts.csv")

        example = train[FEATURE_COLUMNS].head(5)
        model_info = mlflow.xgboost.log_model(
            model,
            name="model",
            registered_model_name=MODEL_NAME,
            input_example=example,
            signature=infer_signature(example, model.predict(example)),
        )
        run_id = run.info.run_id

    version = model_info.registered_model_version
    registry_uri = f"models:/{MODEL_NAME}/{version}"
    registered = MlflowClient().get_model_version(MODEL_NAME, str(version))
    if registered.status != "READY":
        raise RuntimeError(f"Registered model {registry_uri} is {registered.status}.")
    reloaded = mlflow.xgboost.load_model(registry_uri)
    np.testing.assert_allclose(reloaded.predict(backtest_inputs), raw_prediction)

    print(f"Experiment: {EXPERIMENT_NAME}")
    print(f"Run ID: {run_id}")
    print(f"Registered and verified: {registry_uri}")
    print(f"Backtest WAPE: {metrics['backtest_weekly_wape_pct']:.2f}%")
    print(f"Seasonal baseline WAPE: {metrics['seasonal_weekly_wape_pct']:.2f}%")


if __name__ == "__main__":
    main()
