"""Attach training-only calibration inputs to a registered forecast model's run."""

import argparse
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient

from forecast import (
    REVIEW_DAYS, SERIES_KEYS, TARGET, apply_store_bias_correction,
    build_model_features, calibrated_weekly_predictions,
)
from inventory import estimate_safety_stock
from track_model import MODEL_NAME, PROJECT_DIR


CALIBRATION_PATH = "batch_calibration"
BIAS_WEEKS = 8
UNCERTAINTY_WEEKS = 20
LEAD_TIMES = (2, 5)


def model_run(version):
    """Find the model's run in the project's local MLflow SQLite database."""
    database = PROJECT_DIR / "mlflow.db"
    if not database.is_file():
        raise ValueError("Run track_model.py to register the model first.")
    uri = f"sqlite:///{database.as_posix()}"
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    client = MlflowClient()
    registered = client.get_model_version(MODEL_NAME, str(version))
    if registered.status != "READY" or not registered.run_id:
        raise ValueError(f"Model version {version} must be ready and linked to a training run.")
    return client, client.get_run(registered.run_id)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-version", type=int, default=1)
    args = parser.parse_args()

    client, run = model_run(args.model_version)
    training_end = pd.Timestamp(run.data.params["train_end"])
    processed = PROJECT_DIR / "data" / "processed"
    features = pd.read_parquet(processed / "m5_features.parquet")
    sales = pd.read_parquet(processed / "m5_sales.parquet", columns=[*SERIES_KEYS, "date", TARGET])
    history = sales.loc[sales["date"].le(training_end)]
    train = build_model_features(
        features.loc[features["split"].eq("train") & features["date"].le(training_end)], history
    )

    count = BIAS_WEEKS + UNCERTAINTY_WEEKS + 1
    complete_weeks = train["forecast_origin"].le(training_end - timedelta(days=REVIEW_DAYS))
    origins = sorted(train.loc[complete_weeks, "forecast_origin"].unique())[-count:]
    if len(origins) != count:
        raise ValueError(f"Calibration needs {count} complete training weeks.")

    predictions = calibrated_weekly_predictions(train, origins)
    corrected = apply_store_bias_correction(predictions, BIAS_WEEKS)
    risk = corrected.loc[corrected["forecast_origin"].isin(origins[BIAS_WEEKS:-1])]
    safety = estimate_safety_stock(risk, history, training_end, LEAD_TIMES)
    seed = predictions.loc[predictions["forecast_origin"].isin(origins[-BIAS_WEEKS:])]

    with TemporaryDirectory() as directory:
        path = Path(directory)
        seed.to_parquet(path / "bias_history.parquet", index=False)
        safety.to_parquet(path / "safety_stock.parquet", index=False)
        client.log_artifacts(run.info.run_id, str(path), artifact_path=CALIBRATION_PATH)
    print(f"Saved bias history and safety stock to run {run.info.run_id} for model version {args.model_version}.")


if __name__ == "__main__":
    main()
