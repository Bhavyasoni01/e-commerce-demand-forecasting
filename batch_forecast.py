"""Generate seven days of sales forecasts and a weekly reorder CSV."""

import argparse
from datetime import timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import mlflow.xgboost
import numpy as np
import pandas as pd

from forecast import (
    FEATURE_COLUMNS, REVIEW_DAYS, SERIES_KEYS, TARGET, apply_store_bias_correction, build_model_features,
)
from inventory import plan_replenishment
from prepare_batch_calibration import BIAS_WEEKS, CALIBRATION_PATH, LEAD_TIMES, model_run
from track_model import MODEL_NAME, PROJECT_DIR


def forecast_rows(sales, pairs, origins):
    """Build the seven target dates after each cutoff without target sales."""
    days = pd.date_range(origins[0] + timedelta(days=1), origins[-1] + timedelta(days=REVIEW_DAYS))
    dates = pd.DataFrame({
        "date": days,
        "forecast_origin": origins.repeat(REVIEW_DAYS),
        "lag_date": days - timedelta(days=7),
        "weekday": days.dayofweek,
    })
    lags = sales.rename(columns={"date": "lag_date", TARGET: "lag_7"})
    rows = pairs.merge(dates, how="cross").merge(
        lags, on=[*SERIES_KEYS, "lag_date"], how="left", validate="one_to_one"
    )
    if rows.empty or rows["lag_7"].isna().any():
        raise ValueError("Seven-day sales history is missing for at least one SKU and store.")
    ready = build_model_features(rows, sales)
    if len(ready) != len(rows):
        raise ValueError("A SKU/store is missing sales history for its longer lags or cutoff average.")
    return ready


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sales", type=Path, default=PROJECT_DIR / "data/processed/m5_sales.parquet")
    parser.add_argument("--cutoff", help="Last observed day (YYYY-MM-DD). Defaults to the latest weekly cutoff.")
    parser.add_argument("--model-version", type=int, default=1)
    parser.add_argument("--lead-days", type=int, choices=LEAD_TIMES, default=2)
    parser.add_argument("--output-dir", type=Path)
    stock = parser.add_mutually_exclusive_group(required=True)
    stock.add_argument("--inventory", type=Path, help="CSV with store_id, item_id, on_hand, and on_order.")
    stock.add_argument("--demo-stock", action="store_true", help="Use prior-week sales as stock and zero open orders.")
    args = parser.parse_args()

    stock_snapshot = None
    if args.inventory is not None:
        if not args.inventory.is_file():
            parser.error(
                f"Inventory CSV not found: {args.inventory}. "
                "Pass an existing file or use --demo-stock."
            )
        stock_columns = ["on_hand", "on_order"]
        try:
            stock_snapshot = pd.read_csv(args.inventory, usecols=[*SERIES_KEYS, *stock_columns])
        except (OSError, ValueError) as error:
            parser.error(f"Could not read inventory CSV {args.inventory}: {error}")
        stock_snapshot = stock_snapshot.set_index(SERIES_KEYS)
        if not stock_snapshot.index.is_unique:
            parser.error("The inventory CSV has duplicate SKU/store rows.")
        stock_snapshot = stock_snapshot[stock_columns].apply(pd.to_numeric, errors="coerce")
        if not np.isfinite(stock_snapshot).all().all() or (
            stock_snapshot.lt(0) | stock_snapshot.mod(1).ne(0)
        ).any().any():
            parser.error("Inventory on_hand and on_order must be nonnegative whole numbers.")

    client, run = model_run(args.model_version)
    training_end = pd.Timestamp(run.data.params["train_end"])
    sales = pd.read_parquet(args.sales, columns=[*SERIES_KEYS, "date", TARGET])
    latest = sales["date"].max()
    elapsed_days = (latest - training_end).days
    cutoff = (
        pd.Timestamp(args.cutoff) if args.cutoff
        else training_end + timedelta(days=elapsed_days // REVIEW_DAYS * REVIEW_DAYS)
    )
    if not training_end <= cutoff <= latest or (cutoff - training_end) % timedelta(days=REVIEW_DAYS):
        parser.error("Cutoff must be a completed weekly review date on or after the model's training end.")
    sales = sales.loc[sales["date"].le(cutoff)]

    model_uri = f"models:/{MODEL_NAME}/{args.model_version}"
    with TemporaryDirectory() as local_dir:
        model = mlflow.xgboost.load_model(model_uri, dst_path=local_dir)
        calibration_dir = Path(client.download_artifacts(run.info.run_id, CALIBRATION_PATH, local_dir))
        seed = pd.read_parquet(calibration_dir / "bias_history.parquet")
        safety = pd.read_parquet(calibration_dir / "safety_stock.parquet")

    selected = safety.loc[
        safety["lead_days"].eq(args.lead_days) & safety["forecast"].eq("corrected_forecast")
    ]
    pairs = selected[SERIES_KEYS].drop_duplicates()
    history_start = cutoff - timedelta(days=REVIEW_DAYS * BIAS_WEEKS)
    origins = pd.date_range(max(training_end, history_start), cutoff, freq=f"{REVIEW_DAYS}D")
    rows = forecast_rows(sales, pairs, origins)
    rows["raw_forecast"] = model.predict(rows[FEATURE_COLUMNS]).clip(min=0)
    forecast = rows[[*SERIES_KEYS, "forecast_origin", "date", "raw_forecast"]].merge(
        sales, on=[*SERIES_KEYS, "date"], how="left", validate="one_to_one"
    )
    seed = seed.loc[seed["forecast_origin"].ge(history_start)]
    history = pd.concat([seed, forecast], ignore_index=True)
    completed = history["forecast_origin"].lt(cutoff)
    if history.loc[completed, TARGET].isna().any():
        raise ValueError("Completed weeks need actual sales for the store bias adjustment.")

    corrected = apply_store_bias_correction(history, BIAS_WEEKS)
    daily = corrected.loc[corrected["forecast_origin"].eq(cutoff)].drop(columns=TARGET).copy()
    if daily["factor"].isna().any():
        raise ValueError("A store is missing eight completed weeks or has no forecast volume for bias correction.")
    daily["model_version"] = args.model_version

    weekly = daily.groupby(SERIES_KEYS).agg(
        raw_forecast_7=("raw_forecast", "sum"),
        forecast_7=("corrected_forecast", "sum"),
        bias_factor=("factor", "first"),
    )
    if args.demo_stock:
        last_week = sales.loc[sales["date"].gt(cutoff - timedelta(days=REVIEW_DAYS))]
        stock_snapshot = last_week.groupby(SERIES_KEYS)[TARGET].sum().rename("on_hand").to_frame()
        stock_snapshot["on_order"] = 0
    snapshot = stock_snapshot.reindex(weekly.index)
    if snapshot.isna().any().any():
        parser.error("The inventory CSV is missing stock for one or more forecast SKU/store pairs.")

    snapshot = snapshot.astype("int64")
    uncertainty = selected.set_index(SERIES_KEYS)["uncertainty_multiplier"].reindex(weekly.index)
    if not np.isfinite(uncertainty).all() or uncertainty.lt(0).any():
        raise ValueError("A SKU/store is missing a valid safety-stock multiplier for this model and lead time.")

    plan = plan_replenishment(
        weekly["forecast_7"], snapshot["on_hand"], snapshot["on_order"], args.lead_days, uncertainty=uncertainty
    )
    reorders = weekly.join(snapshot).join(plan).reset_index()
    reorders = reorders.assign(
        forecast_origin=cutoff,
        order_date=cutoff + timedelta(days=1),
        lead_days=args.lead_days,
        model_version=args.model_version,
        stock_source="demo" if args.demo_stock else "snapshot",
    )

    reorders["expected_arrival"] = reorders["order_date"].add(
        timedelta(days=args.lead_days)
    ).where(reorders["reorder_units"].gt(0))

    output = args.output_dir or (
        PROJECT_DIR / "reports" / "batch" / str(cutoff.date()) / f"v{args.model_version}-lead-{args.lead_days}"
    )
    output.mkdir(parents=True, exist_ok=True)
    daily.sort_values([*SERIES_KEYS, "date"]).to_csv(output / "daily_forecasts.csv", index=False)
    # Publish the weekly file only after it is complete so the API can read it during a batch run.
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=output, delete=False) as file:
        temporary = Path(file.name)
        try:
            reorders.to_csv(file, index=False)
            file.close()
            temporary.replace(output / "weekly_reorders.csv")
        finally:
            temporary.unlink(missing_ok=True)
    print(f"{model_uri} | cutoff {cutoff.date()} | {len(daily):,} daily forecasts | {len(reorders):,} weekly SKU/store rows")
    print(f"Total suggested order: {reorders['reorder_units'].sum():,.0f} units")
    print(f"Saved forecasts and reorders to {output}")


if __name__ == "__main__":
    main()
