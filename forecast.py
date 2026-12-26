"""Feature preparation, model fitting, and store bias correction."""

from datetime import timedelta

import pandas as pd
from xgboost import XGBRegressor


REVIEW_DAYS = 7
SERIES_KEYS = ["store_id", "item_id"]
WEEK_KEYS = ["forecast_origin", *SERIES_KEYS]
TARGET = "units_sold"
FEATURE_COLUMNS = ["weekday", "lag_7", "recent_avg_7", "lag_14"]
STORE_KEYS = ["store_id", "forecast_origin"]


def build_model_features(features, sales):
    """Add the 14-day lag and the mean known at the weekly cutoff."""
    horizon = (features["date"] - features["forecast_origin"]).dt.days
    lag_7_date = features["date"] - timedelta(days=7)
    if not horizon.between(1, REVIEW_DAYS).all() or not features["lag_date"].eq(lag_7_date).all():
        raise ValueError("Forecast dates and seven-day lags must respect the weekly cutoff.")

    sales = sales[[*SERIES_KEYS, "date", TARGET]].sort_values(
        [*SERIES_KEYS, "date"], ignore_index=True
    )
    lag_sales = sales.rename(columns={"date": "lag_date", TARGET: "observed_lag_7"})
    ready = features.merge(lag_sales, on=[*SERIES_KEYS, "lag_date"], how="left", validate="one_to_one")
    if not ready["lag_7"].eq(ready.pop("observed_lag_7")).all():
        raise ValueError("The seven-day lag must match recorded sales on its source date.")

    # The original 14-day experiment used the same history as the 28-day model.
    for days in (14, 28):
        lag_date = f"lag_{days}_date"
        ready[lag_date] = ready["date"] - timedelta(days=days)
        past_sales = sales.rename(columns={"date": lag_date, TARGET: f"lag_{days}"})
        ready = ready.merge(past_sales, on=[*SERIES_KEYS, lag_date], how="left", validate="one_to_one")

    by_series = sales.groupby(SERIES_KEYS)
    average_start = by_series["date"].shift(REVIEW_DAYS - 1)
    sales["recent_avg_7"] = by_series[TARGET].rolling(REVIEW_DAYS).mean().reset_index(
        level=SERIES_KEYS, drop=True
    )
    consecutive = sales["date"].sub(average_start).eq(timedelta(days=REVIEW_DAYS - 1))
    averages = sales.loc[consecutive, [*SERIES_KEYS, "date", "recent_avg_7"]]
    averages = averages.rename(columns={"date": "forecast_origin"})
    ready = ready.merge(averages, on=WEEK_KEYS, how="left", validate="many_to_one")
    return ready.dropna(subset=["lag_14", "lag_28", "recent_avg_7"])


def fit_tuned_model(history):
    """Fit the 14-day configuration selected in the longer-lag experiment."""
    model = XGBRegressor(
        objective="reg:squarederror",
        random_state=42,
        n_jobs=2,
        n_estimators=175,
        max_depth=3,
        learning_rate=0.10194668515431168,
        min_child_weight=6,
        reg_lambda=7.240909531615058,
    )
    model.fit(history[FEATURE_COLUMNS], history[TARGET])
    return model


def calibrated_weekly_predictions(train, origins):
    """Refit through each cutoff and predict the seven days that follow it."""
    predictions = []
    for origin in origins:
        history = train.loc[train["date"].le(origin)]
        next_week = train.loc[train["forecast_origin"].eq(origin)]
        horizon = (next_week["date"] - origin).dt.days
        days_per_series = next_week.groupby(SERIES_KEYS)["date"].nunique()
        if history.empty or next_week.empty or not (
            horizon.between(1, REVIEW_DAYS).all() and days_per_series.eq(REVIEW_DAYS).all()
        ):
            raise ValueError("Each calibration cutoff needs prior history and a full forecast week.")

        model = fit_tuned_model(history)
        rows = next_week[[*WEEK_KEYS, "date", TARGET]].copy()
        rows["raw_forecast"] = model.predict(next_week[FEATURE_COLUMNS]).clip(min=0)
        predictions.append(rows)

    return pd.concat(predictions, ignore_index=True)


def apply_store_bias_correction(predictions, bias_weeks=8):
    """Use only completed weeks to correct each store's raw forecasts."""
    horizon = (predictions["date"] - predictions["forecast_origin"]).dt.days
    size = predictions.groupby(WEEK_KEYS)["date"].agg(["size", "nunique"])
    if not horizon.between(1, REVIEW_DAYS).all() or not size.eq(REVIEW_DAYS).all().all():
        raise ValueError("Bias correction requires one forecast per SKU and day for each full week.")

    totals = predictions.groupby(STORE_KEYS, as_index=False)[[TARGET, "raw_forecast"]].sum()
    totals = totals.sort_values(STORE_KEYS, ignore_index=True)
    gap = totals.groupby("store_id")["forecast_origin"].diff().dropna()
    if not gap.eq(timedelta(days=REVIEW_DAYS)).all():
        raise ValueError("Bias correction requires consecutive weekly forecasts per store.")

    by_store = totals.groupby("store_id")
    recent_actuals = by_store[TARGET].transform(lambda values: values.shift().rolling(bias_weeks).sum())
    recent_forecast = by_store["raw_forecast"].transform(
        lambda values: values.shift().rolling(bias_weeks).sum()
    )
    totals["factor"] = recent_actuals.div(recent_forecast.where(recent_forecast.gt(0)))
    corrected = predictions.merge(totals[[*STORE_KEYS, "factor"]], on=STORE_KEYS, validate="many_to_one")
    corrected["corrected_forecast"] = corrected["raw_forecast"] * corrected["factor"]
    return corrected
