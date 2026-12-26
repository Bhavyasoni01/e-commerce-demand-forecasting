"""Protection-period safety stock and daily replenishment simulation."""

from numbers import Integral

import numpy as np
import pandas as pd

from forecast import REVIEW_DAYS, SERIES_KEYS, TARGET, WEEK_KEYS


def estimate_safety_stock(calibration, sales, training_end, lead_times, quantile=0.95):
    """Estimate SKU/store uncertainty from completed protection periods."""
    forecast_columns = ["raw_forecast", "corrected_forecast"]
    horizon = (calibration["date"] - calibration["forecast_origin"]).dt.days
    size = calibration.groupby(WEEK_KEYS)["date"].agg(["size", "nunique"])
    if not horizon.between(1, REVIEW_DAYS).all() or not size.eq(REVIEW_DAYS).all().all():
        raise ValueError("Safety stock requires one forecast per SKU and day for each full week.")

    weekly = calibration.groupby(WEEK_KEYS, as_index=False)[forecast_columns].sum(min_count=REVIEW_DAYS)
    history = sales.loc[sales["date"].le(training_end), [*SERIES_KEYS, "date", TARGET]]
    history = history.sort_values([*SERIES_KEYS, "date"], ignore_index=True)
    by_series = history.groupby(SERIES_KEYS)
    buffers = []

    for lead_days in lead_times:
        protection_days = REVIEW_DAYS + lead_days
        periods = weekly.assign(end_date=weekly["forecast_origin"] + pd.Timedelta(days=protection_days))
        if periods["end_date"].gt(training_end).any():
            raise ValueError("Safety stock cannot use protection periods beyond the training cutoff.")

        actuals = by_series[TARGET].rolling(protection_days).sum().reset_index(level=SERIES_KEYS, drop=True)
        start_dates = by_series["date"].shift(protection_days - 1)
        complete = history["date"].sub(start_dates).eq(pd.Timedelta(days=protection_days - 1))
        lookup = history.assign(actual_protection=actuals).loc[complete].rename(columns={"date": "end_date"})
        periods = periods.merge(
            lookup[[*SERIES_KEYS, "end_date", "actual_protection"]],
            on=[*SERIES_KEYS, "end_date"], how="left", validate="many_to_one",
        )
        if periods[["actual_protection", *forecast_columns]].isna().any().any():
            raise ValueError("Safety stock requires complete protection-period actuals and forecasts.")

        for column in forecast_columns:
            estimate = periods[column] + periods[column] / REVIEW_DAYS * lead_days
            scale = np.sqrt(estimate.clip(lower=1))
            errors = periods.assign(scaled_shortfall=(periods["actual_protection"] - estimate) / scale)
            multiplier = errors.groupby(SERIES_KEYS)["scaled_shortfall"].quantile(quantile).clip(lower=0)
            buffers.append(multiplier.rename("uncertainty_multiplier").reset_index().assign(
                lead_days=lead_days, forecast=column,
            ))

    return pd.concat(buffers, ignore_index=True)


def plan_replenishment(weekly_forecast, on_hand, on_order, lead_days, *, buffer_rate=None, uncertainty=None):
    """Compute a weekly order-up-to decision for aligned SKU/store series."""
    protection = weekly_forecast + weekly_forecast / REVIEW_DAYS * lead_days
    if buffer_rate is None:
        safety_stock = uncertainty * np.sqrt(protection.clip(lower=1))
    else:
        safety_stock = weekly_forecast * buffer_rate
    stock_target = np.ceil(protection + safety_stock).astype("int64")
    position = on_hand + on_order
    return pd.DataFrame({
        "protection_demand": protection,
        "safety_stock": safety_stock,
        "stock_target": stock_target,
        "inventory_position": position,
        "reorder_units": (stock_target - position).clip(lower=0),
    })


def simulate_inventory(daily_demand, forecasts, starting_stock, lead_days, *, buffer_rate=None, uncertainty=None):
    """Replay weekly orders, start-of-day receipts, and daily lost sales."""
    if not isinstance(lead_days, Integral) or lead_days < 1:
        raise ValueError("Lead time must be a positive whole number of days.")
    if (buffer_rate is None) == (uncertainty is None):
        raise ValueError("Provide either a fixed buffer rate or an uncertainty multiplier.")
    if buffer_rate is not None and (not np.isfinite(buffer_rate) or buffer_rate < 0):
        raise ValueError("Fixed buffer rate must be finite and nonnegative.")

    demand = daily_demand.sort_index().reindex(columns=starting_stock.index)
    if demand.empty or not demand.index.is_unique or not demand.index.to_series().diff().dropna().eq(
        pd.Timedelta(days=1)
    ).all():
        raise ValueError("Daily demand must cover consecutive dates with one row per date.")
    if not np.isfinite(demand).all().all() or demand.lt(0).any().any():
        raise ValueError("Demand must be finite and nonnegative for every stocked SKU.")
    if not starting_stock.index.is_unique or not np.isfinite(starting_stock).all() or starting_stock.lt(0).any():
        raise ValueError("Starting stock must be finite and nonnegative with one value per SKU and store.")
    if uncertainty is not None:
        uncertainty = uncertainty.reindex(starting_stock.index)
        if not np.isfinite(uncertainty).all() or uncertainty.lt(0).any():
            raise ValueError("Each SKU and store requires a finite, nonnegative uncertainty multiplier.")

    if not forecasts.index.is_unique or not np.isfinite(forecasts).all() or forecasts.lt(0).any():
        raise ValueError("Weekly forecasts must be finite and nonnegative with unique keys.")
    origins = forecasts.index.get_level_values("forecast_origin").unique().sort_values()
    if not origins.to_series().diff().dropna().eq(pd.Timedelta(days=REVIEW_DAYS)).all():
        raise ValueError("Weekly forecast cutoffs must be seven days apart.")
    review_dates = set(origins + pd.Timedelta(days=1))

    on_hand = starting_stock.copy()
    zero = starting_stock * 0
    on_order = zero.copy()
    arrivals = {}
    ledger = []

    for day, daily_units in demand.iterrows():
        opening = on_hand.copy()
        received = arrivals.pop(day, zero)
        on_hand = on_hand + received
        on_order = on_order - received
        ordered = zero
        safety_stock = zero

        if day in review_dates:
            origin = day - pd.Timedelta(days=1)
            forecast_7 = forecasts.loc[origin].reindex(on_hand.index)
            if forecast_7.isna().any():
                raise ValueError("Each review requires a forecast for every stocked SKU and store.")
            plan = plan_replenishment(
                forecast_7, on_hand, on_order, lead_days, buffer_rate=buffer_rate, uncertainty=uncertainty
            )
            safety_stock = plan["safety_stock"]
            ordered = plan["reorder_units"]
            arrivals[day + pd.Timedelta(days=lead_days)] = ordered
            on_order = on_order + ordered

        filled = np.minimum(on_hand, daily_units)
        on_hand = on_hand - filled
        ledger.append(pd.DataFrame({
            "opening_stock": opening,
            "received": received,
            "ordered": ordered,
            "demand": daily_units,
            "filled": filled,
            "unmet": daily_units - filled,
            "closing_stock": on_hand,
            "safety_stock": safety_stock,
            "on_order": on_order,
        }).reset_index().assign(date=day))

    return pd.concat(ledger, ignore_index=True)
