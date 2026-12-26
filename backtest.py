import argparse
from pathlib import Path

import pandas as pd


WEEK = 7
SERIES_COLUMNS = ["store_id", "item_id"]


def load_sales(path, stores, item_limit, days_needed):
    header = pd.read_csv(path, nrows=0).columns
    day_numbers = sorted(
        int(column[2:])
        for column in header
        if column.startswith("d_") and column[2:].isdigit()
    )
    if len(day_numbers) < days_needed:
        raise ValueError(f"Need at least {days_needed} daily sales columns.")

    recent_days = day_numbers[-days_needed:]
    if recent_days != list(range(recent_days[0], recent_days[0] + days_needed)):
        raise ValueError("The backtest needs consecutive daily sales columns.")
    day_columns = [f"d_{number}" for number in recent_days]

    sales = pd.read_csv(path, usecols=[*SERIES_COLUMNS, "cat_id", *day_columns])
    food = sales.loc[sales["cat_id"].eq("FOODS") & sales["store_id"].isin(stores)]
    # Use the same SKUs at every store. Selection uses IDs only.
    store_counts = food.groupby("item_id")["store_id"].nunique()
    items = sorted(store_counts[store_counts.eq(len(stores))].index)[:item_limit]
    if not items:
        raise ValueError("No FOODS items are shared by the requested stores.")

    subset = food.loc[food["item_id"].isin(items), [*SERIES_COLUMNS, *day_columns]]
    if subset.duplicated(SERIES_COLUMNS).any():
        raise ValueError("Expected one sales row per SKU and store.")
    if subset[day_columns].isna().any().any():
        raise ValueError("The selected sales rows contain missing values.")
    return subset.sort_values(SERIES_COLUMNS).reset_index(drop=True), day_columns


def backtest(sales, day_columns):
    windows = []
    for start in range(WEEK, len(day_columns), WEEK):
        previous_week = day_columns[start - WEEK : start]
        forecast_week = day_columns[start : start + WEEK]
        for source_day, target_day in zip(previous_week, forecast_week, strict=True):
            predictions = sales[SERIES_COLUMNS].copy()
            predictions["forecast_origin"] = previous_week[-1]
            predictions["target_day"] = target_day
            predictions["source_day"] = source_day
            predictions["forecast_units"] = sales[source_day]
            predictions["actual_units"] = sales[target_day]
            windows.append(predictions)

    daily = pd.concat(windows, ignore_index=True)
    weekly = daily.groupby(["forecast_origin", *SERIES_COLUMNS], sort=False)[
        ["forecast_units", "actual_units"]
    ].sum().reset_index()
    return daily, weekly


def metric_row(group, weekly):
    error = weekly["forecast_units"] - weekly["actual_units"]
    actual_units = weekly["actual_units"].sum()
    wape = f"{error.abs().sum() / actual_units:.1%}" if actual_units else "N/A"
    bias = f"{error.sum() / actual_units:+.1%}" if actual_units else "N/A"
    return f"| {group} | {len(weekly):,} | {error.abs().mean():.2f} | {wape} | {bias} |"


def make_report(path, daily, weekly):
    lines = [
        "# Seasonal naïve backtest",
        "",
        f"Input file **{path.name}**",
        "",
        f"Subset **{weekly['item_id'].nunique()} FOODS SKUs** across "
        f"**{weekly['store_id'].nunique()} stores**",
        "",
        f"Forecast period **{daily['target_day'].iloc[0]} to {daily['target_day'].iloc[-1]}** "
        f"across **{weekly['forecast_origin'].nunique()} weekly windows**",
        "",
        "Each forecast repeats the seven daily sales values available at the forecast origin. "
        "Metrics compare the seven-day totals for each SKU and store.",
        "",
        "| Group | SKU–store weeks | MAE (units) | WAPE | Bias |",
        "| --- | ---: | ---: | ---: | ---: |",
        metric_row("Overall", weekly),
    ]
    for origin, group in weekly.groupby("forecast_origin", sort=False):
        lines.append(metric_row(f"Week after {origin}", group))
    for store, group in weekly.groupby("store_id", sort=False):
        lines.append(metric_row(store, group))
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Backtest last week's sales on an M5 subset.")
    parser.add_argument("sales_csv", type=Path)
    parser.add_argument("--stores", nargs="+", default=["CA_1", "CA_2"])
    parser.add_argument("--items", type=int, default=100, help="Maximum number of shared SKUs.")
    parser.add_argument("--windows", type=int, default=4, help="Number of weekly forecast windows.")
    parser.add_argument("--output-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()
    if args.items < 1 or args.windows < 1:
        parser.error("--items and --windows must be positive.")
    if len(set(args.stores)) != len(args.stores):
        parser.error("--stores must contain distinct store IDs.")
    if not args.sales_csv.is_file():
        parser.error(f"Sales file not found: {args.sales_csv}")

    try:
        sales, day_columns = load_sales(
            args.sales_csv, args.stores, args.items, (args.windows + 1) * WEEK
        )
    except ValueError as error:
        parser.error(str(error))

    daily, weekly = backtest(sales, day_columns)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    daily.to_csv(args.output_dir / "daily_forecasts.csv", index=False)
    weekly.to_csv(args.output_dir / "weekly_totals.csv", index=False)
    report = make_report(args.sales_csv, daily, weekly)
    (args.output_dir / "backtest.md").write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
