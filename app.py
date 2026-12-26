"""Serve weekly forecasts and reorder suggestions from batch CSVs."""

import csv
import os
from datetime import date, datetime, time, timezone
from pathlib import Path
from time import perf_counter

from fastapi import FastAPI, HTTPException, Query, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, ConfigDict, ValidationError


BATCH_DIR = Path(os.environ.get("BATCH_OUTPUT_DIR", Path(__file__).parent / "reports" / "batch"))
app = FastAPI(title="Retail Demand Forecast API")

REQUESTS = Counter("retail_http_requests_total", "API requests by endpoint and status.", ["endpoint", "status"])
LATENCY = Histogram(
    "retail_http_request_duration_seconds",
    "API request duration in seconds.",
    ["endpoint"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5),
)
BATCH_AVAILABLE = Gauge("retail_batch_available", "Whether a readable weekly batch is available.")
BATCH_PUBLISHED = Gauge("retail_batch_published_timestamp_seconds", "Modification time of the selected weekly CSV.")
BATCH_CUTOFF = Gauge("retail_batch_forecast_cutoff_timestamp_seconds", "UTC date of the selected forecast cutoff.")


@app.middleware("http")
async def record_request_metrics(request: Request, call_next):
    endpoint = request.url.path
    if endpoint not in ("/forecast", "/health"):
        return await call_next(request)

    started = perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        REQUESTS.labels(endpoint, status).inc()
        LATENCY.labels(endpoint).observe(perf_counter() - started)


class ForecastResponse(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    store_id: str
    item_id: str
    forecast_origin: date
    order_date: date
    expected_arrival: date | None
    model_version: int
    stock_source: str
    lead_days: int
    forecast_7: float
    raw_forecast_7: float
    bias_factor: float
    on_hand: int
    on_order: int
    safety_stock: float
    stock_target: int
    inventory_position: int
    reorder_units: int


def latest_batch():
    """Prefer the newest forecast cutoff, then the most recently written batch."""
    latest_key = None
    latest_rows = []
    required_columns = ForecastResponse.model_fields.keys()

    for path in BATCH_DIR.rglob("weekly_reorders.csv"):
        try:
            with path.open(newline="", encoding="utf-8") as file:
                reader = csv.DictReader(file, strict=True)
                first = next(reader, None)
                if first is None or not required_columns <= first.keys():
                    continue
                origin = date.fromisoformat(first["forecast_origin"])
                written = os.fstat(file.fileno()).st_mtime_ns
                key = (origin, written, str(path))
                if latest_key is None or key > latest_key:
                    rows = [first, *reader]
                    if any(row["forecast_origin"] != first["forecast_origin"] for row in rows):
                        continue
                    latest_key, latest_rows = key, rows
        except (OSError, ValueError, TypeError, csv.Error):
            continue

    if not latest_rows:
        raise HTTPException(status_code=503, detail="No readable weekly batch found. Run batch_forecast.py first.")
    return latest_key[0], latest_key[1] / 1_000_000_000, latest_rows


@app.get("/health")
def health():
    cutoff, _, rows = latest_batch()
    return {"status": "healthy", "forecast_origin": cutoff, "sku_store_pairs": len(rows)}


@app.get("/forecast", response_model=ForecastResponse)
def forecast(store_id: str = Query(min_length=1), item_id: str = Query(min_length=1)):
    _, _, rows = latest_batch()
    matches = [row for row in rows if row["store_id"] == store_id and row["item_id"] == item_id]
    if not matches:
        raise HTTPException(status_code=404, detail="SKU and store were not found in the latest batch.")
    if len(matches) != 1:
        raise HTTPException(status_code=503, detail="The latest batch contains duplicate rows for this SKU and store.")

    row = matches[0]
    try:
        return ForecastResponse.model_validate({**row, "expected_arrival": row["expected_arrival"] or None})
    except ValidationError as error:
        raise HTTPException(status_code=503, detail="The latest batch contains an invalid forecast row.") from error


@app.get("/metrics", include_in_schema=False)
def metrics():
    try:
        cutoff, published, _ = latest_batch()
    except HTTPException:
        BATCH_AVAILABLE.set(0)
        BATCH_PUBLISHED.set(float("nan"))
        BATCH_CUTOFF.set(float("nan"))
    else:
        BATCH_AVAILABLE.set(1)
        BATCH_PUBLISHED.set(published)
        BATCH_CUTOFF.set(datetime.combine(cutoff, time.min, tzinfo=timezone.utc).timestamp())
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
