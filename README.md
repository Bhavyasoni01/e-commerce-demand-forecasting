# Retail Demand Forecasting and Inventory Optimization

A retailer reviewing stock every week needs to decide how much to order for each product at each location. Ordering too little leaves demand unfilled before the next delivery. Ordering too much ties up money in inventory.

This project forecasts the next seven days of sales and recommends a reorder quantity for **200 SKU–store pairs**. The recommendation accounts for supplier lead time, stock on hand, outstanding orders, and forecast uncertainty. It runs as a weekly batch with a FastAPI service that reads the latest output.

[Project decisions and rationale](PROJECT_DECISIONS.md) · [Try the API with sample data](#try-the-api-without-m5) · [Verified GitHub Actions run](https://github.com/Bhavyasoni01/e-commerce-demand-forecasting/actions/runs/51950405968)

## Architecture

![Architecture of the retail forecasting system, from training and weekly replenishment to Minikube serving, monitoring, and CI](docs/retail-architecture.svg)

Training and the batch run on the host. FastAPI serves the published CSVs in Minikube. GitHub Actions creates its own temporary cluster for the smoke test.

## Forecasting results

The dataset contains **388,200 daily sales rows** for 100 shared FOODS SKUs at Walmart stores `CA_1` and `CA_2`. The seasonal baseline repeats last week's sales by weekday. XGBoost uses weekday and sales history available at the weekly cutoff. Optuna tunes on four expanding validation weeks within training, and the final comparison covers April 25 through May 22, 2016. [M5 dataset](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data) · [Baseline report](reports/backtest.md)

| Forecast | Backtest WAPE | Backtest bias |
| --- | ---: | ---: |
| Seasonal naïve | 43.03% | −3.32% |
| XGBoost with weekday and lag 7, 100 Optuna trials | 43.21% | −9.91% |
| Tuned XGBoost with lag 14 and recent sales average | **39.19%** | −5.07% |
| Tuned XGBoost with lag 28 and recent sales average | 39.63% | −5.37% |
| Tuned 14-day XGBoost with store bias correction | 39.41% | **−2.82%** |

WAPE measures absolute error relative to actual sales after aggregating predictions into weekly SKU–store totals. Bias measures signed error, with negative bias indicating underforecasting. The 14-day model improved WAPE by **3.84 percentage points** over seasonal naïve on these weeks. The rolling store adjustment reduced underforecasting in `CA_2` from **−7.51% to −3.05%**, with a small increase in overall WAPE. Tree SHAP identified the recent seven-day sales average as the largest contributor to daily predictions. [Lag experiments](notebooks/06_longer_sales_lags.ipynb) · [SHAP examples](notebooks/07_shap_explainability.ipynb)

## Inventory results

The reorder rule tops up inventory position (on-hand plus outstanding units) to cover the weekly review period, supplier lead time, and safety stock. We tested 24 fixed-buffer configurations. The highest simulated fill rate was **92.65%**, below the 95% target. The batch policy uses store bias correction and dynamic safety stock calibrated from historical forecast errors for each SKU, store, and lead time.

| Supplier lead time | Seasonal with 20% buffer | Corrected XGBoost with dynamic stock |
| --- | ---: | ---: |
| 2 days | 87.81% fill | **95.91% fill** |
| 5 days | 86.22% fill | **94.00% fill** |

At two days, the combined policy reduced unmet units from 1,519 to 510 while increasing average closing stock from 13.39 to 26.31 units per SKU–store. Raw XGBoost with dynamic stock was the least-cost policy that met 95% fill under the base cost assumptions. The five-day case stayed below target. M5 records sales, so the simulation uses sales as a demand proxy. Stock levels, lead times, and costs are modeled assumptions. [Fixed-buffer sweep and cost analysis](notebooks/09_inventory_policy_analysis.ipynb) · [Dynamic safety stock comparison](notebooks/10_bias_correction_dynamic_stock.ipynb)

## Try the API without M5

From the project root, use Python 3.11 and the synthetic batch fixture to try the same serving path used in CI. This example needs only the API dependencies.

```bash
python -m pip install -r requirements.api.txt
BATCH_OUTPUT_DIR=tests/fixtures python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

In another terminal, query the sample SKU and store. The expected weekly forecast is **21 units** and the suggested reorder is **20 units**. [Interactive API docs](http://127.0.0.1:8000/docs)

```bash
curl 'http://127.0.0.1:8000/forecast?store_id=CI_STORE&item_id=CI_SKU'
```

| Endpoint | Response |
| --- | --- |
| `GET /forecast?store_id=…&item_id=…` | Weekly forecast, reorder quantity, stock inputs, model version, and expected arrival for a positive order. An unknown pair returns HTTP 404. |
| `GET /health` | Selected batch cutoff and SKU–store count. A missing readable batch returns HTTP 503. |
| `GET /metrics` | Prometheus request, latency, and batch freshness metrics. |

The service reads `reports/batch/` by default. It selects the newest cutoff across available `weekly_reorders.csv` files, using file modification time to break ties.

## Reproduce the forecast and publish a batch

### 1. Prepare the data

Place `sales_train_evaluation.csv`, `calendar.csv`, and `sell_prices.csv` under `dataset/`. Install the project requirements and run [the cleaning notebook](notebooks/01_data_cleaning.ipynb) followed by [the feature engineering notebook](notebooks/03_feature_engineering.ipynb) in a Python notebook environment. They write `m5_sales.parquet` and `m5_features.parquet` under `data/processed/`. [Download the M5 files](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data)

```bash
python -m pip install -r requirements.txt
python backtest.py dataset/sales_train_evaluation.csv
```

The baseline backtest produces daily forecasts, weekly totals, and the Markdown report. It also accepts `--stores`, `--items`, `--windows`, and `--output-dir`. The [notebooks](notebooks/) cover exploration, model tuning, SHAP, and the inventory experiments.

### 2. Register the model and attach calibration

```bash
python track_model.py
python prepare_batch_calibration.py --model-version 1
```

Use the version printed by `track_model.py` in place of `1` if the model already has registered versions. MLflow records parameters, split dates, backtest metrics, and the model artifact in the `Retail_Demand_Forecasting` experiment. The registry entry is `Retail_Demand_XGBoost_14Day`. The calibration script attaches out-of-time store bias history and safety-stock multipliers to that version's training run.

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Open the [MLflow UI](http://127.0.0.1:5000).

### 3. Generate forecasts and reorder suggestions

```bash
python batch_forecast.py --model-version 1 --demo-stock --lead-days 2
```

This uses the latest completed weekly cutoff and writes `daily_forecasts.csv` and `weekly_reorders.csv` under `reports/batch/`. Demo stock uses prior-week sales as on-hand inventory and assumes zero outstanding orders. To use a stock snapshot, replace `--demo-stock` with `--inventory stock.csv`. The CSV needs `store_id,item_id,on_hand,on_order` and one row per forecast pair, with received units already reflected in on-hand stock. Use `--lead-days 5` for the slower supplier, `--cutoff` to replay an aligned cutoff, or `--output-dir` to publish to a shared folder.

Start the API with `python -m uvicorn app:app --host 127.0.0.1 --port 8000` to read the generated batch, then query `CA_2` and `FOODS_1_012`. Raw M5 files, processed data, local stock snapshots, batch CSVs, and local MLflow files are ignored by Git.

## Run in Docker Desktop or Minikube

The API image reads from a read-only batch mount. For Docker Desktop, publish the batch into a shared host folder and mount it at `/batch`. Substitute your registered model version in the batch command if needed.

```bash
BATCH_SHARE="$HOME/.local/share/retail-demand-api/batch"
python batch_forecast.py --model-version 1 --demo-stock --lead-days 2 \
  --output-dir "$BATCH_SHARE/demo"

docker --context desktop-linux build -f dockerfile.api -t retail-demand-api:monitoring .
docker --context desktop-linux run --rm -d --name retail-demand-api \
  -p 127.0.0.1:8080:8080 \
  --mount "type=bind,source=$BATCH_SHARE,target=/batch,readonly" \
  retail-demand-api:monitoring
```

Open [Docker API docs](http://127.0.0.1:8080/docs). To run the same image on the Docker Desktop-backed Minikube profile, load it and keep the host mount running in a dedicated terminal.

```bash
minikube -p minikube start
minikube -p minikube image load retail-demand-api:monitoring
bash k8s/mount-batch.sh
```

In another terminal, apply the Deployment and Service. Readiness checks that the pod can read a batch.

```bash
kubectl --context minikube apply -f k8s/deployment.yaml -f k8s/service.yaml
kubectl --context minikube rollout status deployment/retail-demand-api
kubectl --context minikube port-forward service/retail-demand-api 8081:80
```

Open [Minikube API docs](http://127.0.0.1:8081/docs). Publish later batch files to the same shared folder. The service picks them up on the next request.

## Monitoring, tests, and CI

With Prometheus already running in the Minikube `monitoring` namespace, apply the metrics Service and Grafana dashboard, then install the retail alert rules.

```bash
minikube -p minikube image load grafana/grafana:13.3.1
kubectl --context minikube apply -f k8s/monitoring/
python k8s/monitoring/apply_alerts.py
```

Run the port forwards in separate terminals.

```bash
kubectl --context minikube port-forward --address 127.0.0.1 service/retail-grafana 3001:3000
kubectl --context minikube -n monitoring port-forward --address 127.0.0.1 service/prometheus-server 9091:80
```

The dashboard shows request count, p95 latency, client and server errors, and batch freshness. Alerts cover a forecast error rate above 20%, p95 above 250 ms, a batch publication older than eight days, and a missing readable batch. The alert for an old batch uses file publication time so a newly published historical replay can be monitored correctly. [Grafana dashboard](http://127.0.0.1:3001/d/retail-demand-api/retail-demand-api) · [Prometheus alerts](http://127.0.0.1:9091/alerts) · [Alert rules](k8s/monitoring/alerts.yaml)

```bash
python -m unittest discover -s tests -v
(cd k8s/monitoring && promtool check rules alerts.yaml && promtool test rules alerts.test.yaml)
```

The **17 unit tests** cover leakage, order arrivals, lost sales, and API behavior using small fixtures. GitHub Actions runs the tests, builds the API image, and deploys it to an ephemeral Minikube cluster with a synthetic batch. The smoke test checks health, forecast and reorder values from the mounted CSV, and HTTP 404 for an unknown SKU. The project currently runs a manual weekly batch and a local Kubernetes deployment. [GitHub Actions workflow](.github/workflows/api-ci.yml) · [Successful hosted run](https://github.com/Bhavyasoni01/e-commerce-demand-forecasting/actions/runs/51950405968)

## Live Minikube screenshots

### FastAPI forecast

The API returned a 55.81-unit weekly forecast and recommended ordering 62 units for `FOODS_1_012` at `CA_2` with a two-day lead time.

![FastAPI response showing the weekly forecast and 62-unit reorder for CA_2](docs/screenshots/fastapi-minikube.png)

### Prometheus alerts

Prometheus loaded the four retail rules. All four were inactive during this capture.

![Prometheus Alerts page filtered to the four retail alert rules](docs/screenshots/prometheus-retail-alerts.png)

### Grafana dashboard

The dashboard shows local test traffic, forecast latency, and batch freshness. The cutoff age reflects the historical M5 replay. Publication age reflects when the CSV was written.

![Grafana Retail Demand API dashboard with request counts, errors, latency, and batch freshness](docs/screenshots/grafana-retail-dashboard.png)

## Repository guide

| Path | Purpose |
| --- | --- |
| [`notebooks/`](notebooks/) | Data preparation, exploration, model experiments, SHAP, and inventory policy comparisons |
| [`forecast.py`](forecast.py), [`inventory.py`](inventory.py) | Shared feature, calibration, and replenishment logic |
| [`track_model.py`](track_model.py), [`prepare_batch_calibration.py`](prepare_batch_calibration.py) | MLflow training, registration, and batch calibration |
| [`batch_forecast.py`](batch_forecast.py), [`app.py`](app.py) | Weekly forecast and reorder publishing, then API serving |
| [`k8s/`](k8s/), [`tests/`](tests/) | Local deployment, monitoring, tests, and the synthetic batch |
