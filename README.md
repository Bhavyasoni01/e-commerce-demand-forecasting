# Retail Demand Forecasting and Inventory Optimization

The first milestone is a seven-day sales forecast for each SKU and store. It
establishes the seasonal naïve baseline for later models and replenishment
experiments.

## Clean the M5 data

Run [the cleaning notebook](notebooks/01_data_cleaning.ipynb) from the project
root or the `notebooks/` folder. It uses `sales_train_evaluation.csv`,
`calendar.csv`, and `sell_prices.csv` from `dataset/`. It reshapes the same
100 grocery SKUs into daily rows and writes `data/processed/m5_sales.parquet`
for data exploration.

## Explore the cleaned sales

Run [the exploration notebook](notebooks/02_data_exploration.ipynb) after
cleaning. It reads the Parquet file and compares price coverage, store
patterns, and SKU sales frequency using history before the four backtest
weeks.

## Build the first features

Run [the feature engineering notebook](notebooks/03_feature_engineering.ipynb)
to write `data/processed/m5_features.parquet` with weekday and seven-day
sales lag. The notebook checks that each lag was available at its weekly
forecast cutoff and labels the final four weeks as backtest rows.

## Compare XGBoost to the baseline

Run [the model experimentation notebook](notebooks/04_model_experimentation.ipynb)
to fit an XGBoost regressor on weekday and seven-day sales lag. It compares
weekly totals from both models on the same four backtest weeks.

## Tune XGBoost

Run [the Optuna notebook](notebooks/05_optuna_tuning.ipynb) to tune weekly
WAPE on expanding training windows and compare the tuned model, untuned
model, and seasonal baseline on the four backtest weeks. The notebook
also reports accuracy, precision, recall, and F1 for the illustrative
threshold of at least seven units per SKU–store week.

## Run the backtest

Use Python 3.10 or later. Place `sales_train_evaluation.csv` under `dataset/`
after extracting it from the M5 archive. The script also accepts
`sales_train_validation.csv` if you pass that file instead.
[M5 competition data](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data) ·
[Nixtla mirror](https://github.com/Nixtla/m5-forecasts/tree/main/datasets)

```bash
python -m pip install -r requirements.txt
python backtest.py dataset/sales_train_evaluation.csv
```

The default run takes the first 100 shared FOODS SKU IDs in alphabetical
order across CA_1 and CA_2. It evaluates the latest four non-overlapping
weeks in the input. Choose a different subset with `--stores`, `--items`,
and `--windows`. Use `--output-dir` to keep multiple runs.

## How the baseline works

At the end of each week, copy the seven daily values just observed into the
next seven days, one day at a time. For example, a Monday with 12 units sold
becomes a forecast of 12 units for the following Monday. The next backtest
window starts after the forecast week ends and those actuals are available.

M5 names its day columns `d_1`, `d_2`, and so on. The outputs keep those
labels so a forecast can be traced straight to the source CSV. M5 measures
recorded sales, which can understate demand when stock runs out.

## Read the results

- [`reports/backtest.md`](reports/backtest.md) summarizes accuracy overall,
  by forecast week, and by store.
- `reports/daily_forecasts.csv` records each prediction with its forecast
  origin, the source day it copied, and the target day's actual sales.
- `reports/weekly_totals.csv` contains the per-SKU, per-store, seven-day
  totals used in the report.

**MAE** is the mean absolute error of the weekly totals in units. **WAPE**
is the sum of their absolute errors divided by total actual sales.
**Bias** is the sum of forecast minus actual divided by total actual sales.
Positive bias means overforecasting. Both percentages are undefined when
total actual sales are zero.

## Inventory modules and tests

The [inventory notebook](notebooks/10_bias_correction_dynamic_stock.ipynb)
runs the latest forecast and replenishment policy using [forecast.py](forecast.py)
and [inventory.py](inventory.py). Run the unit tests from the project root
after installing the requirements.

```bash
python -m unittest discover -s tests -v
```

The tests use small, hand-checkable fixtures and run without the M5 files.

## Track and register the tuned forecast

Install the project requirements and run the script from the project root.

```bash
python track_model.py
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Open the MLflow UI at [localhost:5000](http://127.0.0.1:5000). Look for the
`Retail_Demand_Forecasting` experiment and the
`Retail_Demand_XGBoost_14Day` registered model. Each successful logging
run creates a model version. SQLite stores runs and registry metadata
in `mlflow.db`, and the model and backtest files live in `mlruns/`.

The script logs the tuned parameters, date split, weekly backtest scores,
and seasonal baseline WAPE. It registers the XGBoost regressor with its
four feature columns and verifies that the registered version reproduces
the model's original predictions. The artifact returns raw sales
predictions. The backtest applies the zero floor before scoring. Store bias
correction and inventory policies are separate steps.

## Run weekly batch forecasting

Prepare the calibration once per registered model version. That step
attaches out-of-time bias history and dynamic safety-stock multipliers to
the model's MLflow run.

```bash
python prepare_batch_calibration.py --model-version 1
python batch_forecast.py --demo-stock --lead-days 2
```

The batch uses the latest completed weekly cutoff by default, aligned to
the registered model's training end. It loads the model and its
calibration artifacts from MLflow and does not refit. The bias factor
uses the last eight completed weeks. The output folder under
`reports/batch/` contains seven daily forecasts and one weekly reorder
suggestion per SKU and store.

Use the command above to try the batch with the available M5 data.
Demo mode uses prior-week sales as on-hand stock and assumes zero
outstanding orders. For a live batch, pass the path to an existing CSV
with `--inventory` in place of `--demo-stock`. Use the header
`store_id,item_id,on_hand,on_order` and include one row per forecast SKU
and store. The snapshot should include any stock already received on
the order date. Use `--cutoff`
to replay an earlier weekly cutoff, `--sales` for a refreshed cleaned
Parquet, and `--output-dir` to choose where to save the CSVs.

## Serve the latest weekly batch

Start the FastAPI service from the project root.

```bash
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Try [the API docs](http://127.0.0.1:8000/docs) or query a SKU and store.

```bash
curl 'http://127.0.0.1:8000/forecast?store_id=CA_2&item_id=FOODS_1_012'
```

`forecast_7` is the bias-corrected weekly sales forecast. `reorder_units`
is the suggested order after allowing for stock on hand, outstanding
orders, safety stock, and lead time. Dates and the stock source are
included. A zero reorder has an empty arrival date.

The service reads `weekly_reorders.csv` under `reports/batch/` each time
it serves a request. It uses the newest forecast cutoff and breaks ties
with the file's modification time. Set `BATCH_OUTPUT_DIR` to read a
different directory. The health endpoint returns the batch cutoff and
SKU–store count. A missing batch returns HTTP 503, and a SKU–store
pair absent from the latest batch returns HTTP 404.

## Run the API in Docker Desktop

Run these commands from the project root. They use the existing
`desktop-linux` Docker context. The batch writes its CSVs to a small
host directory that Docker Desktop can share. The API mounts that
directory read-only.

```bash
BATCH_SHARE="$HOME/.local/share/retail-demand-api/batch"
python batch_forecast.py --demo-stock --lead-days 2 --output-dir "$BATCH_SHARE/stock-sample"

docker --context desktop-linux build -f dockerfile.api -t retail-demand-api .
docker --context desktop-linux run --rm -d --name retail-demand-api \
  -p 127.0.0.1:8080:8080 \
  --mount "type=bind,source=$BATCH_SHARE,target=/batch,readonly" \
  retail-demand-api
```

Open [Swagger UI](http://127.0.0.1:8080/docs) or query the service.

```bash
curl 'http://127.0.0.1:8080/forecast?store_id=CA_2&item_id=FOODS_1_012'
```

Use the same `--output-dir` for future host batch runs. The API picks up
new CSVs on the next request. To mount `reports/batch/` on the SATA drive
directly, first share that path in Docker Desktop's File sharing settings,
then use it as the bind source. Stop the container with
`docker --context desktop-linux stop retail-demand-api`.

## Run the API on Minikube

Use the existing Minikube profile and the Docker image from the previous
section. The Deployment runs one pod and mounts the batch outputs
read-only. Its readiness probe checks that the API can read a batch.

Start Minikube and load the existing image.

```bash
minikube -p minikube start
docker --context desktop-linux build -f dockerfile.api -t retail-demand-api:monitoring .
minikube -p minikube image load retail-demand-api:monitoring
```

In a dedicated terminal, mount the same batch directory used by the
Docker service and keep the mount command running. The script uses an
SSH loopback tunnel so Docker Desktop’s Minikube node can reach the host
file server.

```bash
bash k8s/mount-batch.sh
```

In another terminal, apply both manifests and forward the Service to a
local port. Port 8081 leaves the standalone Docker service on port 8080.

```bash
kubectl --context minikube apply -f k8s/
kubectl --context minikube rollout status deployment/retail-demand-api
kubectl --context minikube port-forward service/retail-demand-api 8081:80
```

Open [Swagger UI](http://127.0.0.1:8081/docs) or query the service.

```bash
curl 'http://127.0.0.1:8081/forecast?store_id=CA_2&item_id=FOODS_1_012'
```

Write new batch outputs to the same host directory. The API reads them
on the next request without rebuilding the image or restarting the pod.

## Monitor the Minikube API

The API exposes Prometheus metrics at `/metrics`. The annotated metrics
Service is discovered by the existing Prometheus installation in the
`monitoring` namespace. Grafana has a provisioned Prometheus data source
and a **Retail Demand API** dashboard. Apply the API Deployment after
building and loading the monitored image as shown above, then run:

```bash
minikube -p minikube image load grafana/grafana:13.3.1
kubectl --context minikube apply -f k8s/monitoring/
kubectl --context minikube port-forward --address 127.0.0.1 service/retail-grafana 3001:3000
```

Open [the dashboard](http://127.0.0.1:3001/d/retail-demand-api/retail-demand-api).
This is a local, read-only Grafana viewer. The dashboard tracks forecast
request count, p95 latency, and 4xx and 5xx responses. It also shows
whether a batch is readable, its publication age, and its forecast cutoff
age. The published timestamp updates when the selected CSV is written;
the cutoff is the historical date the batch forecasts from. Prometheus
can scrape the metrics endpoint even if a missing batch makes the
API pod unready for normal traffic. The existing scrape interval is one
minute.

## Alert on the Minikube API

The retail rules are evaluated by the existing Prometheus in the
`monitoring` namespace. Install or update them with:

```bash
python k8s/monitoring/apply_alerts.py
kubectl --context minikube -n monitoring port-forward --address 127.0.0.1 service/prometheus-server 9091:80
```

Open the [Prometheus Alerts page](http://127.0.0.1:9091/alerts) and look for
the `retail-demand-api` group. The installer manages that group in the
existing `alerts` rule file. Prometheus reloads the ConfigMap automatically.

| Alert | Condition |
| --- | --- |
| High error rate | More than 20% of forecast responses are 4xx or 5xx for five minutes |
| Slow responses | Forecast p95 exceeds 250 ms for five minutes |
| Stale batch | The selected CSV has gone more than eight days without publication, for ten minutes |
| Missing batch | The API reports no readable weekly CSV for two minutes |

The first two alerts use a five-minute measurement window and require at
least ten forecast requests in that window. Health checks and metric
scrapes are excluded. The stale rule uses the CSV publication timestamp,
so the historical M5 forecast cutoff does not trigger it. The existing
Alertmanager has a local receiver with no external notification integration.

Validate and test the rules with Prometheus's `promtool`:

```bash
cd k8s/monitoring
promtool check rules alerts.yaml
promtool test rules alerts.test.yaml
```

## GitHub Actions

[API CI](.github/workflows/api-ci.yml) runs on pushes and pull requests to
`main` and can be started manually from GitHub Actions. In one job it:

1. Runs the unit tests with Python 3.11.
2. Builds the FastAPI image from `dockerfile.api`.
3. Loads it into an ephemeral Minikube node, seeds the mounted batch
   directory with a one-row synthetic CSV, and applies the API manifests.
4. Checks health, the expected forecast and reorder, and HTTP 404 for an
   unknown SKU through the Kubernetes Service.

The CI deployment is for the smoke test. The workflow uses the fixture in
`tests/fixtures/weekly_reorders.csv` and requires no M5 dataset, stock
snapshot, or MLflow database. Keep downloaded M5 data in `dataset/`,
processed files in `data/`, and any local inventory snapshot at `stock.csv`.
Those paths and the local MLflow database and artifacts are ignored by Git.
