# Retail Demand Forecasting and Inventory Optimization

## The problem

A retailer reviewing inventory every week needs to decide how many units of each product to order at each location. Order too little and some customer demand goes unfilled before the next delivery. Order too much and stock sits on the shelf, tying up money. The decision depends on expected sales, on-hand stock, outstanding orders, supplier lead time, and how far the forecast could be off.

This project produces a seven-day sales forecast and a suggested reorder quantity for each SKU–store pair. It uses Walmart stores from M5 as the locations in a retail replenishment prototype. M5 records sales, so the backtest uses recorded sales as a proxy for demand. Stock levels, receipts, lost sales, and operating costs are simulated. For setup and commands, see the [README](README.md).

## Dataset and exploration

| Decision | Why we made it |
| --- | --- |
| Start with 100 shared FOODS SKUs across `CA_1` and `CA_2` (200 series). Select the first shared item IDs alphabetically. | A small, repeatable subset keeps experiments easy to rerun and compare. Both stores carry the same selected products, so store comparisons use the same item set. |
| Reshape `sales_train_evaluation.csv` to one row per SKU, store, and day. Left-join the calendar by M5 day key and prices by store, item, and retail week. | Daily rows make exact-date lags and data checks straightforward. Left joins preserve sales rows when a price or event is missing. |
| Keep zero sales and missing prices as recorded. Save cleaned sales and model features as Parquet. | Zero sales can occur on priced days. Availability is unknown. Parquet preserves date and numeric types and lets each notebook start from the same inputs. |
| Explore history through April 24, 2016. Reserve the final four weeks for the model comparisons. | This keeps the exploration outside the evaluation period. Saturday had the highest average sales at both stores, and several products sold on very few priced days. Those observations motivated trying weekday and recent sales features. |

The cleaned dataset has **388,200 rows** from January 29, 2011 through May 22, 2016. It contains 221,321 zero-sales rows and 50,106 missing-price rows. The notebooks retain calendar and price fields for exploration. The model uses only the target weekday and past sales, which are available at the weekly cutoff. [M5 dataset](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data) · [Cleaning](notebooks/01_data_cleaning.ipynb) · [Exploration](notebooks/02_data_exploration.ipynb)

## Forecasting experiments

**Seasonal baseline.** Copy each of the last seven observed daily sales values to the same weekday in the next week. This gives us a simple benchmark that respects weekly seasonality and makes every prediction traceable to the source day. The four backtest weeks start April 25, May 2, May 9, and May 16, 2016, giving 800 SKU–store weeks. Models predict daily sales, with negative XGBoost predictions floored at zero. We sum the daily forecasts to weekly SKU–store totals before scoring because that is the quantity the ordering policy uses. [Baseline report](reports/backtest.md)

**Leakage checks.** Define each cutoff as the end of the day before the forecast week. Join lagged sales by exact date within the same SKU and store, so a missing day cannot shift a lag. Compute the recent average from the seven observed days ending at the cutoff and reuse it for all seven target days. Previously held-out sales become available as inputs only once their week has ended. The backtest models were fitted through April 24. Optuna used four expanding validation weeks within that training period, from March 28 through April 24, so each fold trained on dates before its validation week. [Feature engineering](notebooks/03_feature_engineering.ipynb) · [Optuna tuning](notebooks/05_optuna_tuning.ipynb)

**Model choices.** Start with a shallow XGBoost regressor on weekday and the 7-day lag to see if a model can improve on simply copying last week. The basic model came in slightly behind the baseline. Extending Optuna from 20 to 100 total trials moved backtest WAPE from 43.22% to 43.21%, so we next changed the features. We ran two separate 20-trial studies. Each added the recent seven-day average and either a 14-day or a 28-day lag. Both used the same rows with complete history for both longer lags, so the comparison used the same dates and SKU–store pairs. [First model](notebooks/04_model_experimentation.ipynb) · [Longer lags](notebooks/06_longer_sales_lags.ipynb)

| Forecast | Validation WAPE | Backtest WAPE | Backtest bias |
| --- | ---: | ---: | ---: |
| Seasonal naïve | 45.22% | 43.03% | −3.32% |
| Basic XGBoost | 47.89% | 43.24% | −9.93% |
| Weekday and lag 7, 20-trial tuning | 47.78% | 43.22% | −9.89% |
| Weekday and lag 7, 100-trial tuning | 47.76% | 43.21% | −9.91% |
| XGBoost with lag 14 and recent average | 41.45% | **39.19%** | −5.07% |
| XGBoost with lag 28 and recent average | **41.26%** | 39.63% | −5.37% |

WAPE is total absolute error divided by total actual sales. MAE gives typical error in units, and RMSE gives larger errors more weight. Bias uses signed error, so negative bias indicates underforecasting. We also reported accuracy, precision, recall, and F1 for the illustrative event of selling at least seven units in a SKU–store week. Model tuning used WAPE because replenishment needs a quantity.

We carried the **14-day model** into SHAP, inventory, and deployment after comparing the two longer-lag models on the backtest. It improved backtest WAPE by 3.84 percentage points over seasonal naïve and used less sales history at inference than the 28-day model. The 28-day model had lower validation WAPE. Because the final four weeks informed the choice between the candidates, a fresh period would give a stronger independent check of that choice. The four served inputs are weekday, lag 7, lag 14, and the cutoff average.

## Explain individual predictions with SHAP

We followed the loan-default project’s explanation format by ranking features by absolute impact and keeping the sign to show direction. For XGBoost, exact Tree SHAP contributions and the base value add up to the raw daily forecast. The impacts are measured in sales units.

Across the 5,600 backtest predictions, the seven-day cutoff average had the largest mean absolute contribution (1.201 units), followed by lag 14 (0.244), weekday (0.204), and lag 7 (0.068). For example, the model forecast 15.53 units for `FOODS_1_012` at `CA_2` on May 15 against zero recorded sales. The recent average contributed +10.76 units and lag 14 contributed +2.41. The notebook also shows a large underforecast and a close forecast, and lets you inspect any backtest row by SKU, store, and date. These values explain how the model used its inputs. [SHAP notebook](notebooks/07_shap_explainability.ipynb)

## Inventory simulation and optimization

### Weekly ordering and lead times

Both forecasts started with each SKU–store pair’s sales from the week before the backtest as on-hand inventory and zero outstanding orders. A review happens on the first forecast day, using forecasts made at the previous day’s close. The order-up-to calculation uses the expected demand over the protection period and the current inventory position.

```text
Protection period = 7 review days + supplier lead time
Protection demand = weekly forecast + supplier lead time × (weekly forecast / 7)
Stock target      = round up(protection demand + safety stock)
Inventory position = on-hand units + outstanding units
Suggested reorder = max(0, stock target − inventory position)
```

Two- and five-day leads give nine- and twelve-day protection periods. We extend the weekly forecast with its own daily average so the extra days use only cutoff information. The simulator receives orders at the start of their due day and fills that day’s demand from available stock. Any unmet units are treated as lost sales with no backorders. Outstanding orders count toward inventory position to avoid placing duplicate replenishments. The audit checked the lag dates, independently rebuilt the cutoff average, verified order and receipt quantities, and changed future simulated demand to confirm the first order stayed the same. [Inventory simulation](notebooks/08_inventory_simulation.ipynb) · [Policy audit](notebooks/09_inventory_policy_analysis.ipynb)

### Fixed buffer and cost trade-offs

The first simulation used a buffer equal to 20% of forecast weekly sales. At a two-day lead, tuned XGBoost lowered unmet units from 1,519 to 1,434 and average closing stock from 13.39 to 12.41 units per SKU–store against the seasonal forecast. We then tested **24 policies** across two forecasts (seasonal and 14-day XGBoost), two lead times (2 and 5 days), and six buffers (0% through 50% in 10-point steps). The notebook generates an interactive chart showing how average inventory held changes with fill rate, the share of demand units fulfilled.

We priced each replay using holding cost on daily closing stock, a penalty per unmet unit, and a fixed charge per positive SKU–store order. Base assumptions were **$0.02 per unit-day, $2 per unmet unit, and $5 per order**. Three alternate scenarios raised one rate at a time to $0.05, $5, and $10 respectively. The objective was the lowest simulated cost among policies with at least 95% fill. None of the fixed-buffer policies met it. The best fill was **92.65%** with 14-day XGBoost, a two-day lead, and a 50% buffer. That setting also had the lowest base cost without the fill constraint ($6,944.12). The preferred unconstrained policy changed under some cost scenarios. [Sensitivity and cost analysis](notebooks/09_inventory_policy_analysis.ipynb)

### Store bias correction and dynamic safety stock

The bias audit covered all three forecasts overall, by store, and at SKU level. Error can cancel across products and locations. The raw 14-day model underforecast `CA_1` by **1.32%** and `CA_2` by **7.51%**, even though it improved overall WAPE. At each review, we divided each store’s total actual sales by its total raw forecasts over the last eight completed weeks to get its correction multiplier. Only observed weeks can enter that ratio. CA_2’s backtest bias moved from **−7.51% to −3.05%** and overall bias from **−5.07% to −2.82%**. Overall WAPE rose from 39.19% to 39.41%, which captures the trade-off between total signed bias and absolute error.

A flat percentage gives the same relative buffer to products with different error patterns. We generated **29 out-of-time weekly forecasts** within training. Eight weeks initialized the store factors, 20 complete protection periods estimated uncertainty, and the final week updated bias before the backtest. For each SKU, store, lead time, and forecast variant, we divided historical protection-period shortfalls by the square root of forecast protection demand (with a demand floor of one). The 95th percentile of that scaled error, floored at zero, became a frozen multiplier. At each review we multiply it by the same square-root scale using the current forecast, so the safety-stock units change with forecast volume. The 95th-percentile setting is a calibration choice. Fill rate is measured separately in the replay.

| Lead time | Policy | Fill rate | Unmet units | Avg. closing stock | Base cost |
| --- | --- | ---: | ---: | ---: | ---: |
| 2 days | Seasonal, 20% buffer | 87.81% | 1,519 | 13.39 | $7,582.48 |
| 2 days | Raw XGBoost, dynamic | 95.87% | 515 | 25.63 | **$7,190.22** |
| 2 days | Corrected XGBoost, dynamic | **95.91%** | 510 | 26.31 | $7,256.50 |
| 5 days | Seasonal, 20% buffer | 86.22% | 1,717 | 14.25 | $7,884.64 |
| 5 days | Corrected XGBoost, dynamic | **94.00%** | 747 | 29.49 | $7,961.50 |

The batch uses corrected XGBoost and dynamic safety stock to address the CA_2 underforecast and vary the buffer with uncertainty. In the simulation, raw XGBoost with dynamic stock was the lowest-cost option that reached 95% at two days. Adding correction filled five more units at a higher cost. At five days, no tested policy reached 95%. These outcomes depend on the demand proxy, initial stock, lead times, and illustrative costs. The simulator replays a common sales history under every policy. [Bias correction and dynamic stock](notebooks/10_bias_correction_dynamic_stock.ipynb)

## From notebook to running service

| Decision | What we built and why |
| --- | --- |
| Keep experiments readable and extract shared logic after validating it. | The notebooks show the steps in reviewable pandas cells. `forecast.py` holds cutoff-safe features and bias calibration. `inventory.py` holds safety stock, replenishment, and the daily inventory simulator. The batch job and experiments share the policy calculations. |
| Use small, hand-checkable tests. | The 17 unit tests check leakage, calibration boundaries, receipt timing, open orders, lost sales, and API batch selection and freshness. The fixtures make these cases easy to verify without downloading M5. |
| Reuse MLflow tracking and registry from the loan-default stack. | `track_model.py` logs parameters, dates, backtest metrics, baseline performance, and the XGBoost artifact under `Retail_Demand_Forecasting`. It registers `Retail_Demand_XGBoost_14Day` and verifies the registered version reproduces predictions. `prepare_batch_calibration.py` attaches bias history and safety-stock multipliers to that version’s run so inference has the matching calibration. |
| Separate batch inference from API serving. | `batch_forecast.py` loads a specific model version and generates seven daily forecasts and a weekly reorder CSV at a completed weekly cutoff. Inference reuses the registered model. Demo mode uses recent sales as stock and assumes zero open orders. Snapshot mode takes on-hand and outstanding units for all 200 pairs. A local sample `stock.csv` with outstanding orders exercises this path. The batch publishes the weekly CSV atomically so the API can keep reading during a batch run. |
| Serve precomputed decisions through FastAPI. | `GET /forecast` looks up a SKU and store in the latest batch and returns forecast units, suggested reorder, and timing. `GET /health` reports whether the batch is readable and identifies its cutoff. The API selects the latest cutoff, with file modification time breaking ties. It returns 503 for a missing batch and 404 for a pair absent from the latest one. |
| Reuse Docker Desktop and Minikube. | The image contains the API and serving dependencies. It reads the CSVs from a read-only mount, so fresh batch outputs appear without a rebuild. The local Minikube Deployment mounts the same host share, uses batch availability for readiness, and exposes the API through a Kubernetes Service. |
| Reuse the existing Prometheus installation and add a retail Grafana dashboard. | Metrics cover request counts, p95 latency, 4xx and 5xx errors, batch availability, publication age, and cutoff age. Publication age measures when the file was written. Cutoff age shows which sales period it represents, which matters when replaying historical M5 data. |
| Make alert thresholds explicit. | Alert on over 20% forecast errors or p95 above 250 ms sustained for five minutes, with at least ten forecast requests in the measurement window. Alert when publication is over eight days old for ten minutes, or when no readable batch is available for two minutes. Health checks and scrapes stay outside forecast alert traffic. Prometheus rule fixtures cover the alert conditions, and notifications use a local receiver. |
| Exercise the deployment in GitHub Actions. | On pushes and pull requests to `main`, the workflow runs unit tests, builds the API image, starts Minikube, and deploys with a synthetic batch CSV. The smoke test checks health, the mounted forecast and reorder, and an unknown SKU. After GitHub billing was restored, the Minikube setup action returned a 404. Starting Minikube directly from the runner’s installed binary fixed that step. |
| Track source files and small test fixtures in Git. | The repository contains code, notebooks, reports, and synthetic fixtures. Git ignores the M5 dataset, processed Parquet files, generated batch outputs, the local stock snapshot, and local MLflow files. This keeps the repository small and lets CI run from a fresh checkout using the synthetic batch. |

[Forecast module](forecast.py) · [Inventory module](inventory.py) · [Tests](tests/) · [Deployment and monitoring](k8s/) · [CI workflow](.github/workflows/api-ci.yml) · [Successful GitHub Actions run](https://github.com/Bhavyasoni01/e-commerce-demand-forecasting/actions/runs/51950405968)

The current system is a Minikube prototype with a manually run weekly batch and a hosted CI smoke test. The interactive inventory chart is generated from the policy notebook. A scheduled production batch, a production deployment, and a frontend remain future phases.
