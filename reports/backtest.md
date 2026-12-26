# Seasonal naïve backtest

Input file **sales_train_evaluation.csv**

Subset **100 FOODS SKUs** across **2 stores**

Forecast period **d_1914 to d_1941** across **4 weekly windows**

Each forecast repeats the seven daily sales values available at the forecast origin. Metrics compare the seven-day totals for each SKU and store.

| Group | SKU–store weeks | MAE (units) | WAPE | Bias |
| --- | ---: | ---: | ---: | ---: |
| Overall | 800 | 6.70 | 43.0% | -3.3% |
| Week after d_1913 | 200 | 7.23 | 49.0% | -3.5% |
| Week after d_1920 | 200 | 6.30 | 39.1% | -8.5% |
| Week after d_1927 | 200 | 6.05 | 40.0% | +6.7% |
| Week after d_1934 | 200 | 7.22 | 44.3% | -7.3% |
| CA_1 | 400 | 6.51 | 53.0% | -2.0% |
| CA_2 | 400 | 6.89 | 36.5% | -4.2% |
