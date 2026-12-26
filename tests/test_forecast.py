from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd

from forecast import (
    apply_store_bias_correction,
    build_model_features,
    calibrated_weekly_predictions,
)


class ForecastCutoffTests(TestCase):
    def setUp(self):
        dates = pd.date_range("2024-01-01", periods=42)
        self.origin = dates[34]
        self.sales = pd.DataFrame({
            "store_id": "CA_2",
            "item_id": "SKU",
            "date": dates,
            "units_sold": range(len(dates)),
        })
        self.features = pd.DataFrame({
            "store_id": "CA_2",
            "item_id": "SKU",
            "date": dates[35:],
            "forecast_origin": self.origin,
            "lag_date": dates[28:35],
            "lag_7": range(28, 35),
        })

    def test_lags_and_average_ignore_all_sales_after_origin(self):
        result = build_model_features(self.features, self.sales)
        changed = self.sales.copy()
        changed.loc[changed["date"].gt(self.origin), "units_sold"] = 9999
        pd.testing.assert_frame_equal(result, build_model_features(self.features, changed))
        self.assertEqual(result["recent_avg_7"].tolist(), [31.0] * 7)
        self.assertEqual(result["lag_14"].tolist(), list(range(21, 28)))
        self.assertEqual(result["lag_7"].tolist(), list(range(28, 35)))

    def test_inconsistent_lag_date_and_value_are_rejected(self):
        for column, value in (("lag_date", self.origin + pd.Timedelta(days=1)), ("lag_7", 999)):
            with self.subTest(column=column):
                bad = self.features.copy()
                bad.loc[0, column] = value
                with self.assertRaisesRegex(ValueError, "seven-day lag"):
                    build_model_features(bad, self.sales)

    def test_calibration_fits_only_sales_through_its_cutoff(self):
        history = self.sales.assign(
            forecast_origin=pd.NaT, weekday=0, lag_7=0, recent_avg_7=0, lag_14=0
        )
        history.loc[history["date"].gt(self.origin), "forecast_origin"] = self.origin
        with patch("forecast.fit_tuned_model") as fit:
            fit.return_value.predict.return_value = np.ones(7)
            result = calibrated_weekly_predictions(history, [self.origin])
        trained = fit.call_args.args[0]
        self.assertEqual(trained["date"].max(), self.origin)
        self.assertEqual(len(trained), 35)
        self.assertEqual(result["raw_forecast"].tolist(), [1.0] * 7)


class StoreBiasTests(TestCase):
    def test_current_week_actuals_only_change_later_factors(self):
        origins = pd.date_range("2024-01-07", periods=4, freq="7D")
        rows = [
            {
                "store_id": "CA_2", "item_id": "SKU", "forecast_origin": origin,
                "date": origin + pd.Timedelta(days=day), "units_sold": actual, "raw_forecast": 2,
            }
            for origin, actual in zip(origins, [3, 5, 4, 2], strict=True)
            for day in range(1, 8)
        ]
        predictions = pd.DataFrame(rows)
        unchanged = apply_store_bias_correction(predictions, bias_weeks=2)
        predictions.loc[predictions["forecast_origin"].eq(origins[2]), "units_sold"] = 100
        changed = apply_store_bias_correction(predictions, bias_weeks=2)
        unchanged_factors = unchanged.groupby("forecast_origin")["factor"].first()
        changed_factors = changed.groupby("forecast_origin")["factor"].first()

        self.assertEqual(unchanged_factors.loc[origins[2]], 2.0)
        pd.testing.assert_series_equal(unchanged_factors.iloc[:3], changed_factors.iloc[:3])
        self.assertNotEqual(unchanged_factors.iloc[3], changed_factors.iloc[3])
