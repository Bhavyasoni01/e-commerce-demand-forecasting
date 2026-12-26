from unittest import TestCase

import numpy as np
import pandas as pd

from inventory import estimate_safety_stock, simulate_inventory


class SafetyStockTests(TestCase):
    def setUp(self):
        self.origin = pd.Timestamp("2024-01-01")
        self.sales = pd.DataFrame({
            "store_id": "CA_2", "item_id": "SKU",
            "date": pd.date_range(self.origin + pd.Timedelta(days=1), periods=14),
            "units_sold": 2,
        })
        self.forecast = self.sales.iloc[:7][["store_id", "item_id", "date"]].assign(
            forecast_origin=self.origin, raw_forecast=1.0, corrected_forecast=2.0
        )

    def test_safety_stock_uses_each_full_protection_period(self):
        cutoff = self.origin + pd.Timedelta(days=12)
        result = estimate_safety_stock(self.forecast, self.sales, cutoff, [2, 5])
        raw = result.loc[result["forecast"].eq("raw_forecast"), "uncertainty_multiplier"]
        corrected = result.loc[result["forecast"].eq("corrected_forecast"), "uncertainty_multiplier"]
        np.testing.assert_allclose(raw, [np.sqrt(9), np.sqrt(12)])
        np.testing.assert_allclose(corrected, [0, 0])

        changed = self.sales.copy()
        changed.loc[changed["date"].gt(cutoff), "units_sold"] = 999
        pd.testing.assert_frame_equal(result, estimate_safety_stock(self.forecast, changed, cutoff, [2, 5]))

    def test_future_or_incomplete_protection_period_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "beyond the training cutoff"):
            estimate_safety_stock(self.forecast, self.sales, self.origin + pd.Timedelta(days=9), [5])
        with self.assertRaisesRegex(ValueError, "complete protection-period actuals"):
            estimate_safety_stock(self.forecast, self.sales.drop(index=5), self.sales["date"].max(), [2])


class ReplenishmentTests(TestCase):
    def setUp(self):
        self.dates = pd.date_range("2024-01-08", periods=14)
        sku = pd.MultiIndex.from_tuples([("CA_2", "SKU")], names=["store_id", "item_id"])
        self.starting_stock = pd.Series([0], index=sku)
        self.demand = pd.DataFrame(1, index=self.dates, columns=sku)
        origins = [self.dates[0] - pd.Timedelta(days=1), self.dates[6]]
        forecasts_index = pd.MultiIndex.from_tuples(
            [(origin, "CA_2", "SKU") for origin in origins],
            names=["forecast_origin", "store_id", "item_id"],
        )
        self.forecasts = pd.Series([7, 7], index=forecasts_index)

    def test_receipts_arrive_before_sales_on_the_due_date(self):
        for lead in (2, 5):
            with self.subTest(lead=lead):
                result = simulate_inventory(
                    self.demand, self.forecasts, self.starting_stock, lead, buffer_rate=0
                )
                self.assertEqual(result.loc[0, "ordered"], 7 + lead)
                self.assertEqual(result.loc[:lead - 1, "received"].sum(), 0)
                self.assertEqual(result.loc[lead, "received"], 7 + lead)
                self.assertEqual(result.loc[lead, "filled"], 1)
                self.assertEqual(result.loc[:lead, "unmet"].tolist(), [1] * lead + [0])

    def test_outstanding_orders_prevent_duplicate_replenishment(self):
        result = simulate_inventory(
            self.demand, self.forecasts, self.starting_stock, 8, buffer_rate=0
        )
        self.assertEqual(result.loc[0, "ordered"], 15)
        self.assertEqual(result.loc[7, "ordered"], 0)
        self.assertEqual(result.loc[7, "on_order"], 15)
        self.assertEqual(result.loc[8, "received"], 15)

    def test_zero_stock_without_demand_is_not_a_stockout_and_lost_sales_do_not_carry(self):
        demand = self.demand.copy()
        demand.iloc[0, 0] = 0
        demand.iloc[1, 0] = 4
        result = simulate_inventory(demand, self.forecasts, self.starting_stock, 2, buffer_rate=0)
        self.assertEqual(result.loc[:2, "unmet"].tolist(), [0, 4, 0])
        self.assertEqual(result.loc[2, "filled"], 1)
        self.assertEqual(result.loc[2, "closing_stock"], 8)
        self.assertTrue(result["demand"].eq(result["filled"] + result["unmet"]).all())
        self.assertTrue(result["closing_stock"].eq(
            result["opening_stock"] + result["received"] - result["filled"]
        ).all())

    def test_dynamic_buffer_changes_with_weekly_forecast_not_future_demand(self):
        forecasts = self.forecasts.copy()
        forecasts.iloc[1] = 28
        uncertainty = self.starting_stock + 2
        original = simulate_inventory(
            self.demand, forecasts, self.starting_stock, 2, uncertainty=uncertainty
        )
        stressed = simulate_inventory(
            self.demand * 100, forecasts, self.starting_stock, 2, uncertainty=uncertainty
        )
        self.assertEqual(original.loc[0, "ordered"], 15)
        self.assertEqual(original.loc[0, "ordered"], stressed.loc[0, "ordered"])
        self.assertEqual(original.loc[[0, 7], "safety_stock"].tolist(), [6.0, 12.0])

    def test_order_due_after_horizon_remains_in_transit(self):
        result = simulate_inventory(
            self.demand.iloc[:2], self.forecasts.iloc[:1], self.starting_stock, 5, buffer_rate=0
        )
        self.assertEqual(result["received"].sum(), 0)
        self.assertEqual(result["on_order"].iloc[-1], 12)
