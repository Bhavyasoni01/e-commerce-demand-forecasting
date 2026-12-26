import csv
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from fastapi import HTTPException

from app import forecast, health, metrics


class BatchApiTests(TestCase):
    def setUp(self):
        folder = self.enterContext(TemporaryDirectory())
        self.batch_dir = Path(folder)
        self.enterContext(patch("app.BATCH_DIR", self.batch_dir))

    def write_batch(self, name, origin, reorder=3, modified=1, item_id="SKU"):
        path = self.batch_dir / name / "weekly_reorders.csv"
        path.parent.mkdir()
        row = {
            "store_id": "CA_2", "item_id": item_id, "forecast_origin": origin,
            "order_date": "2016-05-23", "expected_arrival": "2016-05-25" if reorder else "",
            "model_version": 1, "stock_source": "snapshot", "lead_days": 2,
            "forecast_7": 10.5, "raw_forecast_7": 10.0, "bias_factor": 1.05,
            "on_hand": 8, "on_order": 2, "safety_stock": 1.5, "stock_target": 13,
            "inventory_position": 10, "reorder_units": reorder,
        }
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)
        os.utime(path, (modified, modified))

    def test_latest_cutoff_wins_even_if_an_older_week_was_written_later(self):
        self.write_batch("current", "2016-05-22", reorder=3, modified=1)
        self.write_batch("older-replay", "2016-05-15", reorder=4, modified=2)
        self.assertEqual(forecast("CA_2", "SKU").reorder_units, 3)

    def test_newest_write_breaks_cutoff_tie_and_zero_order_has_no_arrival(self):
        self.write_batch("first", "2016-05-22", modified=1)
        self.assertEqual(forecast("CA_2", "SKU").reorder_units, 3)
        self.write_batch("second", "2016-05-22", reorder=0, modified=2)
        result = forecast("CA_2", "SKU")
        self.assertEqual(result.reorder_units, 0)
        self.assertIsNone(result.expected_arrival)

    def test_missing_pair_in_latest_batch_returns_404_without_falling_back(self):
        self.write_batch("older", "2016-05-15", item_id="SKU")
        self.write_batch("recent", "2016-05-22", item_id="DIFFERENT")
        with self.assertRaises(HTTPException) as error:
            forecast("CA_2", "SKU")
        self.assertEqual(error.exception.status_code, 404)

    def test_missing_batch_returns_503(self):
        with self.assertRaises(HTTPException) as error:
            health()
        self.assertEqual(error.exception.status_code, 503)

    def test_metrics_report_publication_time_and_cutoff_separately(self):
        self.write_batch("current", "2016-05-22", modified=123)
        body = metrics().body.decode()
        self.assertIn("retail_batch_available 1.0", body)
        self.assertIn("retail_batch_published_timestamp_seconds 123.0", body)
        self.assertIn("retail_batch_forecast_cutoff_timestamp_seconds 1.4638752e+09", body)

    def test_metrics_clear_timestamps_when_batch_disappears(self):
        self.write_batch("current", "2016-05-22", modified=123)
        metrics()
        (self.batch_dir / "current" / "weekly_reorders.csv").unlink()
        body = metrics().body.decode()
        self.assertIn("retail_batch_available 0.0", body)
        self.assertIn("retail_batch_published_timestamp_seconds NaN", body)
        self.assertIn("retail_batch_forecast_cutoff_timestamp_seconds NaN", body)
