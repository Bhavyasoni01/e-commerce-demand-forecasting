"""Check the API through a port-forward to its Kubernetes Service."""

import argparse
import json
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_url", help="HTTP address of the forwarded Service")
    base_url = parser.parse_args().base_url.rstrip("/")

    deadline = monotonic() + 30
    while True:
        try:
            with urlopen(f"{base_url}/health", timeout=3) as response:
                health = json.load(response)
            break
        except URLError:
            if monotonic() >= deadline:
                raise
            sleep(1)

    assert health == {
        "status": "healthy", "forecast_origin": "2025-01-05", "sku_store_pairs": 1,
    }, health

    query = urlencode({"store_id": "CI_STORE", "item_id": "CI_SKU"})
    with urlopen(f"{base_url}/forecast?{query}", timeout=5) as response:
        forecast = json.load(response)

    expected = {
        "store_id": "CI_STORE", "item_id": "CI_SKU",
        "forecast_7": 21.0, "reorder_units": 20, "on_order": 2,
        "expected_arrival": "2025-01-08", "stock_source": "demo",
    }
    assert {field: forecast[field] for field in expected} == expected, forecast

    query = urlencode({"store_id": "CI_STORE", "item_id": "UNKNOWN"})
    try:
        urlopen(f"{base_url}/forecast?{query}", timeout=5).close()
    except HTTPError as error:
        assert error.code == 404, error.code
    else:
        raise AssertionError("An unknown SKU should return HTTP 404.")

    print("Minikube smoke test passed: health, mounted-batch forecast, reorder, and unknown SKU.")


if __name__ == "__main__":
    main()
