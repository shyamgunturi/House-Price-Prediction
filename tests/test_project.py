import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from app import app  # noqa: E402
from features import build_preprocessor, load_data, NUMERIC, CATEGORICAL  # noqa: E402

VALID = {
    "longitude": -118.25, "latitude": 34.05, "housing_median_age": 28,
    "total_rooms": 2100, "total_bedrooms": 430, "population": 1150,
    "households": 400, "median_income": 3.5, "ocean_proximity": "<1H OCEAN",
}


@pytest.fixture
def client():
    app.config["TESTING"] = True
    return app.test_client()


def test_preprocessor_handles_missing_bedrooms():
    df = load_data(ROOT / "data" / "housing.csv").head(200)
    df.loc[0, "total_bedrooms"] = None
    out = build_preprocessor().fit_transform(df[NUMERIC + CATEGORICAL])
    assert out.shape[0] == 200
    assert not (out != out).any()  # no NaNs left


def test_model_beats_baseline_by_wide_margin():
    metrics = json.loads((ROOT / "reports" / "metrics.json").read_text())
    assert metrics["test"]["r2"] > 0.75
    assert metrics["test"]["rmse"] < 0.5 * metrics["mean_baseline_test_rmse"]


def test_predict_returns_plausible_price(client):
    res = client.post("/predict", json=VALID)
    assert res.status_code == 200
    price = res.get_json()["predicted_median_house_value"]
    assert 15_000 < price < 600_000


def test_higher_income_predicts_higher_price(client):
    low = client.post("/predict", json={**VALID, "median_income": 2.0}).get_json()
    high = client.post("/predict", json={**VALID, "median_income": 9.0}).get_json()
    assert high["predicted_median_house_value"] > low["predicted_median_house_value"]


@pytest.mark.parametrize("bad", [
    {**VALID, "median_income": "lots"},
    {**VALID, "latitude": 60},
    {**VALID, "ocean_proximity": "BEACH"},
    {**VALID, "total_bedrooms": 5000, "total_rooms": 100},
])
def test_rejects_invalid_input(client, bad):
    res = client.post("/predict", json=bad)
    assert res.status_code == 400
    assert "error" in res.get_json()


def test_rejects_non_json(client):
    assert client.post("/predict", data="hello").status_code == 400


def test_predict_returns_range_and_percentile(client):
    data = client.post("/predict", json=VALID).get_json()
    lo, hi = data["range"]
    assert lo < data["predicted_median_house_value"] < hi
    assert 0 <= data["percentile"] <= 100


def test_sensitivity_income_raises_price(client):
    data = client.post("/api/sensitivity", json={"feature": "median_income", "input": VALID, "points": 10}).get_json()
    assert len(data["values"]) == len(data["prices"]) == 10
    assert data["prices"][-1] > data["prices"][0]


def test_sensitivity_rejects_unknown_feature(client):
    res = client.post("/api/sensitivity", json={"feature": "colour", "input": VALID})
    assert res.status_code == 400


def test_stats_and_metrics_endpoints(client):
    stats = client.get("/api/stats").get_json()
    assert len(stats["presets"]) == 5 and len(stats["map_points"]) == 2500
    assert len(stats["price_quantiles"]) == 101
    metrics = client.get("/api/metrics").get_json()
    assert metrics["best_model"] == "Gradient boosting"


def test_2090_page_and_assets_are_served(client):
    page = client.get("/2090")
    assert page.status_code == 200 and b"Estimata 2090" in page.data
    for name in ["app.js", "style.css"]:
        assert client.get(f"/2090/{name}").status_code == 200
    assert client.get("/2090/secret.py").status_code == 404
