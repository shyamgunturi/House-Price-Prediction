"""Flask API serving the trained house price model.

Run:  python src/train.py   (once, creates models/model.joblib)
      python app.py         then open http://127.0.0.1:5000
"""
import bisect
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from features import CATEGORICAL, NUMERIC, OCEAN_VALUES  # noqa: E402

# Valid ranges taken from the training data, so the API rejects nonsense input.
RANGES = {
    "longitude": (-124.5, -114.0), "latitude": (32.5, 42.0),
    "housing_median_age": (1, 52), "total_rooms": (1, 40000),
    "total_bedrooms": (1, 6500), "population": (1, 36000),
    "households": (1, 6100), "median_income": (0.4, 15.0),
}

app = Flask(__name__, static_folder=None)
_model = None


def get_model():
    global _model
    if _model is None:
        _model = joblib.load(ROOT / "models" / "model.joblib")
    return _model


def validate(data):
    if not isinstance(data, dict):
        return None, "Body must be a JSON object."
    row, errors = {}, []
    for field in NUMERIC:
        value = data.get(field)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            errors.append(f"{field} must be a number")
            continue
        lo, hi = RANGES[field]
        if not lo <= value <= hi:
            errors.append(f"{field} must be between {lo} and {hi}")
        row[field] = float(value)
    ocean = data.get("ocean_proximity")
    if ocean not in OCEAN_VALUES:
        errors.append(f"ocean_proximity must be one of {OCEAN_VALUES}")
    row["ocean_proximity"] = ocean
    if not errors and row["total_bedrooms"] > row["total_rooms"]:
        errors.append("total_bedrooms cannot exceed total_rooms")
    return (None, "; ".join(errors)) if errors else (row, None)


_json_cache = {}


def load_json(name):
    if name not in _json_cache:
        _json_cache[name] = json.loads((ROOT / "models" / name).read_text())
    return _json_cache[name]


def predict_rows(rows):
    frame = pd.DataFrame(rows)[NUMERIC + CATEGORICAL]
    return [round(max(float(p), 0)) for p in get_model().predict(frame)]


def percentile(price):
    quantiles = load_json("stats.json")["price_quantiles"]
    return int(bisect.bisect_left(quantiles, price))


@app.post("/predict")
def predict():
    row, error = validate(request.get_json(silent=True))
    if error:
        return jsonify({"error": error}), 400
    price = predict_rows([row])[0]
    test = load_json("metrics.json")["test"]
    band = round(test["abs_error_p80"])
    return jsonify({
        "predicted_median_house_value": price,
        "typical_error": round(test["mae"]),
        "error_band_80": band,
        "range": [max(price - band, 0), price + band],
        "percentile": min(percentile(price), 100),
        "near_price_cap": price > 450_000,
    })


SWEEPABLE = {
    "median_income": (0.5, 15.0), "housing_median_age": (1, 52),
    "latitude": (32.5, 42.0), "longitude": (-124.4, -114.3),
    "rooms_per_household": (2.0, 10.0),
}


@app.post("/api/sensitivity")
def sensitivity():
    """How the prediction changes as one input moves across its realistic range."""
    body = request.get_json(silent=True) or {}
    feature = body.get("feature")
    if feature not in SWEEPABLE:
        return jsonify({"error": f"feature must be one of {sorted(SWEEPABLE)}"}), 400
    row, error = validate(body.get("input"))
    if error:
        return jsonify({"error": error}), 400
    points = min(max(int(body.get("points", 25)), 5), 60)
    lo, hi = SWEEPABLE[feature]
    values = [lo + (hi - lo) * i / (points - 1) for i in range(points)]
    rows = []
    for v in values:
        r = dict(row)
        if feature == "rooms_per_household":
            r["total_rooms"] = v * r["households"]
            r["total_bedrooms"] = min(r["total_bedrooms"], r["total_rooms"])
        else:
            r[feature] = v
        rows.append(r)
    return jsonify({"feature": feature, "values": [round(v, 3) for v in values], "prices": predict_rows(rows)})


@app.get("/api/metrics")
def metrics():
    m = load_json("metrics.json")
    return jsonify({k: m[k] for k in ["dataset", "best_model", "test", "mean_baseline_test_rmse",
                                      "cross_validation", "permutation_importance_rmse_increase"]})


@app.get("/api/stats")
def stats():
    return jsonify(load_json("stats.json"))


@app.after_request
def no_stale_pages(response):
    # Make browsers fetch the latest page and scripts after each deploy.
    if response.mimetype in {"text/html", "text/css", "application/javascript", "text/javascript"}:
        response.headers["Cache-Control"] = "no-cache"
    return response


@app.get("/health")
def health():
    return jsonify({"status": "ok"})


@app.get("/")
def index():
    return send_from_directory(ROOT, "index.html")


@app.get("/2090")
@app.get("/2090/")
def future():
    """Estimata 2090: the same model and API, explored as a 3D price field."""
    return send_from_directory(ROOT / "2090", "index.html")


@app.get("/2090/<name>")
def future_files(name):
    if name in {"app.js", "style.css"}:
        return send_from_directory(ROOT / "2090", name)
    return jsonify({"error": "not found"}), 404


@app.get("/<path:name>")
def static_files(name):
    if name in {"styles.css", "script.js"}:
        return send_from_directory(ROOT, name)
    return jsonify({"error": "not found"}), 404


if __name__ == "__main__":
    app.run(debug=False)
