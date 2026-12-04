"""Flask API serving the trained house price model.

Run:  python src/train.py   (once, creates models/model.joblib)
      python app.py         then open http://127.0.0.1:5000
"""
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


@app.post("/predict")
def predict():
    row, error = validate(request.get_json(silent=True))
    if error:
        return jsonify({"error": error}), 400
    frame = pd.DataFrame([row])[NUMERIC + CATEGORICAL]
    price = float(get_model().predict(frame)[0])
    return jsonify({"predicted_median_house_value": round(max(price, 0))})


@app.get("/health")
def health():
    return jsonify({"status": "ok"})


@app.get("/")
def index():
    return send_from_directory(ROOT, "index.html")


@app.get("/<path:name>")
def static_files(name):
    if name in {"styles.css", "script.js"}:
        return send_from_directory(ROOT, name)
    return jsonify({"error": "not found"}), 404


if __name__ == "__main__":
    app.run(debug=False)
