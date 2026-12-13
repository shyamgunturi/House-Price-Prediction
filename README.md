# Estimata: AI House Price Explorer

An end-to-end machine learning project: it trains and compares regression models on the **California Housing** dataset (20,640 census block groups), picks the best one using cross-validation, and serves it through a **Flask REST API** with a simple web front end. The model, input validation and API are covered by automated tests that run on every push (GitHub Actions).

> **Version 2 (December 2026).** The first version (2024) trained on four hand-typed example rows. I rebuilt it on a real dataset, with proper validation, model comparison, tests and CI.

![Estimata dashboard](docs/screenshot.png)

## Estimata 2090 (preview)

**[house-price-prediction-ten-omega.vercel.app/2090](https://house-price-prediction-ten-omega.vercel.app/2090)**: the same model and API, explored as a 3D price field. All 2,500 real census areas stand as pillars whose height and colour are their real median value. Click any pillar, or teleport to a city, to drop a probe there; the beam rises to the model's live estimate while the 80% range, percentile, what-if curve and model diagnostics update beside it. Built with Three.js (instanced rendering), no build step, with a reduced-motion mode and a mobile layout. A test checks that the page and only its own assets are served.

## App features

- **Live estimates:** drag any slider and the price updates instantly, with an 80% range measured from real test errors (8 in 10 held-out predictions were within ±$45k)
- **Interactive California map:** 2,500 real census areas coloured by value; click anywhere to move the property (it snaps to the nearest real area, so location and ocean proximity stay realistic)
- **What-if analysis:** a chart showing how the estimate changes as income, house age, rooms per household or location varies, with everything else held fixed
- **Percentile gauge:** where the estimate sits among all California census areas
- **Presets** built from the real medians of San Francisco Bay, Los Angeles, San Diego, Sacramento and Fresno
- **Model dashboard:** test metrics, permutation feature importance and the cross-validation comparison, served live from the API
- **Saved scenarios** stored in the browser, so you can compare neighbourhoods
- **Price-cap warning** when a prediction gets close to the dataset's $500k ceiling

API: `POST /predict`, `POST /api/sensitivity`, `GET /api/metrics`, `GET /api/stats`. All inputs are validated and covered by tests.

## Results

Held-out test set (20%, never seen during training or model selection):

| Model | 5-fold CV RMSE | Notes |
|---|---|---|
| Predict-the-mean baseline | — | test RMSE **$114,165** |
| Ridge regression | $68,533 ± 1,167 | linear baseline |
| Random forest | $50,568 ± 1,000 | |
| **Gradient boosting** (selected) | **$46,042 ± 959** | |

**Selected model on the test set: RMSE $44,253 · MAE $29,966 · R² 0.85**, which is 61% lower error than predicting the average.

![Predicted vs actual](reports/predicted_vs_actual.png)

**What drives the price** (permutation importance, i.e. how much the test error rises when a feature is shuffled): location (latitude/longitude) and median income matter most, followed by block size and ocean proximity.

![Feature importance](reports/feature_importance.png)

## How it works

1. **Data split:** 80/20 train/test, **stratified by income band** so both sets have the same mix of rich and poor areas.
2. **Features:** `src/features.py` adds per-household ratios (rooms per household, bedrooms per room, people per household), fills missing `total_bedrooms` with the median, scales numbers and one-hot encodes `ocean_proximity`. All of this sits inside one scikit-learn `Pipeline`, so training and the API use exactly the same steps and nothing leaks from the test set.
3. **Model selection:** three models compared with 5-fold cross-validation on the training set only; the best is refit and evaluated once on the test set.
4. **Serving:** `app.py` loads the saved pipeline and exposes `POST /predict`. It validates every input (type, realistic range, bedrooms ≤ rooms) and returns clear 400 errors for bad requests.

## Known limitations

- **Prices are capped at $500,001** in the source data (the vertical line on the right of the chart). The model can't predict above the cap, and errors are largest for the most expensive areas. A next step would be to drop or separately model the capped rows.
- The data comes from the **1990 US census**, so the values are useful for learning and comparing methods, not for pricing houses today.

## Live demo

**[house-price-prediction-ten-omega.vercel.app](https://house-price-prediction-ten-omega.vercel.app)**: the Flask API runs as a Vercel serverless Python function (`api/index.py`, `vercel.json`).

## Run it

```bash
pip install -r requirements-dev.txt
python src/train.py        # trains models, writes models/model.joblib and reports/
python app.py              # open http://127.0.0.1:5000
python -m pytest -q        # 13 tests
```

Example request:

```bash
curl -X POST http://127.0.0.1:5000/predict -H "Content-Type: application/json" -d '{
  "longitude": -118.25, "latitude": 34.05, "housing_median_age": 28,
  "total_rooms": 2100, "total_bedrooms": 430, "population": 1150,
  "households": 400, "median_income": 3.5, "ocean_proximity": "<1H OCEAN"}'
```

## Project structure

```
data/housing.csv          dataset
src/features.py           feature engineering + preprocessing pipeline
src/train.py              model comparison, evaluation, plots, saves model
app.py                    Flask API + serves the web page
index.html, script.js     front end
tests/test_project.py     model quality, preprocessing and API tests
.github/workflows/ci.yml  runs training + tests on every push
```

## Tech

Python, pandas, NumPy, scikit-learn, Matplotlib, Flask, pytest, GitHub Actions.

## Data source

California Housing dataset, derived from the 1990 U.S. census (Pace & Barry, 1997, via StatLib). The CSV with the `ocean_proximity` column is the version distributed with Aurélien Géron's *Hands-On Machine Learning* ([ageron/handson-ml2](https://github.com/ageron/handson-ml2)).
