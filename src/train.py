"""Train and compare house price models on the California Housing dataset.

Usage:  python src/train.py
Outputs: models/model.joblib, reports/metrics.json, reports/*.png
"""
import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import CATEGORICAL, NUMERIC, TARGET, build_preprocessor, load_data  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SEED = 42


def make_models():
    return {
        "Ridge regression (baseline)": Ridge(alpha=1.0),
        "Random forest": RandomForestRegressor(n_estimators=150, min_samples_leaf=2, n_jobs=-1, random_state=SEED),
        "Gradient boosting": HistGradientBoostingRegressor(max_iter=500, learning_rate=0.08, random_state=SEED),
    }


PRESET_AREAS = {
    "San Francisco Bay": dict(lat=(37.70, 37.85), lon=(-122.52, -122.35)),
    "Los Angeles": dict(lat=(33.95, 34.15), lon=(-118.45, -118.15)),
    "San Diego coast": dict(lat=(32.70, 32.95), lon=(-117.30, -117.10)),
    "Sacramento": dict(lat=(38.45, 38.70), lon=(-121.60, -121.30)),
    "Fresno (Central Valley)": dict(lat=(36.65, 36.90), lon=(-119.90, -119.65)),
}


def write_app_stats(df: pd.DataFrame) -> None:
    """Small JSON file the web app uses: presets, price distribution and map points."""
    presets = []
    for name, box in PRESET_AREAS.items():
        area = df[df.latitude.between(*box["lat"]) & df.longitude.between(*box["lon"])]
        row = area[NUMERIC].median().round(2).to_dict()
        row["ocean_proximity"] = area["ocean_proximity"].mode()[0]
        presets.append({"name": name, "blocks": int(len(area)),
                        "median_value": float(area[TARGET].median()), "input": row})
    sample = df.sample(2500, random_state=SEED)
    stats = {
        "price_quantiles": [float(q) for q in np.quantile(df[TARGET], np.linspace(0, 1, 101))],
        "presets": presets,
        "map_points": [[round(r[0], 3), round(r[1], 3), int(r[2]), r[3]]
                       for r in sample[["longitude", "latitude", TARGET, "ocean_proximity"]].itertuples(index=False, name=None)],
        "price_cap": 500001,
    }
    (ROOT / "models" / "stats.json").write_text(json.dumps(stats))


def main():
    df = load_data(ROOT / "data" / "housing.csv")
    X, y = df[NUMERIC + CATEGORICAL], df[TARGET]

    # Stratify on income bands so train and test share the same income mix.
    income_band = pd.cut(df["median_income"], [0, 1.5, 3, 4.5, 6, np.inf], labels=False)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=income_band, random_state=SEED)

    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    results = {}
    for name, model in make_models().items():
        pipe = Pipeline([("prep", build_preprocessor()), ("model", model)])
        rmse = -cross_val_score(pipe, X_train, y_train, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=1)
        results[name] = {"cv_rmse_mean": float(rmse.mean()), "cv_rmse_std": float(rmse.std())}
        print(f"{name:30s} CV RMSE ${rmse.mean():,.0f} ± {rmse.std():,.0f}")

    best_name = min(results, key=lambda n: results[n]["cv_rmse_mean"])
    best = Pipeline([("prep", build_preprocessor()), ("model", make_models()[best_name])])
    best.fit(X_train, y_train)
    pred = best.predict(X_test)

    test = {
        "rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
        "mae": float(mean_absolute_error(y_test, pred)),
        "r2": float(r2_score(y_test, pred)),
        # 80% of held-out predictions were within this many dollars of the true value.
        "abs_error_p80": float(np.quantile(np.abs(y_test - pred), 0.8)),
    }
    baseline_rmse = float(np.sqrt(mean_squared_error(y_test, np.full_like(y_test, y_train.mean(), dtype=float))))
    print(f"\nBest: {best_name}  test RMSE ${test['rmse']:,.0f}  MAE ${test['mae']:,.0f}  R² {test['r2']:.3f}")
    print(f"Predict-the-mean baseline RMSE ${baseline_rmse:,.0f}")

    imp = permutation_importance(best, X_test, y_test, n_repeats=5, random_state=SEED,
                                 scoring="neg_root_mean_squared_error")
    importance = sorted(zip(X_test.columns, imp.importances_mean), key=lambda t: -t[1])

    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "reports").mkdir(exist_ok=True)
    joblib.dump(best, ROOT / "models" / "model.joblib", compress=3)
    metrics = {
        "dataset": "California Housing (1990 US census), 20,640 block groups",
        "split": "80/20 train/test, stratified by income band, seed 42",
        "cross_validation": results,
        "best_model": best_name,
        "test": test,
        "mean_baseline_test_rmse": baseline_rmse,
        "permutation_importance_rmse_increase": {k: float(v) for k, v in importance},
    }
    (ROOT / "reports" / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (ROOT / "models" / "metrics.json").write_text(json.dumps(metrics, indent=2))
    write_app_stats(df)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_test, pred, s=4, alpha=0.3, color="#2E5C8A")
    lim = [0, 520000]
    ax.plot(lim, lim, color="#C0392B", lw=1)
    ax.set(xlim=lim, ylim=lim, xlabel="Actual value ($)", ylabel="Predicted value ($)",
           title=f"{best_name}: predicted vs actual (test set)")
    fig.tight_layout()
    fig.savefig(ROOT / "reports" / "predicted_vs_actual.png", dpi=120)

    fig, ax = plt.subplots(figsize=(7, 4))
    names, vals = zip(*importance)
    ax.barh(names[::-1], vals[::-1], color="#2E5C8A")
    ax.set(xlabel="Increase in test RMSE when shuffled ($)", title="Permutation feature importance")
    fig.tight_layout()
    fig.savefig(ROOT / "reports" / "feature_importance.png", dpi=120)


if __name__ == "__main__":
    main()
