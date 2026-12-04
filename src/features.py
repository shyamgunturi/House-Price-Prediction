"""Feature engineering and preprocessing shared by training and the API."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "median_house_value"
NUMERIC = [
    "longitude", "latitude", "housing_median_age", "total_rooms",
    "total_bedrooms", "population", "households", "median_income",
]
CATEGORICAL = ["ocean_proximity"]
ENGINEERED = ["rooms_per_household", "bedrooms_per_room", "population_per_household"]
OCEAN_VALUES = ["<1H OCEAN", "INLAND", "ISLAND", "NEAR BAY", "NEAR OCEAN"]


class RatioFeatures(BaseEstimator, TransformerMixin):
    """Adds per-household ratios, which carry more signal than raw block totals."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        X["rooms_per_household"] = X["total_rooms"] / X["households"]
        X["bedrooms_per_room"] = X["total_bedrooms"] / X["total_rooms"]
        X["population_per_household"] = X["population"] / X["households"]
        return X.replace([np.inf, -np.inf], np.nan)


def build_preprocessor() -> Pipeline:
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    columns = ColumnTransformer([
        ("num", numeric, NUMERIC + ENGINEERED),
        ("cat", OneHotEncoder(categories=[OCEAN_VALUES], handle_unknown="ignore"), CATEGORICAL),
    ])
    return Pipeline([("ratios", RatioFeatures()), ("columns", columns)])


def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path)
