from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (
    FunctionTransformer,
    StandardScaler,
    OneHotEncoder
)
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


ROOT = Path(__file__).resolve().parents[1]

NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
    "rating",
    "avg_prep_min",
    "price_tier",
    "hour",
    "is_peak_hour",
    "hour_sin",
    "hour_cos",
    "restaurant_frequency",
    "distance_rain"
]

CATEGORICAL_FEATURES = [
    "city",
    "weather",
    "payment_mode",
    "cuisine",
    "distance_band"
]


def build_features(df, freq_counts):

    df = df.copy()

    restaurants = pd.read_csv(
        ROOT / "data/restaurants.csv"
    )

    df = df.merge(
        restaurants,
        on="restaurant_id",
        how="left",
        validate="many_to_one"
    )

    # Extract order hour
    timestamp = pd.to_datetime(
        df["order_ts"],
        errors="raise"
    )

    df["hour"] = timestamp.dt.hour

    # Peak hours: 7 PM to 9 PM
    df["is_peak_hour"] = (
        df["hour"].between(19, 21)
    ).astype(int)

    # Cyclical encoding
    df["hour_sin"] = np.sin(
        2 * np.pi * df["hour"] / 24
    )

    df["hour_cos"] = np.cos(
        2 * np.pi * df["hour"] / 24
    )

    # Training-only frequency encoding
    df["restaurant_frequency"] = (
        df["restaurant_id"]
        .map(freq_counts)
        .fillna(0)
    )

    # Interaction feature
    rain_indicator = (
        df["weather"].isin(
            ["rain", "heavy_rain"]
        )
    ).astype(int)

    df["distance_rain"] = (
        df["distance_km"] * rain_indicator
    )

    # Binned distance feature
    df["distance_band"] = pd.cut(
        df["distance_km"],
        bins=[0, 3, 7, np.inf],
        labels=["short", "medium", "long"]
    ).astype(object)

    return df[
        NUMERIC_FEATURES +
        CATEGORICAL_FEATURES
    ]


def make_preprocessor(linear=True):

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(
            strategy="median"
        )),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(
            strategy="most_frequent"
        )),
        ("encoder", OneHotEncoder(
            drop="first" if linear else None,
            handle_unknown="ignore",
            sparse_output=False
        ))
    ])

    return ColumnTransformer([
        (
            "num",
            numeric_pipeline,
            NUMERIC_FEATURES
        ),
        (
            "cat",
            categorical_pipeline,
            CATEGORICAL_FEATURES
        )
    ])


def make_pipeline(model, freq_counts,
                  linear=True):

    return Pipeline([
        (
            "features",
            FunctionTransformer(
                build_features,
                kw_args={
                    "freq_counts": freq_counts
                }
            )
        ),
        (
            "preprocessor",
            make_preprocessor(linear)
        ),
        ("model", model)
    ])