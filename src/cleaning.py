import pandas as pd
import numpy as np

MISSING_COLS = [
    "distance_km",
    "prep_time_min",
    "rider_load",
    "weather"
]

NUMERIC_COLS = [
    "distance_km",
    "prep_time_min",
    "rider_load"
]

CITIES = {
    "Bengaluru",
    "Mumbai",
    "Delhi",
    "Hyderabad",
    "Pune"
}


def log_stage(log, stage, df):
    log.append({
        "Stage": stage,
        "Rows": len(df),
        "Missing cells": int(
            df[MISSING_COLS].isna().sum().sum()
        )
    })


def clean_orders(df):
    df = df.copy()
    log = []

    log_stage(log, "Raw data", df)

    # Step 1: Remove exact duplicate rows
    df = df.drop_duplicates(keep="first").copy()

    log_stage(log, "Step 1: Remove duplicates", df)

    # Step 2: Standardise strings
    string_cols = df.select_dtypes(
        include=["object", "string"]
    ).columns

    for col in string_cols:
        df[col] = df[col].str.strip()

    df["city"] = df["city"].str.title()

    df["city"] = df["city"].replace(
        {"Bangalore": "Bengaluru"}
    )

    df["weather"] = df["weather"].replace(
        "NA", np.nan
    )

    log_stage(log, "Step 2: Standardise strings", df)

    # Step 3: Correct data types
    df["order_value_inr"] = (
        df["order_value_inr"]
        .astype(str)
        .str.replace("INR", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
        .astype(float)
    )

    timestamps = df["order_ts"].astype(str)

    year_first = timestamps.str.match(
        r"^\d{4}-\d{2}-\d{2}"
    )

    parsed = pd.Series(
        pd.NaT,
        index=df.index,
        dtype="datetime64[ns]"
    )

    parsed.loc[year_first] = pd.to_datetime(
        timestamps.loc[year_first],
        format="%Y-%m-%d %H:%M",
        errors="raise"
    )

    parsed.loc[~year_first] = pd.to_datetime(
        timestamps.loc[~year_first],
        format="%d/%m/%Y %H:%M",
        errors="raise"
    )

    df["order_ts"] = parsed

    log_stage(log, "Step 3: Correct types", df)

    # Step 4: Remove impossible values
    df = df.loc[
        (df["items"] != 0) &
        ~(df["distance_km"] < 0)
    ].copy()

    log_stage(
        log,
        "Step 4: Remove impossible values",
        df
    )

    # Validate cleaned data
    validate_orders(df)

    df = df.reset_index(drop=True)
    df.attrs["cleaning_log"] = log

    return df


def validate_orders(df):

    assert not df.duplicated().any(), \
        "Duplicate rows found"

    assert set(df["city"].unique()) == CITIES, \
        "Unexpected city values"

    assert (df["items"] >= 1).all(), \
        "Invalid item count"

    assert (
        df["distance_km"].dropna() > 0
    ).all(), "Invalid delivery distance"

    assert df["order_ts"].notna().all(), \
        "Missing timestamps"

    assert df["order_ts"].between(
        pd.Timestamp("2026-01-01 00:00"),
        pd.Timestamp("2026-04-30 23:59")
    ).all(), "Timestamp outside allowed range"

    assert pd.api.types.is_numeric_dtype(
        df["order_value_inr"]
    ), "Order value is not numeric"



def flag_outliers(train, test):

    train = train.copy()
    test = test.copy()

    # Calculate IQR fences using training data only
    q1 = train["order_value_inr"].quantile(0.25)
    q3 = train["order_value_inr"].quantile(0.75)

    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    # Apply identical fences to both datasets
    for df in [train, test]:

        df["is_value_outlier"] = (
            (df["order_value_inr"] < lower) |
            (df["order_value_inr"] > upper)
        ).astype(int)

    return train, test


def impute_train_test(train, test):

    train = train.copy()
    test = test.copy()

    # Learn replacement values from training only
    medians = train[NUMERIC_COLS].median()

    weather_mode = train["weather"].mode().iloc[0]

    # Apply training values to both datasets
    for df in [train, test]:

        df[NUMERIC_COLS] = (
            df[NUMERIC_COLS].fillna(medians)
        )

        df["weather"] = (
            df["weather"].fillna(weather_mode)
        )

        assert df.isna().sum().sum() == 0, \
            "Missing values remain after imputation"

    return train, test