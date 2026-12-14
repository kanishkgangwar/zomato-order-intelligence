import pandas as pd
import numpy as np


def merge_datasets(train, restaurants, customers):

    # Merge restaurant information
    merged = train.merge(
        restaurants,
        on="restaurant_id",
        how="left",
        indicator="_merge_restaurant",
        validate="many_to_one"
    )

    assert (
        merged["_merge_restaurant"] == "both"
    ).all(), "Unmatched restaurant IDs"

    # Avoid duplicate city columns
    customers = customers.drop(
        columns=["city"],
        errors="ignore"
    )

    # Merge customer information
    merged = merged.merge(
        customers,
        on="customer_id",
        how="left",
        indicator="_merge_customer",
        validate="many_to_one"
    )

    assert (
        merged["_merge_customer"] == "both"
    ).all(), "Unmatched customer IDs"

    assert len(merged) == len(train)

    return merged


def pandas_aggregation(merged):

    # Group by city and weather
    summary = merged.groupby(
        ["city", "weather"]
    ).agg(
        mean_delivery_time=("delivery_time_min", "mean"),
        order_count=("order_id", "count"),
        cancellation_rate=("cancelled", "mean")
    ).reset_index()

    summary["cancellation_rate"] *= 100

    # Percentage of deliveries taking over 60 minutes
    delayed = (
        merged.assign(
            delayed=merged["delivery_time_min"] > 60
        )
        .groupby("city")["delayed"]
        .mean() * 100
    )

    delayed = delayed.rename(
        "delayed_orders_percentage"
    )

    return summary, delayed


def numpy_verification(merged, pandas_summary,
                       pandas_delayed):

    cities = np.array(
        sorted(merged["city"].unique())
    )

    weathers = np.array(
        sorted(merged["weather"].unique())
    )

    city = merged["city"].to_numpy()
    weather = merged["weather"].to_numpy()

    delivery = merged[
        "delivery_time_min"
    ].to_numpy(dtype=float)

    assert len(cities) == 5
    assert len(weathers) == 3

    # Create city boolean masks
    city_mask = city[:, None] == cities[None, :]

    # Calculate delayed delivery percentages
    delayed_mask = delivery > 60

    delayed_percentage = (
        (
            city_mask &
            delayed_mask[:, None]
        ).sum(axis=0)
        / city_mask.sum(axis=0)
    ) * 100

    numpy_delayed = pd.Series(
        delayed_percentage,
        index=cities,
        name="NumPy delayed percentage"
    )

    # Create weather boolean masks
    weather_mask = (
        weather[:, None] == weathers[None, :]
    )

    # Combine city and weather masks
    combined_mask = (
        city_mask[:, :, None] &
        weather_mask[:, None, :]
    )

    counts = combined_mask.sum(axis=0)

    assert (counts > 0).all()

    delivery_sum = (
        combined_mask *
        delivery[:, None, None]
    ).sum(axis=0)

    mean_matrix = delivery_sum / counts

    numpy_matrix = pd.DataFrame(
        mean_matrix,
        index=cities,
        columns=weathers
    )

    # Convert Pandas results to matrix
    pandas_matrix = pandas_summary.pivot(
        index="city",
        columns="weather",
        values="mean_delivery_time"
    ).reindex(
        index=cities,
        columns=weathers
    )

    # Compare NumPy and Pandas results
    delayed_difference = np.max(
        np.abs(
            numpy_delayed.to_numpy() -
            pandas_delayed.reindex(cities).to_numpy()
        )
    )

    matrix_difference = np.max(
        np.abs(
            numpy_matrix.to_numpy() -
            pandas_matrix.to_numpy()
        )
    )

    assert delayed_difference <= 1e-6
    assert matrix_difference <= 1e-6

    return (
        numpy_delayed,
        numpy_matrix,
        delayed_difference,
        matrix_difference
    )


def exploratory_analysis(train):

    columns = [
        "delivery_time_min",
        "order_value_inr"
    ]

    skewness_results = []

    for col in columns:

        original = train[col]

        transformed = np.log1p(original)

        skewness_results.append({
            "Feature": col,
            "Original skewness": original.skew(),
            "Log-transformed skewness": transformed.skew()
        })

    skewness_table = pd.DataFrame(
        skewness_results
    )

    # Exclude identifiers and post-order outcomes
    feature_columns = [
        "items",
        "order_value_inr",
        "distance_km",
        "prep_time_min",
        "rider_load",
        "promo_used",
        "is_value_outlier"
    ]

    correlations = train[
        feature_columns + ["delivery_time_min"]
    ].corr()["delivery_time_min"]

    correlations = correlations.drop(
        "delivery_time_min"
    )

    top_three = correlations.reindex(
        correlations.abs().sort_values(
            ascending=False
        ).index
    ).head(3)

    correlation_table = top_three.reset_index()

    correlation_table.columns = [
        "Feature",
        "Pearson correlation"
    ]

    return skewness_table, correlation_table


def data_quality_analysis(raw):

    # Accuracy: impossible values
    impossible = (
        (raw["items"] <= 0) |
        (raw["distance_km"] < 0)
    )

    # Completeness: missing values and text NA
    missing_columns = [
        "distance_km",
        "prep_time_min",
        "rider_load",
        "weather"
    ]

    incomplete = (
        raw[missing_columns].isna().any(axis=1) |
        raw["weather"].str.strip().eq("NA")
    )

    # Consistency: city, whitespace, dates, currency
    city = raw["city"].astype(str)

    city_issue = (
        city.ne(city.str.strip().str.title()) |
        city.str.strip().str.title().eq("Bangalore")
    )

    date_issue = raw["order_ts"].astype(
        str
    ).str.contains("/", regex=False)

    currency_issue = raw["order_value_inr"].astype(
        str
    ).str.contains(r"INR|,", regex=True)

    whitespace_issue = pd.Series(
        False, index=raw.index
    )

    for col in raw.select_dtypes(
        include=["object", "string"]
    ).columns:

        whitespace_issue |= (
            raw[col].notna() &
            raw[col].ne(raw[col].str.strip())
        )

    inconsistent = (
        city_issue |
        date_issue |
        currency_issue |
        whitespace_issue
    )

    # Timeliness: timestamps outside valid window
    timestamps = raw["order_ts"].astype(str).str.strip()

    year_first = timestamps.str.match(
        r"^\d{4}-\d{2}-\d{2}"
    )

    parsed = pd.Series(
        pd.NaT,
        index=raw.index,
        dtype="datetime64[ns]"
    )

    parsed.loc[year_first] = pd.to_datetime(
        timestamps.loc[year_first],
        format="%Y-%m-%d %H:%M",
        errors="coerce"
    )

    parsed.loc[~year_first] = pd.to_datetime(
        timestamps.loc[~year_first],
        format="%d/%m/%Y %H:%M",
        errors="coerce"
    )

    untimely = (
        (parsed < pd.Timestamp("2026-01-01")) |
        (parsed > pd.Timestamp("2026-04-30 23:59"))
    )

    quality_table = pd.DataFrame([
        {
            "Dimension": "Accuracy",
            "Issue": "Impossible items or distance",
            "Affected rows": int(impossible.sum()),
            "Resolution": "Cleaning step 4"
        },
        {
            "Dimension": "Completeness",
            "Issue": "Missing values or text NA",
            "Affected rows": int(incomplete.sum()),
            "Resolution": "Step 2 and imputation"
        },
        {
            "Dimension": "Consistency",
            "Issue": "City, dates, currency or whitespace",
            "Affected rows": int(inconsistent.sum()),
            "Resolution": "Cleaning steps 2 and 3"
        },
        {
            "Dimension": "Timeliness",
            "Issue": "Timestamp outside allowed window",
            "Affected rows": int(untimely.sum()),
            "Resolution": "Timestamp validation"
        }
    ])

    return quality_table