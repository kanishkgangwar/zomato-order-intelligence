from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analysis import (
    merge_datasets,
    pandas_aggregation,
    numpy_verification,
    exploratory_analysis,
    data_quality_analysis
)

from src.statistical_tests import (
    weather_hypothesis_test,
    city_hypothesis_test,
    payment_cancellation_test,
    confidence_interval
)


def result_markdown(result):

    return "\n".join(
        f"- **{key}:** {value}"
        for key, value in result.items()
    )


def main():

    # Load datasets
    raw = pd.read_csv(
        ROOT / "data/orders.csv",
        keep_default_na=False,
        na_values=[""]
    )

    train = pd.read_csv(
        ROOT / "data/train_imputed.csv"
    )

    restaurants = pd.read_csv(
        ROOT / "data/restaurants.csv"
    )

    customers = pd.read_csv(
        ROOT / "data/customers.csv"
    )

    assert len(train) == 9568
    assert train.isna().sum().sum() == 0

    # Task 5: Pandas merging
    merged = merge_datasets(
        train, restaurants, customers
    )

    summary, delayed = pandas_aggregation(
        merged
    )

    print("\nTASK 5: PANDAS AGGREGATION")
    print(summary.to_string(index=False))

    print("\nDelayed delivery percentage:")
    print(delayed)

    # Task 6: NumPy verification
    (
        numpy_delayed,
        numpy_matrix,
        delayed_difference,
        matrix_difference
    ) = numpy_verification(
        merged, summary, delayed
    )

    print("\nTASK 6: NUMPY VERIFICATION")
    print(numpy_matrix)

    print(
        "Maximum delayed percentage difference:",
        delayed_difference
    )

    print(
        "Maximum matrix difference:",
        matrix_difference
    )

    # Task 7: Exploratory data analysis
    skewness, correlations = exploratory_analysis(
        train
    )

    quality = data_quality_analysis(raw)

    print("\nTASK 7: EXPLORATORY DATA ANALYSIS")
    print(skewness.to_string(index=False))
    print(correlations.to_string(index=False))
    print(quality.to_string(index=False))

    # Task 8: Statistical tests
    weather_result = weather_hypothesis_test(
        train
    )

    city_result, normality = city_hypothesis_test(
        train
    )

    (
        payment_result,
        observed,
        expected
    ) = payment_cancellation_test(train)

    ci = confidence_interval(train)

    print("\nTASK 8: STATISTICAL TESTING")

    for result in [
        weather_result,
        city_result,
        payment_result,
        ci
    ]:

        print("\n")
        print(result_markdown(result))

    # Prepare Markdown report
    sections = [

        "## Task 5: Pandas Merging and Aggregation",

        f"Merged training rows: {len(merged)}.",

        "Both merge indicator assertions passed.",

        "### City and Weather Summary",

        summary.to_markdown(
            index=False, floatfmt=".6f"
        ),

        "### Percentage of Deliveries Above 60 Minutes",

        delayed.to_frame().to_markdown(
            floatfmt=".6f"
        ),

        "## Task 6: NumPy Verification",

        "### Delayed Delivery Percentages",

        numpy_delayed.to_frame().to_markdown(
            floatfmt=".6f"
        ),

        "### Mean Delivery Time Matrix",

        numpy_matrix.to_markdown(
            floatfmt=".6f"
        ),

        f"Maximum delayed percentage difference: "
        f"{delayed_difference:.12e}",

        f"Maximum matrix difference: "
        f"{matrix_difference:.12e}",

        "Both NumPy and Pandas results agree "
        "within the required tolerance of 1e-6.",

        "## Task 7: Exploratory Data Analysis",

        "### Skewness Before and After Log Transformation",

        skewness.to_markdown(
            index=False, floatfmt=".6f"
        ),

        "### Top Three Correlated Features",

        correlations.to_markdown(
            index=False, floatfmt=".6f"
        ),

        "Features are ranked by absolute Pearson "
        "correlation with delivery time. Identifiers "
        "and post-order outcomes are excluded.",

        "### Data Quality Assessment",

        quality.to_markdown(index=False),

        "Affected rows are counted using Boolean "
        "masks on the raw dataset. Each row is "
        "counted once within each dimension.",

        "## Task 8: Statistical Hypothesis Testing",

        "### Test 1: Clear vs Rainy Weather",

        result_markdown(weather_result),

        "### Type I and Type II Errors",

        "**Type I error:** Concluding that clear and "
        "rainy weather have different delivery-time "
        "behaviour when the null hypothesis is true. "
        "This could lead to unnecessary changes in "
        "rider allocation and ETA estimates.",

        "**Type II error:** Failing to detect a real "
        "difference between clear and rainy weather. "
        "This could lead to inaccurate ETA estimates "
        "and inadequate rider allocation during rain.",

        "### Test 2: Delivery Times Across Cities",

        normality.to_markdown(
            index=False, floatfmt=".6g"
        ),

        result_markdown(city_result),

        "### Test 3: Payment Mode and Cancellation",

        result_markdown(payment_result),

        "### Observed Frequencies",

        observed.to_markdown(),

        "### Expected Frequencies",

        expected.to_markdown(floatfmt=".6f"),

        "### 95% Confidence Interval",

        result_markdown(ci),

        "If repeated samples were collected and "
        "intervals constructed using the same method, "
        "approximately 95% of those intervals would "
        "contain the true population mean, assuming "
        "the method's sampling conditions hold.",

        "### Data Leakage Prevention",

        "All aggregation, exploratory analysis and "
        "statistical inference use the imputed training "
        "dataset. Raw data is used only for the "
        "data-quality audit. The test dataset is not "
        "used for exploratory analysis."
    ]

    # Update existing report without duplicating sections
    report_path = (
        ROOT / "reports/partA_data_audit.md"
    )

    assert report_path.exists(), (
        "Run partA_clean_and_audit.py first."
    )

    existing = report_path.read_text(
        encoding="utf-8"
    )

    marker = "<!-- PART A TASKS 5-8 -->"

    existing = existing.split(marker)[0].rstrip()

    report_path.write_text(
        existing +
        "\n\n" +
        marker +
        "\n\n" +
        "\n\n".join(sections) +
        "\n",
        encoding="utf-8"
    )

    print("\nAll statistical audit tasks completed.")
    print("Part A audit report updated successfully.")


if __name__ == "__main__":
    main()