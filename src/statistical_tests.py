import numpy as np
import pandas as pd

from scipy import stats

ALPHA = 0.05


def decision(p_value):

    if p_value < ALPHA:
        return "Reject H0"

    return "Fail to reject H0"


def weather_hypothesis_test(train):

    weather = train["weather"].str.lower()

    clear = train.loc[
        weather == "clear",
        "delivery_time_min"
    ]

    rain = train.loc[
        weather == "rain",
        "delivery_time_min"
    ]

    assert len(clear) >= 500
    assert len(rain) >= 500

    # Shapiro-Wilk normality tests
    clear_sample = clear.sample(
        n=500, random_state=42
    )

    rain_sample = rain.sample(
        n=500, random_state=42
    )

    clear_w, clear_p = stats.shapiro(
        clear_sample
    )

    rain_w, rain_p = stats.shapiro(
        rain_sample
    )

    if clear_p >= ALPHA and rain_p >= ALPHA:

        test_name = "Welch independent t-test"

        statistic, p_value = stats.ttest_ind(
            clear, rain, equal_var=False
        )

        h0 = "Mean delivery times are equal."
        h1 = "Mean delivery times are different."

        reason = (
            "Neither sample rejects normality. "
            "Welch's test does not assume equal variances."
        )

    else:

        test_name = "Mann-Whitney U test"

        statistic, p_value = stats.mannwhitneyu(
            clear,
            rain,
            alternative="two-sided"
        )

        h0 = "Delivery-time distributions are equal."
        h1 = "Delivery-time distributions differ."

        reason = (
            "At least one sample rejects normality."
        )

    business = (
        "Investigate weather-specific ETA planning."
        if p_value < ALPHA else
        "Insufficient evidence to justify weather-specific "
        "changes from this test alone."
    )

    return {
        "Test": test_name,
        "H0": h0,
        "H1": h1,
        "Clear Shapiro statistic": float(clear_w),
        "Clear Shapiro p-value": float(clear_p),
        "Rain Shapiro statistic": float(rain_w),
        "Rain Shapiro p-value": float(rain_p),
        "Clear mean": float(clear.mean()),
        "Rain mean": float(rain.mean()),
        "Reason": reason,
        "Statistic": float(statistic),
        "p-value": float(p_value),
        "Alpha": ALPHA,
        "Decision": decision(p_value),
        "Business implication": business
    }


def city_hypothesis_test(train):

    groups = [
        group["delivery_time_min"]
        for _, group in train.groupby("city")
    ]

    normality = []

    for city, group in train.groupby("city"):

        sample = group["delivery_time_min"].sample(
            n=min(500, len(group)),
            random_state=42
        )

        statistic, p_value = stats.shapiro(sample)

        normality.append({
            "City": city,
            "Shapiro statistic": float(statistic),
            "Shapiro p-value": float(p_value)
        })

    normality_table = pd.DataFrame(normality)

    all_normal = (
        normality_table["Shapiro p-value"] >= ALPHA
    ).all()

    # Check equal variances for ordinary ANOVA
    levene_stat, levene_p = stats.levene(
        *groups, center="median"
    )

    if all_normal and levene_p >= ALPHA:

        test_name = "One-way ANOVA"

        statistic, p_value = stats.f_oneway(
            *groups
        )

        h0 = "All city mean delivery times are equal."
        h1 = "At least one city mean differs."

        reason = (
            "Normality and equal variance checks "
            "were not rejected."
        )

    else:

        test_name = "Kruskal-Wallis test"

        statistic, p_value = stats.kruskal(
            *groups
        )

        h0 = "City delivery-time distributions are equal."
        h1 = "At least one city distribution differs."

        reason = (
            "Normality or equal variance assumptions "
            "were not supported."
        )

    result = {
        "Test": test_name,
        "H0": h0,
        "H1": h1,
        "Reason": reason,
        "Levene p-value": float(levene_p),
        "Statistic": float(statistic),
        "p-value": float(p_value),
        "Alpha": ALPHA,
        "Decision": decision(p_value),
        "Business implication": (
            "Investigate city-specific delivery performance."
            if p_value < ALPHA else
            "Insufficient evidence of city differences."
        )
    }

    return result, normality_table


def payment_cancellation_test(train):

    observed = pd.crosstab(
        train["payment_mode"],
        train["cancelled"]
    )

    statistic, p_value, dof, expected = (
        stats.chi2_contingency(
            observed,
            correction=False
        )
    )

    expected_table = pd.DataFrame(
        expected,
        index=observed.index,
        columns=observed.columns
    )

    result = {
        "Test": "Chi-square test of independence",
        "H0": (
            "Payment mode and cancellation are independent."
        ),
        "H1": (
            "Payment mode and cancellation are associated."
        ),
        "Statistic": float(statistic),
        "Degrees of freedom": int(dof),
        "p-value": float(p_value),
        "Alpha": ALPHA,
        "Decision": decision(p_value),
        "Minimum expected count": float(expected.min()),
        "Business implication": (
            "Investigate payment-specific cancellation patterns."
            if p_value < ALPHA else
            "Insufficient evidence of an association."
        ),
        "Limitation": (
            "Association does not establish causation."
        )
    }

    return result, observed, expected_table


def confidence_interval(train):

    delivery = train["delivery_time_min"]

    n = len(delivery)
    mean = delivery.mean()
    std = delivery.std(ddof=1)

    standard_error = std / np.sqrt(n)

    margin = 1.96 * standard_error

    lower = mean - margin
    upper = mean + margin

    return {
        "Sample size": n,
        "Sample mean": float(mean),
        "Sample standard deviation": float(std),
        "Standard error": float(standard_error),
        "Confidence level": "95%",
        "Lower bound": float(lower),
        "Upper bound": float(upper)
    }