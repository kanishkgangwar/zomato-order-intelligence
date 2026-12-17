from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.customer_intelligence import (
    customer_segmentation,
    anomaly_detection
)

from src.recommender import (
    evaluate_recommender
)


def main():

    customers = pd.read_csv(
        "data/customers.csv"
    )

    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")

    anomaly_truth = pd.read_csv(
        "data/anomaly_truth.csv"
    )

    interactions = pd.read_csv(
        "data/interactions.csv"
    )

    # Part C anomaly detection uses all cleaned orders
    orders = pd.concat(
        [train, test],
        ignore_index=True
    )

    assert len(orders) == 11960
    assert orders["order_id"].is_unique

    # ---------------------------------
    # 1. Customer segmentation and PCA
    # ---------------------------------

    (
        k_table,
        chosen_k,
        k_reason,
        profiles,
        pca_table,
        components_95,
        centroid_table
    ) = customer_segmentation(customers)

    print("\nK-MEANS RESULTS")

    print(k_table.to_string(index=False))

    print("Chosen K:", chosen_k)
    print(k_reason)

    print("\nCUSTOMER PROFILES")
    print(profiles)

    print("\nPCA RESULTS")
    print(pca_table.to_string(index=False))

    print(
        "Components needed for 95% variance:",
        components_95
    )

    # ---------------------------------
    # 2. Anomaly detection
    # ---------------------------------

    (
        anomaly_table,
        sensitivity,
        best_anomaly,
        anomaly_stats
    ) = anomaly_detection(
        orders,
        anomaly_truth
    )

    print("\nANOMALY DETECTION")
    print(anomaly_table.to_string(index=False))

    print("\nCONTAMINATION SENSITIVITY")
    print(sensitivity.to_string(index=False))

    print(
        "Recommended detector:",
        best_anomaly["Method"]
    )

    # Part A training skewness for comparison
    train_skew = train[
        "order_value_inr"
    ].skew()

    all_std = anomaly_stats[
        "Standard deviation all"
    ]

    normal_std = anomaly_stats[
        "Standard deviation excluding known anomalies"
    ]

    anomaly_recommendation = (
        f"Deploy {best_anomaly['Method']} for "
        f"further validation because it achieved "
        f"the highest observed F1 of "
        f"{best_anomaly['F1']:.4f}. The Part A "
        f"training order-value skewness is "
        f"{train_skew:.4f}. Z-score detection "
        "may be unreliable on skewed data because "
        "extreme values distort the mean and "
        "standard deviation. Here the standard "
        f"deviation is {all_std:.2f} with all "
        f"orders and {normal_std:.2f} without "
        "known anomalies, showing the effect of "
        "extreme baskets. The evaluation uses "
        "synthetic ground truth, so production "
        "performance needs independent validation."
    )

    # ---------------------------------
    # 3. Recommendation system
    # ---------------------------------

    (
        sparsity,
        recommender_table,
        recommendations
    ) = evaluate_recommender(interactions)

    print("\nRECOMMENDATION SYSTEM")

    print("Matrix sparsity:", sparsity)

    print(
        recommender_table.to_string(
            index=False
        )
    )

    print("\nTOP FIVE RECOMMENDATIONS")

    print(
        recommendations.to_string(
            index=False
        )
    )

    baseline_rmse = (
        recommender_table.iloc[0]["Test RMSE"]
    )

    item_rmse = (
        recommender_table.iloc[1]["Test RMSE"]
    )

    if item_rmse < baseline_rmse:

        recommender_decision = (
            "Item-based collaborative filtering "
            "outperforms the global-mean baseline. "
            "Even with substantial matrix sparsity, "
            "positive similarities between restaurants "
            "capture useful shared rating preferences."
        )

    else:

        recommender_decision = (
            "Item-based filtering does not outperform "
            "the baseline in this run. High sparsity "
            "can reduce reliable co-rating information, "
            "making similarity estimates less stable."
        )

    # ---------------------------------
    # 4. Generate final report
    # ---------------------------------

    stats_text = "\n".join(
        f"- {key}: {value}"
        for key, value in anomaly_stats.items()
    )

    sections = [

        "# Part C - Customer Intelligence",

        "## 1. Customer Segmentation",

        "The four customer behavioural features "
        "were standardised before K-Means clustering. "
        "K=2 to K=7 were evaluated using 10 "
        "initialisations and random seed 42.",

        k_table.to_markdown(
            index=False, floatfmt=".6f"
        ),

        f"- Selected K: {chosen_k}",

        k_reason,

        "## 2. Customer Profiles",

        profiles.to_markdown(
            floatfmt=".4f"
        ),

        "All profile means are expressed in their "
        "original, unscaled units.",

        "## 3. Principal Component Analysis",

        pca_table.to_markdown(
            index=False, floatfmt=".8f"
        ),

        f"- Components required for 95% variance: "
        f"{components_95}",

        "### Two-dimensional Centroid Coordinates",

        centroid_table.to_markdown(
            index=False, floatfmt=".6f"
        ),

        "PCA captures linear variance rather than "
        "necessarily preserving all segment boundaries. "
        "The principal components combine the original "
        "behavioural features, making them harder to "
        "interpret than the original customer profiles.",

        "## 4. Anomaly Detection",

        "All cleaned orders are included, preserving "
        "extreme basket sizes and order values. Missing "
        "numeric features are imputed using medians "
        "of the cleaned orders for this unsupervised "
        "analysis.",

        stats_text,

        anomaly_table.to_markdown(
            index=False, floatfmt=".6f"
        ),

        "## 5. Isolation Forest Sensitivity",

        sensitivity.to_markdown(
            index=False, floatfmt=".6f"
        ),

        anomaly_recommendation,

        "## 6. Item-based Collaborative Filtering",

        f"- Rating interactions: {len(interactions)}",
        f"- Users: {interactions['user_id'].nunique()}",
        f"- Restaurants: "
        f"{interactions['restaurant_id'].nunique()}",
        f"- Matrix sparsity: {sparsity:.6f}",
        f"- Sparsity percentage: {sparsity * 100:.2f}%",

        "The ratings are randomly split into 80% "
        "training and 20% testing with seed 42. "
        "User means and item similarities are fitted "
        "using training ratings only.",

        "The predictor uses up to ten neighbours "
        "with positive cosine similarity, weighted "
        "by their mean-centred ratings. Ties are "
        "broken by smaller restaurant IDs. If no "
        "positive neighbour exists, the user mean "
        "is returned. Unknown users use the global "
        "training mean.",

        recommender_table.to_markdown(
            index=False, floatfmt=".6f"
        ),

        recommender_decision,

        "### Top Five Restaurant Recommendations",

        "The recommender is refitted on all ratings "
        "for the final recommendation lists. Previously "
        "rated restaurants are excluded. Predicted "
        "ratings are compared after six-decimal rounding.",

        recommendations.to_markdown(
            index=False, floatfmt=".6f"
        ),

        "All previously rated restaurant exclusion "
        "assertions passed."
    ]

    Path("reports").mkdir(exist_ok=True)

    Path(
        "reports/partC_customer_intelligence.md"
    ).write_text(
        "\n\n".join(sections) + "\n",
        encoding="utf-8"
    )

    print("\nPart C completed successfully.")
    print("Customer intelligence report generated.")


if __name__ == "__main__":
    main()