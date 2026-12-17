import numpy as np
import pandas as pd

from scipy.spatial.distance import pdist, squareform

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score
)


CUSTOMER_FEATURES = [
    "monthly_orders",
    "avg_order_value_inr",
    "promo_share",
    "late_night_share"
]

ANOMALY_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load"
]


def dunn_index(distances, labels):

    # True Dunn index from its definition
    same_cluster = (
        labels[:, None] == labels[None, :]
    )

    min_inter = distances[
        ~same_cluster
    ].min()

    max_intra = distances[
        same_cluster
    ].max()

    return float(min_inter / max_intra)


def customer_segmentation(customers):

    X = customers[CUSTOMER_FEATURES]

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    distances = squareform(
        pdist(X_scaled, metric="euclidean")
    )

    rows = []
    models = {}

    # Evaluate K from 2 through 7
    for k in range(2, 8):

        model = KMeans(
            n_clusters=k,
            n_init=10,
            random_state=42
        )

        labels = model.fit_predict(X_scaled)

        rows.append({
            "K": k,
            "WCSS": model.inertia_,
            "Dunn index": dunn_index(
                distances, labels
            )
        })

        models[k] = model

    k_table = pd.DataFrame(rows)

    # Estimate elbow using the maximum distance
    # from the line connecting the endpoints
    wcss = k_table["WCSS"].to_numpy()

    normalised = (
        (wcss - wcss[-1])
        / (wcss[0] - wcss[-1])
    )

    line = np.linspace(
        1, 0, len(wcss)
    )

    elbow_k = int(
        k_table.iloc[
            np.argmax(line - normalised)
        ]["K"]
    )

    best_dunn_k = int(
        k_table.loc[
            k_table["Dunn index"].idxmax(),
            "K"
        ]
    )

    # Select using the largest Dunn index
    chosen_k = best_dunn_k

    model = models[chosen_k]

    k_reason = (
        f"The WCSS elbow is at K={elbow_k}, while "
        f"the highest Dunn index occurs at "
        f"K={best_dunn_k}. "
        f"K={chosen_k} is selected because the "
        "Dunn index measures compactness and "
        "separation of the segments. "
    )

    if elbow_k == best_dunn_k:
        k_reason += (
            "Both selection criteria agree."
        )
    else:
        k_reason += (
            "The disagreement indicates a trade-off "
            "between reducing WCSS and preserving "
            "well-separated clusters."
        )

    customers = customers.copy()

    customers["segment"] = model.labels_

    # Segment profiles in original units
    profiles = customers.groupby(
        "segment"
    )[CUSTOMER_FEATURES].mean()

    profiles.insert(
        0,
        "Customers",
        customers.groupby("segment").size()
    )

    names = [
        "Frequent customers",
        "High-value customers",
        "Promotion seekers",
        "Late-night customers"
    ]

    actions = [
        "Offer loyalty and repeat-order rewards",
        "Offer premium restaurant recommendations",
        "Send targeted discount offers",
        "Improve late-night restaurant availability"
    ]

    segment_names = []
    segment_actions = []

    for segment in profiles.index:

        center = model.cluster_centers_[segment]

        if center.max() <= 0:

            name = "Lower-engagement customers"
            action = "Offer a reactivation promotion"

        else:

            dominant = int(np.argmax(center))
            name = names[dominant]
            action = actions[dominant]

        segment_names.append(name)
        segment_actions.append(action)

    profiles["Business name"] = segment_names
    profiles["Recommended action"] = segment_actions

    # PCA on all four standardised features
    pca = PCA(n_components=4)

    pca.fit(X_scaled)

    ratios = pca.explained_variance_ratio_

    cumulative = np.cumsum(ratios)

    components_95 = int(
        np.searchsorted(cumulative, 0.95) + 1
    )

    assert np.isclose(
        ratios.sum(), 1.0, atol=1e-6
    )

    pca_table = pd.DataFrame({
        "Component": [
            "PC1", "PC2", "PC3", "PC4"
        ],
        "Explained variance ratio": ratios,
        "Cumulative variance": cumulative
    })

    # Transform cluster centroids
    coordinates = pca.transform(
        model.cluster_centers_
    )[:, :2]

    centroid_table = pd.DataFrame({
        "Segment": np.arange(chosen_k),
        "PC1": coordinates[:, 0],
        "PC2": coordinates[:, 1]
    })

    return (
        k_table,
        chosen_k,
        k_reason,
        profiles,
        pca_table,
        components_95,
        centroid_table
    )


def anomaly_metrics(name, truth, predictions):

    truth = np.asarray(truth, dtype=int)
    predictions = np.asarray(
        predictions, dtype=int
    )

    return {
        "Method": name,
        "Flagged": int(predictions.sum()),
        "True positives": int(
            ((truth == 1) &
             (predictions == 1)).sum()
        ),
        "Precision": precision_score(
            truth, predictions, zero_division=0
        ),
        "Recall": recall_score(
            truth, predictions, zero_division=0
        ),
        "F1": f1_score(
            truth, predictions, zero_division=0
        )
    }


def anomaly_detection(orders, anomaly_truth):

    orders = orders.copy()

    assert orders["order_id"].is_unique

    # Truth is used for scoring, not training
    truth = orders["order_id"].isin(
        anomaly_truth["order_id"]
    ).astype(int)

    X = orders[ANOMALY_FEATURES].copy()

    # Part C uses all cleaned orders
    X = X.fillna(X.median())

    assert X.isna().sum().sum() == 0

    values = X["order_value_inr"]

    # Method 1: Z-score
    z_scores = (
        (values - values.mean())
        / values.std(ddof=0)
    )

    z_flags = (
        z_scores.abs() > 3
    ).astype(int)

    # Method 2: Interquartile range
    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)

    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    iqr_flags = (
        (values < lower) |
        (values > upper)
    ).astype(int)

    # Method 3: Isolation Forest
    forest = IsolationForest(
        contamination=0.01,
        random_state=42
    )

    forest_flags = (
        forest.fit_predict(X) == -1
    ).astype(int)

    methods = pd.DataFrame([
        anomaly_metrics(
            "Z-score", truth, z_flags
        ),
        anomaly_metrics(
            "IQR", truth, iqr_flags
        ),
        anomaly_metrics(
            "Isolation Forest 0.01",
            truth,
            forest_flags
        )
    ])

    # Contamination sensitivity
    sensitivity = []

    for contamination in [
        0.005, 0.01, 0.02
    ]:

        model = IsolationForest(
            contamination=contamination,
            random_state=42
        )

        flags = (
            model.fit_predict(X) == -1
        ).astype(int)

        result = anomaly_metrics(
            f"Isolation Forest {contamination}",
            truth,
            flags
        )

        result["Contamination"] = contamination

        sensitivity.append(result)

    sensitivity = pd.DataFrame(sensitivity)

    all_results = pd.concat(
        [
            methods,
            sensitivity[methods.columns]
        ],
        ignore_index=True
    )

    best = all_results.sort_values(
        ["F1", "Precision"],
        ascending=False
    ).iloc[0]

    # Compare standard deviations to diagnose masking.
    # Ground truth is used here for evaluation only.
    normal_values = values[truth == 0]

    stats = {
        "Cleaned orders": len(orders),
        "Known anomalies": int(truth.sum()),
        "Q1": q1,
        "Q3": q3,
        "Lower fence": lower,
        "Upper fence": upper,
        "Order value skewness": values.skew(),
        "Standard deviation all": values.std(),
        "Standard deviation excluding known anomalies":
            normal_values.std()
    }

    return methods, sensitivity, best, stats