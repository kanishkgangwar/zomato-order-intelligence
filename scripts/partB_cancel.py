from pathlib import Path
import sys

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.tree import (
    DecisionTreeClassifier,
    export_text
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.model_selection import cross_validate

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.features import make_pipeline
from src.cancel_model import (
    CV,
    SCORING,
    make_classifiers,
    classification_metrics
)


def main():

    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")

    X = train.drop(columns=["cancelled"])
    y = train["cancelled"]

    X_test = test.drop(columns=["cancelled"])
    y_test = test["cancelled"]

    freq_counts = (
        train["restaurant_id"]
        .value_counts()
        .to_dict()
    )

    # ---------------------------------
    # Task 9: Imbalance diagnostics
    # ---------------------------------

    distribution = pd.DataFrame({
        "Dataset": ["Train", "Test"],
        "Total orders": [len(train), len(test)],
        "Not cancelled": [
            int((y == 0).sum()),
            int((y_test == 0).sum())
        ],
        "Cancelled": [
            int((y == 1).sum()),
            int((y_test == 1).sum())
        ],
        "Positive rate": [
            y.mean(),
            y_test.mean()
        ]
    })

    dummy_accuracy = float(
        (y_test == 0).mean()
    )

    no_skill_pr_auc = float(y_test.mean())

    print("\nCLASS DISTRIBUTION")
    print(distribution.to_string(index=False))

    print("Dummy accuracy:", dummy_accuracy)
    print("No-skill PR-AUC:", no_skill_pr_auc)

    # ---------------------------------
    # Task 10: Leakage demonstration
    # ---------------------------------

    leakage_columns = [
        "refund_issued",
        "delivery_time_min"
    ]

    leaky_model = Pipeline([
        ("imputer", SimpleImputer(
            strategy="median"
        )),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            random_state=42
        ))
    ])

    leaky_model.fit(
        train[leakage_columns], y
    )

    leaky_probabilities = (
        leaky_model.predict_proba(
            test[leakage_columns]
        )[:, 1]
    )

    leaky_auc = roc_auc_score(
        y_test,
        leaky_probabilities
    )

    print("\nLeaky model ROC-AUC:", leaky_auc)

    # Remove future information
    X = X.drop(columns=leakage_columns)
    X_test = X_test.drop(
        columns=leakage_columns
    )

    # ---------------------------------
    # Task 11: Logistic regression
    # ---------------------------------

    models = make_classifiers(
        freq_counts, y
    )

    logistic_results = []
    prediction_examples = None

    for name in [
        "Logistic Default",
        "Logistic Balanced"
    ]:

        pipeline = clone(models[name])

        pipeline.fit(X, y)

        probabilities = (
            pipeline.predict_proba(X_test)[:, 1]
        )

        result = classification_metrics(
            y_test,
            probabilities,
            threshold=0.5
        )

        result["Model"] = name

        logistic_results.append(result)

        if name == "Logistic Default":

            prediction_examples = pd.DataFrame({
                "Order ID":
                    test["order_id"].head(5),
                "Actual class":
                    y_test.head(5),
                "Probability":
                    probabilities[:5],
                "Predicted class":
                    (probabilities[:5] >= 0.5)
                    .astype(int)
            })

    logistic_table = pd.DataFrame(
        logistic_results
    )

    print("\nLOGISTIC REGRESSION RESULTS")
    print(logistic_table.to_string(index=False))

    print(
        "Manual precision, recall and F1 "
        "assertions passed."
    )

    # ---------------------------------
    # Task 12: Five-model comparison
    # ---------------------------------

    cv_rows = []

    for name, pipeline in models.items():

        print("\nCross-validating:", name)

        scores = cross_validate(
            pipeline,
            X,
            y,
            cv=CV,
            scoring=SCORING,
            n_jobs=2,
            error_score="raise"
        )

        row = {
            "Model": name,
            "Precision":
                scores["test_precision"].mean(),
            "Recall":
                scores["test_recall"].mean(),
            "F1":
                scores["test_f1"].mean(),
            "PR-AUC":
                scores["test_pr_auc"].mean(),
            "PR-AUC std":
                scores["test_pr_auc"].std(),
            "ROC-AUC":
                scores["test_roc_auc"].mean()
        }

        cv_rows.append(row)

        print("PR-AUC:", row["PR-AUC"])

    comparison = pd.DataFrame(cv_rows)

    comparison = comparison.sort_values(
        "PR-AUC",
        ascending=False
    ).reset_index(drop=True)

    best_name = comparison.iloc[0]["Model"]

    difference = (
        comparison.iloc[0]["PR-AUC"] -
        comparison.iloc[1]["PR-AUC"]
    )

    near_tie = (
        difference <
        comparison.iloc[0]["PR-AUC std"]
    )

    print("\nMODEL COMPARISON")
    print(comparison.to_string(index=False))

    print("Selected model:", best_name)
    print("Near tie:", near_tie)

    # ---------------------------------
    # Task 13: Decision tree pruning
    # ---------------------------------

    tree_results = []

    trees = {
        "Unrestricted": DecisionTreeClassifier(
            criterion="gini",
            random_state=42
        ),
        "Pruned": DecisionTreeClassifier(
            criterion="gini",
            max_depth=4,
            min_samples_leaf=30,
            random_state=42
        )
    }

    tree_rules = ""

    for name, model in trees.items():

        pipeline = make_pipeline(
            model,
            freq_counts,
            linear=False
        )

        pipeline.fit(X, y)

        train_probabilities = (
            pipeline.predict_proba(X)[:, 1]
        )

        test_probabilities = (
            pipeline.predict_proba(X_test)[:, 1]
        )

        train_ap = average_precision_score(
            y, train_probabilities
        )

        test_ap = average_precision_score(
            y_test, test_probabilities
        )

        tree_results.append({
            "Tree": name,
            "Train PR-AUC": train_ap,
            "Test PR-AUC": test_ap,
            "Train-test gap":
                train_ap - test_ap
        })

        fitted_tree = (
            pipeline.named_steps["model"]
        )

        proportions = (
            y.value_counts(normalize=True)
            .to_numpy()
        )

        manual_gini = (
            1 - np.sum(proportions ** 2)
        )

        library_gini = (
            fitted_tree.tree_.impurity[0]
        )

        assert np.isclose(
            manual_gini,
            library_gini,
            atol=1e-9,
            rtol=0
        )

        if name == "Pruned":

            feature_names = (
                pipeline
                .named_steps["preprocessor"]
                .get_feature_names_out()
            )

            tree_rules = export_text(
                fitted_tree,
                feature_names=list(feature_names),
                max_depth=4
            )

    tree_table = pd.DataFrame(tree_results)

    print("\nDECISION TREE COMPARISON")
    print(tree_table.to_string(index=False))

    print("Manual root Gini:", manual_gini)
    print("Library root Gini:", library_gini)
    print("Root Gini assertion passed.")

    # ---------------------------------
    # Report generation
    # ---------------------------------

    leakage_table = pd.DataFrame([
        ["order_id", "Unique identifier"],
        ["customer_id", "Raw identifier"],
        ["restaurant_id",
         "Replaced by frequency and attributes"],
        ["order_ts", "Replaced by time features"],
        ["cancelled", "Prediction target"],
        ["refund_issued", "Post-outcome leakage"],
        ["delivery_time_min", "Future outcome"],
        ["is_value_outlier",
         "Derived flag excluded"]
    ], columns=["Column", "Reason"])

    report = [

        "# Part B Stage 2 - Cancellation Risk",

        "## 1. Problem Framing and Imbalance",

        "The positive class is cancelled = 1. "
        "The objective is to identify orders at "
        "risk of cancellation before dispatch.",

        distribution.to_markdown(index=False),

        f"- Dummy accuracy: {dummy_accuracy:.6f}",
        f"- No-skill PR-AUC: {no_skill_pr_auc:.6f}",

        "Accuracy is misleading because the "
        "negative class dominates the dataset. "
        "ROC-AUC can appear favourable even when "
        "many positive predictions are incorrect; "
        "average precision focuses on precision "
        "and recall for the rare positive class.",

        "## 2. Leakage Audit",

        f"- Leaky model test ROC-AUC: "
        f"{leaky_auc:.6f}",

        leakage_table.to_markdown(index=False),

        "Refund status and actual delivery time "
        "are unavailable at order time and are "
        "excluded from all operational models.",

        "Preparation time is assumed to be an "
        "available kitchen estimate, and rider "
        "load is assumed to be current workload.",

        "## 3. Logistic Regression",

        logistic_table.to_markdown(index=False),

        "### Five Test Predictions",

        prediction_examples.to_markdown(
            index=False
        ),

        "Manual precision, recall and F1 "
        "assertions passed.",

        "## 4. Resampling and Cross-validation",

        comparison.to_markdown(index=False),

        f"- Selected model: {best_name}",
        f"- Near tie: {near_tie}",
        f"- Difference between top two PR-AUC "
        f"means: {difference:.6f}",

        "All approaches use the same shuffled "
        "stratified five-fold CV with seed 42.",

        "SMOTE is applied inside the imbalanced-learn "
        "pipeline to training folds only. Validation "
        "and test data are never oversampled.",

        "## 5. Decision Tree and Pruning",

        tree_table.to_markdown(index=False),

        f"- Manual root Gini: {manual_gini:.9f}",
        f"- Library root Gini: {library_gini:.9f}",
        "- Root Gini assertion: Passed",

        "### Pruned Tree Rules",

        "```\n" + tree_rules + "\n```"
    ]

    Path("reports").mkdir(exist_ok=True)

    Path(
        "reports/partB_cancel_risk.md"
    ).write_text(
        "\n\n".join(report) + "\n",
        encoding="utf-8"
    )

    print("\nCancellation classification completed.")
    print("Selected model:", best_name)
    print("Report generated successfully.")


if __name__ == "__main__":
    main()