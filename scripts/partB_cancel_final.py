from pathlib import Path
import sys
import json
import hashlib

import numpy as np
import pandas as pd
import joblib
import shap

from sklearn.base import clone
from sklearn.model_selection import (
    cross_val_score,
    cross_val_predict
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.cancel_model import (
    CV,
    make_classifiers,
    classification_metrics,
    threshold_sweep
)


def main():

    # ---------------------------------
    # 1. Load datasets
    # ---------------------------------

    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")

    excluded = [
        "cancelled",
        "refund_issued",
        "delivery_time_min"
    ]

    X = train.drop(columns=excluded)
    y = train["cancelled"]

    X_test = test.drop(columns=excluded)
    y_test = test["cancelled"]

    freq_counts = (
        train["restaurant_id"]
        .value_counts()
        .to_dict()
    )

    models = make_classifiers(
        freq_counts, y
    )

    # ---------------------------------
    # 2. Select best classifier
    # ---------------------------------

    print("\nSELECTING BEST CLASSIFIER")

    cv_results = []

    for name, pipeline in models.items():

        scores = cross_val_score(
            pipeline,
            X,
            y,
            cv=CV,
            scoring="average_precision",
            n_jobs=2,
            error_score="raise"
        )

        cv_results.append({
            "Model": name,
            "Mean PR-AUC": scores.mean(),
            "PR-AUC std": scores.std()
        })

        print(
            name,
            "PR-AUC:",
            round(scores.mean(), 6)
        )

    comparison = pd.DataFrame(
        cv_results
    ).sort_values(
        "Mean PR-AUC",
        ascending=False
    ).reset_index(drop=True)

    best_name = comparison.iloc[0]["Model"]

    best_pipeline = clone(
        models[best_name]
    )

    print("\nSelected model:", best_name)

    # ---------------------------------
    # 3. Out-of-fold probabilities
    # ---------------------------------

    print("\nGenerating OOF probabilities...")

    oof_probabilities = cross_val_predict(
        best_pipeline,
        X,
        y,
        cv=CV,
        method="predict_proba",
        n_jobs=2
    )[:, 1]

    assert len(oof_probabilities) == len(y)

    assert np.isfinite(
        oof_probabilities
    ).all()

    assert (
        (oof_probabilities >= 0) &
        (oof_probabilities <= 1)
    ).all()

    # ---------------------------------
    # 4. Threshold optimisation
    # ---------------------------------

    sweep_table, best_threshold = (
        threshold_sweep(
            y,
            oof_probabilities
        )
    )

    best_oof = classification_metrics(
        y,
        oof_probabilities,
        best_threshold
    )

    default_oof = classification_metrics(
        y,
        oof_probabilities,
        0.5
    )

    assert len(sweep_table) == 91

    assert (
        best_oof["Cost per 1000 orders"]
        <= default_oof["Cost per 1000 orders"]
        + 1e-9
    )

    print("\nTHRESHOLD OPTIMISATION")

    print("Thresholds evaluated:", len(sweep_table))
    print("Optimal threshold:", best_threshold)

    print(
        "OOF default cost:",
        default_oof["Cost per 1000 orders"]
    )

    print(
        "OOF optimised cost:",
        best_oof["Cost per 1000 orders"]
    )

    # ---------------------------------
    # 5. Refit on complete training data
    # ---------------------------------

    best_pipeline.fit(X, y)

    test_probabilities = (
        best_pipeline.predict_proba(
            X_test
        )[:, 1]
    )

    assert np.isfinite(
        test_probabilities
    ).all()

    default_result = classification_metrics(
        y_test,
        test_probabilities,
        0.5
    )

    optimised_result = classification_metrics(
        y_test,
        test_probabilities,
        best_threshold
    )

    default_result["Policy"] = "Default"
    optimised_result["Policy"] = "Optimised"

    test_comparison = pd.DataFrame([
        default_result,
        optimised_result
    ])

    default_cost = default_result[
        "Cost per 1000 orders"
    ]

    optimised_cost = optimised_result[
        "Cost per 1000 orders"
    ]

    savings = default_cost - optimised_cost

    savings_percentage = (
        savings / default_cost * 100
        if default_cost > 0
        else 0.0
    )

    print("\nTEST THRESHOLD COMPARISON")

    print(
        test_comparison.to_string(
            index=False
        )
    )

    print(
        "Cost savings per 1000 orders:",
        round(savings, 2)
    )

    print(
        "Cost savings percentage:",
        round(savings_percentage, 2)
    )

    # ---------------------------------
    # 6. Prepare XGBoost for SHAP
    # ---------------------------------

    print("\nPreparing SHAP explanations...")

    if best_name == "XGBoost Weighted":

        shap_pipeline = best_pipeline

        explanation_note = (
            "SHAP explains the selected "
            "production XGBoost classifier."
        )

    else:

        shap_pipeline = clone(
            models["XGBoost Weighted"]
        )

        shap_pipeline.fit(X, y)

        explanation_note = (
            "The selected production model is "
            f"{best_name}. SHAP explanations "
            "are generated for a separately "
            "trained XGBoost classifier as "
            "required by the assessment. "
            "They do not explain the production "
            "classifier directly."
        )

    shap_model = (
        shap_pipeline.named_steps["model"]
    )

    transformed_test = (
        shap_pipeline[:-1].transform(
            X_test
        )
    )

    if hasattr(
        transformed_test, "toarray"
    ):
        transformed_test = (
            transformed_test.toarray()
        )

    feature_names = (
        shap_pipeline
        .named_steps["preprocessor"]
        .get_feature_names_out()
    )

    transformed_df = pd.DataFrame(
        transformed_test,
        columns=feature_names
    )

    shap_probabilities = (
        shap_pipeline.predict_proba(
            X_test
        )[:, 1]
    )

    # ---------------------------------
    # 7. Global SHAP importance
    # ---------------------------------

    explainer = shap.TreeExplainer(
        shap_model,
        model_output="raw"
    )

    shap_values = np.asarray(
        explainer.shap_values(
            transformed_df
        )
    )

    assert shap_values.shape == (
        len(X_test),
        len(feature_names)
    )

    base_value = float(
        np.asarray(
            explainer.expected_value
        ).reshape(-1)[0]
    )

    global_importance = pd.DataFrame({
        "Feature": feature_names,
        "Mean absolute SHAP":
            np.abs(shap_values).mean(axis=0)
    }).sort_values(
        "Mean absolute SHAP",
        ascending=False
    )

    top_five = global_importance.head(5)

    print("\nGLOBAL SHAP TOP FIVE")

    print(
        top_five.to_string(index=False)
    )

    # ---------------------------------
    # 8. SHAP additivity verification
    # ---------------------------------

    raw_margins = shap_model.predict(
        transformed_test,
        output_margin=True
    )

    reconstructed = (
        base_value +
        shap_values.sum(axis=1)
    )

    max_error = float(
        np.max(
            np.abs(
                reconstructed - raw_margins
            )
        )
    )

    np.testing.assert_allclose(
        reconstructed,
        raw_margins,
        atol=1e-4,
        rtol=0
    )

    print(
        "Maximum SHAP additivity error:",
        max_error
    )

    print("SHAP additivity assertion passed.")

    # ---------------------------------
    # 9. Local SHAP explanations
    # ---------------------------------

    sorted_indices = np.argsort(
        shap_probabilities,
        kind="stable"
    )

    selected_orders = {
        "Highest risk":
            sorted_indices[-1],
        "Median risk":
            sorted_indices[len(sorted_indices)//2],
        "Lowest risk":
            sorted_indices[0]
    }

    local_summary = []
    local_contributions = []
    explanations = []

    for label, index in selected_orders.items():

        index = int(index)

        order_id = int(
            test.iloc[index]["order_id"]
        )

        probability = float(
            shap_probabilities[index]
        )

        contributions = shap_values[index]

        top_indices = np.argsort(
            np.abs(contributions)
        )[::-1][:3]

        local_summary.append({
            "Risk group": label,
            "Order ID": order_id,
            "Actual cancelled":
                int(y_test.iloc[index]),
            "Probability": probability,
            "Base value": base_value,
            "SHAP sum":
                float(contributions.sum()),
            "Raw margin":
                float(raw_margins[index]),
            "Reconstructed margin":
                float(reconstructed[index])
        })

        reasons = []

        for feature_index in top_indices:

            feature = feature_names[
                feature_index
            ]

            contribution = float(
                contributions[feature_index]
            )

            direction = (
                "Increases risk"
                if contribution > 0
                else "Decreases risk"
                if contribution < 0
                else "No effect"
            )

            local_contributions.append({
                "Risk group": label,
                "Order ID": order_id,
                "Feature": feature,
                "Transformed value": float(
                    transformed_test[
                        index, feature_index
                    ]
                ),
                "SHAP contribution":
                    contribution,
                "Direction": direction
            })

            readable_feature = (
                feature.replace("num__", "")
                .replace("cat__", "")
                .replace("_", " ")
            )

            reasons.append(
                f"{readable_feature}: "
                f"{direction.lower()} "
                f"({contribution:+.4f})"
            )

        explanations.append(
            f"- **{label}, order {order_id}:** "
            f"The estimated cancellation score "
            f"is {probability:.2%}. "
            + "; ".join(reasons)
            + "."
        )

    local_table = pd.DataFrame(
        local_summary
    )

    contribution_table = pd.DataFrame(
        local_contributions
    )

    print("\nLOCAL SHAP EXPLANATIONS")

    print(
        local_table.to_string(index=False)
    )

    print(
        contribution_table.to_string(
            index=False
        )
    )

    # ---------------------------------
    # 10. Save final model
    # ---------------------------------

    Path("models").mkdir(exist_ok=True)

    model_path = Path(
        "models/cancel_pipeline.joblib"
    )

    joblib.dump(
        best_pipeline,
        model_path,
        compress=3
    )

    model_size = (
        model_path.stat().st_size / 1e6
    )

    assert model_size < 25, (
        "Model exceeds 25 MB"
    )

    model_hash = hashlib.sha256(
        model_path.read_bytes()
    ).hexdigest()

    threshold_path = Path(
        "models/cancel_threshold.json"
    )

    threshold_data = {
        "threshold": best_threshold,
        "model": best_name,
        "false_negative_cost_inr": 120,
        "false_positive_cost_inr": 15,
        "selection_method":
            "Stratified five-fold training OOF",
        "random_state": 42,
        "oof_cost_per_1000":
            float(
                best_oof[
                    "Cost per 1000 orders"
                ]
            )
    }

    threshold_path.write_text(
        json.dumps(
            threshold_data,
            indent=4
        ) + "\n",
        encoding="utf-8"
    )

    # ---------------------------------
    # 11. Verify saved artifacts
    # ---------------------------------

    loaded_pipeline = joblib.load(
        model_path
    )

    loaded_threshold = json.loads(
        threshold_path.read_text(
            encoding="utf-8"
        )
    )["threshold"]

    assert loaded_threshold == best_threshold

    original_probabilities = (
        best_pipeline.predict_proba(
            X_test.head(5)
        )[:, 1]
    )

    loaded_probabilities = (
        loaded_pipeline.predict_proba(
            X_test.head(5)
        )[:, 1]
    )

    np.testing.assert_allclose(
        original_probabilities,
        loaded_probabilities,
        atol=1e-9,
        rtol=0
    )

    np.testing.assert_array_equal(
        original_probabilities >= best_threshold,
        loaded_probabilities >= loaded_threshold
    )

    assert (
        loaded_pipeline.steps[0][0]
        == "features"
    )

    print("\nModel reload assertion passed.")
    print("Threshold reload assertion passed.")

    # ---------------------------------
    # 12. Generate final report
    # ---------------------------------

    report_path = Path(
        "reports/partB_cancel_risk.md"
    )

    if not report_path.exists():

        raise FileNotFoundError(
            "Run scripts/partB_cancel.py first."
        )

    marker = "<!-- COMMIT 9 RESULTS -->"

    existing_report = (
        report_path.read_text(
            encoding="utf-8"
        ).split(marker)[0].rstrip()
    )

    oof_comparison = pd.DataFrame([
        default_oof,
        best_oof
    ])

    report = [

        marker,

        "## 6. Business-Cost Threshold Optimisation",

        "False negative cost: INR 120. "
        "False positive cost: INR 15.",

        "Cost per 1000 orders = "
        "1000 * (120 * FN + 15 * FP) / N.",

        "The threshold is selected using "
        "out-of-fold training probabilities "
        "from stratified five-fold CV.",

        comparison.to_markdown(index=False),

        f"- Selected model: {best_name}",
        "- Threshold range: 0.05 to 0.95",
        "- Threshold step: 0.01",
        f"- Thresholds evaluated: {len(sweep_table)}",
        f"- Optimal threshold: {best_threshold:.2f}",

        "### Training OOF Policy Comparison",

        oof_comparison.to_markdown(index=False),

        "### Complete Threshold Sweep",

        sweep_table.to_markdown(index=False),

        "### Held-out Test Comparison",

        test_comparison.to_markdown(index=False),

        f"- Default test cost: INR {default_cost:.2f}",
        f"- Optimised test cost: INR {optimised_cost:.2f}",
        f"- Test cost savings: INR {savings:.2f}",
        f"- Test savings percentage: "
        f"{savings_percentage:.2f}%",

        "The threshold was fixed before test "
        "evaluation. Test savings are not guaranteed "
        "because training and test distributions "
        "can differ.",

        "## 7. SHAP Explainability",

        explanation_note,

        "### Global Feature Importance",

        top_five.to_markdown(index=False),

        "Global importance is measured using "
        "mean absolute SHAP values across "
        "the test orders.",

        "### Local Risk Explanations",

        local_table.to_markdown(index=False),

        contribution_table.to_markdown(
            index=False
        ),

        *explanations,

        "Positive SHAP contributions increase "
        "the raw cancellation log-odds, while "
        "negative contributions decrease them. "
        "These are model associations, not "
        "proof of causation.",

        "### SHAP Additivity Verification",

        f"- Base value: {base_value:.8f}",
        f"- Maximum absolute error: {max_error:.10f}",
        "- Required tolerance: 0.0001",
        "- Additivity assertion: Passed",

        "## 8. Saved Cancellation Model",

        f"- Selected model: {best_name}",
        f"- Pipeline: `{model_path.as_posix()}`",
        f"- Threshold: `{threshold_path.as_posix()}`",
        f"- Model size: {model_size:.4f} MB",
        f"- SHA-256: `{model_hash}`",
        f"- Decision threshold: {best_threshold:.2f}",
        f"- Test PR-AUC: "
        f"{optimised_result['PR-AUC']:.6f}",
        f"- Test ROC-AUC: "
        f"{optimised_result['ROC-AUC']:.6f}",

        "- Five-row probability reload assertion: Passed",
        "- Threshold reload assertion: Passed",
        "- Prediction flag reload assertion: Passed",

        "The pipeline contains shared feature "
        "engineering, preprocessing and the "
        "selected classifier.",

        "Class-weighted and oversampled models "
        "may produce poorly calibrated probabilities. "
        "The scores should be treated as risk "
        "estimates rather than guaranteed "
        "cancellation probabilities.",

        "Never load Joblib artifacts from "
        "untrusted sources."
    ]

    report_path.write_text(
        existing_report
        + "\n\n"
        + "\n\n".join(report)
        + "\n",
        encoding="utf-8"
    )

    # ---------------------------------
    # 13. Final terminal output
    # ---------------------------------

    print("\nFINAL CANCELLATION RESULTS")

    print("Selected model:", best_name)
    print("Optimal threshold:", best_threshold)

    print(
        "Test PR-AUC:",
        optimised_result["PR-AUC"]
    )

    print(
        "Test ROC-AUC:",
        optimised_result["ROC-AUC"]
    )

    print(
        "Default recall:",
        default_result["Recall"]
    )

    print(
        "Optimised recall:",
        optimised_result["Recall"]
    )

    print(
        "Optimised precision:",
        optimised_result["Precision"]
    )

    print("Default cost:", default_cost)
    print("Optimised cost:", optimised_cost)
    print("Cost savings:", savings)
    print("Model size:", model_size, "MB")
    print("SHA-256:", model_hash)
    print("SHAP maximum error:", max_error)

    print(
        "PR-AUC release gate:",
        optimised_result["PR-AUC"]
        >= 2 * y_test.mean()
    )

    print("All numerical assertions passed.")
    print("Cancellation report updated successfully.")


if __name__ == "__main__":
    main()