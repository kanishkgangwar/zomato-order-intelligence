from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd
import joblib

from sklearn.base import clone
from sklearn.linear_model import (
    LinearRegression, Ridge, Lasso, ElasticNet
)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    RandomizedSearchCV
)
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, r2_score

from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.features import make_pipeline, CATEGORICAL_FEATURES
from src.eta_model import (
    CV,
    rmse,
    file_hash,
    residual_analysis
)


def main():

    train = pd.read_csv("data/train.csv")

    X = train.drop(columns=["delivery_time_min"])
    y = train["delivery_time_min"]

    freq_counts = (
        train["restaurant_id"]
        .value_counts()
        .to_dict()
    )

    data_version = file_hash("data/train.csv")

    X_fit, X_val, y_fit, y_val = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42
    )

    log_path = Path("experiments/experiment_log.csv")

    old_log = pd.read_csv(log_path)

    # Keep Commit 6 experiments only
    old_log = old_log[
        old_log["run_id"].str.match(r"^RUN_\d+$")
    ].copy()

    assert len(old_log) >= 12
    assert old_log["data_version"].eq(data_version).all()

    runs = old_log.to_dict("records")
    candidates = {}

    factories = {
        "Linear Regression": LinearRegression,
        "KNN": KNeighborsRegressor,
        "Ridge": Ridge,
        "Lasso": Lasso,
        "ElasticNet": ElasticNet
    }

    # Reconstruct Commit 6 candidates
    for row in runs:

        params = json.loads(row["params_json"])

        if row["model"] in ["Lasso", "ElasticNet"]:
            params["max_iter"] = 20000

        model = factories[row["model"]](**params)

        candidates[row["run_id"]] = make_pipeline(
            model, freq_counts, linear=True
        )

    def record_search(search, model_name, prefix):

        results = search.cv_results_

        for i, params in enumerate(results["params"]):

            pipeline = clone(search.estimator)
            pipeline.set_params(**params)

            pipeline.fit(X_fit, y_fit)

            val_predictions = pipeline.predict(X_val)

            run_id = f"{prefix}_{i+1:03d}"

            runs.append({
                "run_id": run_id,
                "model": model_name,
                "data_version": data_version,
                "params_json": json.dumps(
                    params, default=str
                ),
                "cv_rmse_mean":
                    -float(results["mean_test_score"][i]),
                "cv_rmse_std":
                    float(results["std_test_score"][i]),
                "val_rmse":
                    rmse(y_val, val_predictions),
                "test_rmse": None,
                "test_mae": None,
                "test_r2": None,
                "notes": "Training-only hyperparameter search"
            })

            candidates[run_id] = clone(pipeline)

    # -----------------------------------
    # 1. Exhaustive grid search: Ridge
    # -----------------------------------

    print("\nRunning Ridge grid search...")

    ridge_search = GridSearchCV(
        estimator=make_pipeline(
            Ridge(), freq_counts, linear=True
        ),
        param_grid={
            "model__alpha":
                np.logspace(-4, 2, 8).tolist()
        },
        scoring="neg_root_mean_squared_error",
        cv=CV,
        n_jobs=-1,
        refit=False,
        error_score="raise"
    )

    ridge_search.fit(X, y)

    record_search(
        ridge_search, "Ridge Grid Search", "GRID"
    )

    # -----------------------------------
    # 2. Random Forest randomised search
    # -----------------------------------

    print("\nRunning Random Forest search...")

    rf_search = RandomizedSearchCV(
        estimator=make_pipeline(
            RandomForestRegressor(
                random_state=42,
                bootstrap=True,
                oob_score=True,
                n_jobs=1
            ),
            freq_counts,
            linear=False
        ),
        param_distributions={
            "model__n_estimators": [80, 120, 160],
            "model__max_depth": [8, 12, 16],
            "model__min_samples_leaf": [5, 10, 15],
            "model__max_features": [0.7, 1.0]
        },
        n_iter=20,
        scoring="neg_root_mean_squared_error",
        cv=CV,
        random_state=42,
        n_jobs=2,
        refit=False,
        error_score="raise"
    )

    rf_search.fit(X, y)

    record_search(
        rf_search, "Random Forest", "RF"
    )

    # -----------------------------------
    # 3. Random Forest OOB and importance
    # -----------------------------------

    rf_rows = [
        r for r in runs
        if r["model"] == "Random Forest"
    ]

    best_rf_row = min(
        rf_rows,
        key=lambda r: r["cv_rmse_mean"]
    )

    rf = clone(candidates[best_rf_row["run_id"]])
    rf.fit(X_fit, y_fit)

    rf_model = rf.named_steps["model"]

    rf_oob = rf_model.oob_score_

    rf_val_r2 = r2_score(
        y_val, rf.predict(X_val)
    )

    feature_names = (
        rf.named_steps["preprocessor"]
        .get_feature_names_out()
    )

    impurity = pd.DataFrame({
        "Feature": feature_names,
        "Importance": rf_model.feature_importances_
    }).sort_values(
        "Importance", ascending=False
    ).head(5)

    transformed_val = rf[:-1].transform(X_val)

    permutation = permutation_importance(
        rf_model,
        transformed_val,
        y_val,
        scoring="neg_root_mean_squared_error",
        n_repeats=5,
        random_state=42,
        n_jobs=2
    )

    permutation_table = pd.DataFrame({
        "Feature": feature_names,
        "Importance": permutation.importances_mean
    }).sort_values(
        "Importance", ascending=False
    ).head(5)

    print("Random Forest OOB R2:", rf_oob)
    print("Random Forest validation R2:", rf_val_r2)

    # -----------------------------------
    # 4. XGBoost with early stopping
    # -----------------------------------

    print("\nTraining XGBoost with early stopping...")

    xgb_template = make_pipeline(
        XGBRegressor(
            random_state=42,
            n_estimators=500,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            n_jobs=2
        ),
        freq_counts,
        linear=False
    )

    xgb_preprocessing = clone(xgb_template[:-1])

    X_fit_transformed = (
        xgb_preprocessing.fit_transform(X_fit, y_fit)
    )

    X_val_transformed = (
        xgb_preprocessing.transform(X_val)
    )

    early_model = clone(
        xgb_template.named_steps["model"]
    )

    early_model.set_params(
        early_stopping_rounds=20
    )

    early_model.fit(
        X_fit_transformed,
        y_fit,
        eval_set=[(X_val_transformed, y_val)],
        verbose=False
    )

    best_iteration = early_model.best_iteration

    print("XGBoost best iteration:", best_iteration)

    # Fixed configurations for CV.
    # No early stopping inside cross-validation.

    xgb_search = GridSearchCV(
        estimator=xgb_template,
        param_grid={
            "model__n_estimators": [100, 200, 400],
            "model__max_depth": [3, 4]
        },
        scoring="neg_root_mean_squared_error",
        cv=CV,
        n_jobs=2,
        refit=False,
        error_score="raise"
    )

    xgb_search.fit(X, y)

    record_search(
        xgb_search, "XGBoost", "XGB"
    )

    # -----------------------------------
    # 5. Linear coefficient analysis
    # -----------------------------------

    linear = make_pipeline(
        LinearRegression(),
        freq_counts,
        linear=True
    )

    linear.fit(X, y)

    linear_names = (
        linear.named_steps["preprocessor"]
        .get_feature_names_out()
    )

    coefficients = pd.DataFrame({
        "Feature": linear_names,
        "Coefficient": linear.named_steps["model"].coef_
    })

    coefficients["Absolute coefficient"] = (
        coefficients["Coefficient"].abs()
    )

    top_coefficients = coefficients.sort_values(
        "Absolute coefficient",
        ascending=False
    ).head(3)

    encoder = (
        linear.named_steps["preprocessor"]
        .named_transformers_["cat"]
        .named_steps["encoder"]
    )

    baseline_categories = pd.DataFrame({
        "Feature": CATEGORICAL_FEATURES,
        "Baseline category": [
            categories[index]
            for categories, index in zip(
                encoder.categories_,
                encoder.drop_idx_
            )
        ]
    })

    # Full-rank check
    transformed = linear[:-1].transform(X)

    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    design = np.column_stack([
        np.ones(len(transformed)),
        transformed
    ])

    rank = np.linalg.matrix_rank(design)

    assert rank == design.shape[1]

    # -----------------------------------
    # 6. Lasso zero coefficients
    # -----------------------------------

    best_lasso_row = min(
        [r for r in runs if r["model"] == "Lasso"],
        key=lambda r: r["cv_rmse_mean"]
    )

    lasso = clone(
        candidates[best_lasso_row["run_id"]]
    )

    lasso.fit(X, y)

    lasso_names = (
        lasso.named_steps["preprocessor"]
        .get_feature_names_out()
    )

    zero_features = lasso_names[
        lasso.named_steps["model"].coef_ == 0
    ]

    # -----------------------------------
    # 7. Select final model using CV only
    # -----------------------------------

    best_row = min(
        runs,
        key=lambda r: r["cv_rmse_mean"]
    )

    final_pipeline = clone(
        candidates[best_row["run_id"]]
    )

    print("\nSelected model:", best_row["model"])
    print("Selected parameters:", best_row["params_json"])

    final_pipeline.fit(X, y)

    # -----------------------------------
    # 8. Final held-out test evaluation
    # -----------------------------------

    test = pd.read_csv("data/test.csv")

    X_test = test.drop(columns=["delivery_time_min"])
    y_test = test["delivery_time_min"]

    baseline_predictions = np.full(
        len(test), y.mean()
    )

    baseline_rmse = rmse(
        y_test, baseline_predictions
    )

    predictions = final_pipeline.predict(X_test)

    final_rmse = rmse(y_test, predictions)

    final_mae = mean_absolute_error(
        y_test, predictions
    )

    final_r2 = r2_score(y_test, predictions)

    improvement = (
        1 - final_rmse / baseline_rmse
    ) * 100

    # -----------------------------------
    # 9. Residual analysis
    # -----------------------------------

    residuals, city_table, distance_table = (
        residual_analysis(test, predictions)
    )

    # -----------------------------------
    # 10. Save model and verify
    # -----------------------------------

    Path("models").mkdir(exist_ok=True)

    model_path = Path(
        "models/eta_pipeline.joblib"
    )

    joblib.dump(
        final_pipeline,
        model_path,
        compress=3
    )

    model_size = model_path.stat().st_size / 1e6

    assert model_size < 25, "Model exceeds 25 MB"

    model_sha256 = file_hash(model_path)

    loaded = joblib.load(model_path)

    np.testing.assert_allclose(
        loaded.predict(X_test.head(5)),
        final_pipeline.predict(X_test.head(5)),
        atol=1e-9,
        rtol=0
    )

    # -----------------------------------
    # 11. Final experiment log
    # -----------------------------------

    final_row = best_row.copy()

    final_row.update({
        "run_id": "FINAL",
        "test_rmse": final_rmse,
        "test_mae": final_mae,
        "test_r2": final_r2,
        "notes": (
            "Selected by training CV and refitted "
            "on the complete training set"
        )
    })

    runs.append(final_row)

    experiment_log = pd.DataFrame(runs)

    metric_columns = [
        "test_rmse", "test_mae", "test_r2"
    ]

    assert (
        experiment_log["run_id"] == "FINAL"
    ).sum() == 1

    assert experiment_log.loc[
        experiment_log["run_id"] != "FINAL",
        metric_columns
    ].isna().all().all()

    experiment_log.to_csv(
        log_path, index=False
    )

    # -----------------------------------
    # 12. Report generation
    # -----------------------------------

    comparison = (
        experiment_log[
            experiment_log["run_id"] != "FINAL"
        ]
        .sort_values("cv_rmse_mean")
        .groupby("model")
        .head(1)
    )

    display_columns = [
        "model",
        "params_json",
        "cv_rmse_mean",
        "cv_rmse_std",
        "val_rmse"
    ]

    knn_table = old_log[
        old_log["model"] == "KNN"
    ][display_columns]

    regularisation = old_log[
        old_log["model"].isin(
            ["Ridge", "Lasso", "ElasticNet"]
        )
    ][display_columns]

    worst_city = city_table.loc[
        city_table["RMSE"].idxmax(), "city"
    ]

    worst_band = distance_table.loc[
        distance_table["RMSE"].idxmax(),
        "distance_band"
    ]

    band_std = distance_table.set_index(
        "distance_band"
    )["Residual std"]

    spread = (
        "Residual spread increases from short to long distances."
        if band_std["long"] > band_std["short"]
        else
        "Residual spread does not increase from short to long distances."
    )

    leakage = pd.DataFrame([
        ["order_id", "Unique identifier"],
        ["customer_id", "Raw identifier excluded"],
        ["restaurant_id", "Frequency encoded and joined"],
        ["order_ts", "Replaced by time features"],
        ["delivery_time_min", "Prediction target"],
        ["cancelled", "Future order outcome"],
        ["refund_issued", "Post-order leakage"],
        ["is_value_outlier", "Derived flag not required"]
    ], columns=["Excluded raw column", "Reason"])

    report = [

        "# Part B Stage 1 - ETA Regression",

        "## 1. Problem Framing",

        "The objective is to predict delivery time "
        "in minutes using regression. RMSE is the "
        "primary evaluation metric.",

        f"- Baseline RMSE: {baseline_rmse:.6f} minutes",
        "- Required RMSE reduction: 30 percent",
        f"- Maximum target RMSE: {baseline_rmse*0.7:.6f}",

        "## 2. Feature Engineering and Leakage",

        leakage.to_markdown(index=False),

        "Preparation time is retained as an estimated "
        "kitchen preparation time available at prediction "
        "time. Rider load represents the current workload.",

        "Restaurant frequencies are calculated from "
        "training orders only and stored inside the "
        "FunctionTransformer. They do not use the target.",

        "Imputation, scaling and one-hot encoding "
        "are fitted inside each cross-validation pipeline.",

        f"- Linear design matrix rank: {rank}",
        f"- Design matrix columns: {design.shape[1]}",

        "### One-hot Baseline Categories",

        baseline_categories.to_markdown(index=False),

        "## 3. Linear Regression and KNN",

        knn_table.to_markdown(index=False),

        "### Three Largest Linear Coefficients",

        top_coefficients.to_markdown(index=False),

        "Numeric coefficients represent changes in "
        "predicted minutes per one training standard "
        "deviation of the feature. Dummy coefficients "
        "represent differences from the baseline category.",

        "## 4. Regularisation",

        regularisation.to_markdown(index=False),

        f"- Selected Lasso parameters: "
        f"{best_lasso_row['params_json']}",

        f"- Zero coefficients: {len(zero_features)}",

        "- Zeroed features: " +
        (", ".join(zero_features) or "None"),

        "Lasso uses an L1 penalty that can set "
        "coefficients exactly to zero. Ridge uses an "
        "L2 penalty that generally shrinks coefficients "
        "without setting them exactly to zero.",

        "## 5. Tree Ensembles",

        f"- Random Forest OOB R2: {rf_oob:.6f}",
        f"- Random Forest validation R2: {rf_val_r2:.6f}",
        f"- XGBoost best iteration: {best_iteration}",

        "### Random Forest Impurity Importance",

        impurity.to_markdown(index=False),

        "### Random Forest Permutation Importance",

        permutation_table.to_markdown(index=False),

        "Impurity importance measures training split "
        "improvements, while permutation importance "
        "measures validation performance degradation. "
        "Correlated features can affect both rankings.",

        "## 6. Validation and Model Selection",

        "Five-fold shuffled cross-validation uses seed 42. "
        "A fixed 80/20 training-validation split uses "
        "the same seed. Test data is not used for selection.",

        "Ridge uses exhaustive grid search and Random "
        "Forest uses 20 randomised configurations.",

        "XGBoost early stopping is performed separately "
        "from cross-validation. Fixed tree counts are "
        "used for cross-validated XGBoost candidates.",

        comparison[display_columns].to_markdown(
            index=False
        ),

        f"- Training data SHA-256: `{data_version}`",
        f"- Total experiment rows: {len(experiment_log)}",
        f"- Selected model: {best_row['model']}",
        f"- Selected parameters: {best_row['params_json']}",

        "## 7. Final Test Evaluation",

        f"- RMSE: {final_rmse:.6f} minutes",
        f"- MAE: {final_mae:.6f} minutes",
        f"- R2: {final_r2:.6f}",
        f"- RMSE reduction: {improvement:.2f}%",
        f"- Success criterion met: {improvement >= 30}",

        f"- Residual mean: "
        f"{residuals['residual'].mean():.6f}",

        f"- Residual standard deviation: "
        f"{residuals['residual'].std():.6f}",

        "### City-wise Residual Analysis",

        city_table.to_markdown(index=False),

        "### Distance-wise Residual Analysis",

        "Short: up to 3 km; medium: above 3 to 7 km; "
        "long: above 7 km. Missing distances are "
        "reported separately.",

        distance_table.to_markdown(index=False),

        spread,

        f"The mean absolute prediction error is "
        f"{final_mae:.2f} minutes.",

        f"The highest city RMSE occurs in {worst_city}. "
        f"The least reliable distance group is {worst_band}.",

        "The model is trained on synthetic data and "
        "may not generalise to real delivery conditions. "
        "ETA estimates should communicate uncertainty, "
        "particularly for groups with larger errors.",

        "## 8. Saved Model",

        f"- Model: `{model_path.as_posix()}`",
        f"- Size: {model_size:.4f} MB",
        f"- SHA-256: `{model_sha256}`",
        "- Five-row reload prediction assertion: Passed",

        "Never load a Joblib model from an untrusted source."
    ]

    Path("reports").mkdir(exist_ok=True)

    Path("reports/partB_eta_model.md").write_text(
        "\n\n".join(report) + "\n",
        encoding="utf-8"
    )

    print("\nFINAL ETA RESULTS")
    print("Selected model:", best_row["model"])
    print("Baseline RMSE:", baseline_rmse)
    print("Final RMSE:", final_rmse)
    print("Final MAE:", final_mae)
    print("Final R2:", final_r2)
    print("RMSE improvement:", improvement, "%")
    print("Success criterion met:", improvement >= 30)
    print("Model size:", model_size, "MB")
    print("SHA-256:", model_sha256)
    print("Experiment rows:", len(experiment_log))
    print("Model reload assertion passed.")
    print("ETA report generated successfully.")


if __name__ == "__main__":
    main()