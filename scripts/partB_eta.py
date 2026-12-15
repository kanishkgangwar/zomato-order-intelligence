from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd

from sklearn.linear_model import (
    LinearRegression,
    Ridge,
    Lasso,
    ElasticNet
)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.features import make_pipeline
from src.eta_model import (
    evaluate_candidate,
    file_hash,
    rmse
)


def main():

    train = pd.read_csv("data/train.csv")

    X = train.drop(
        columns=["delivery_time_min"]
    )

    y = train["delivery_time_min"]

    freq_counts = (
        train["restaurant_id"]
        .value_counts()
        .to_dict()
    )

    data_version = file_hash(
        "data/train.csv"
    )

    # One fixed ETA validation split
    X_fit, X_val, y_fit, y_val = (
        train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42
        )
    )

    runs = []
    candidates = {}

    def run(name, model, params=None,
            linear=True):

        pipeline = make_pipeline(
            model,
            freq_counts,
            linear=linear
        )

        run_id = f"RUN_{len(runs)+1:03d}"

        result = evaluate_candidate(
            name,
            pipeline,
            X, y,
            X_fit, y_fit,
            X_val, y_val,
            data_version,
            run_id,
            params
        )

        runs.append(result)
        candidates[run_id] = pipeline

        print(
            run_id,
            name,
            "CV RMSE:",
            round(result["cv_rmse_mean"], 4)
        )

    # Linear regression
    run(
        "Linear Regression",
        LinearRegression()
    )

    # KNN: odd values from 3 to 31
    for k in range(3, 32, 2):

        run(
            "KNN",
            KNeighborsRegressor(
                n_neighbors=k
            ),
            {"n_neighbors": k}
        )

    # Logarithmic regularisation grid
    alphas = np.logspace(-4, 2, 8)

    for alpha in alphas:

        run(
            "Ridge",
            Ridge(alpha=float(alpha)),
            {"alpha": float(alpha)}
        )

        run(
            "Lasso",
            Lasso(
                alpha=float(alpha),
                max_iter=20000
            ),
            {"alpha": float(alpha)}
        )

        run(
            "ElasticNet",
            ElasticNet(
                alpha=float(alpha),
                l1_ratio=0.5,
                max_iter=20000
            ),
            {
                "alpha": float(alpha),
                "l1_ratio": 0.5
            }
        )

    # Check linear design matrix rank
    linear_pipeline = candidates["RUN_001"]

    linear_pipeline.fit(X, y)

    transformed = (
        linear_pipeline[:-1].transform(X)
    )

    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    design = np.column_stack([
        np.ones(len(transformed)),
        transformed
    ])

    rank = np.linalg.matrix_rank(design)

    print("Design matrix rank:", rank)
    print("Design matrix columns:", design.shape[1])

    assert rank == design.shape[1], (
        "Linear design matrix is rank deficient"
    )

    # Save experiment results
    log = pd.DataFrame(runs)

    Path("experiments").mkdir(exist_ok=True)

    log.to_csv(
        "experiments/experiment_log.csv",
        index=False
    )

    best_models = (
        log.sort_values("cv_rmse_mean")
        .groupby("model")
        .first()
        .reset_index()
    )

    print("\nBest configuration per family:")
    print(best_models[
        [
            "model",
            "params_json",
            "cv_rmse_mean",
            "val_rmse"
        ]
    ].to_string(index=False))

    print("\nTotal experiments:", len(log))

    print(
        "Feature engineering and linear "
        "model experiments completed."
    )


if __name__ == "__main__":
    main()