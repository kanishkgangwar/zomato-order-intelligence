import hashlib
import json

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.model_selection import (
    KFold,
    cross_val_score
)
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)


CV = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


def rmse(y_true, y_pred):

    return float(np.sqrt(
        mean_squared_error(y_true, y_pred)
    ))


def file_hash(path):

    with open(path, "rb") as file:
        return hashlib.sha256(
            file.read()
        ).hexdigest()


def evaluate_candidate(
    name, pipeline, X, y,
    X_fit, y_fit, X_val, y_val,
    data_version, run_id, params=None
):

    scores = -cross_val_score(
        pipeline,
        X,
        y,
        cv=CV,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
        error_score="raise"
    )

    fitted = clone(pipeline)

    fitted.fit(X_fit, y_fit)

    predictions = fitted.predict(X_val)

    result = {
        "run_id": run_id,
        "model": name,
        "data_version": data_version,
        "params_json": json.dumps(
            params or {},
            default=str
        ),
        "cv_rmse_mean": float(scores.mean()),
        "cv_rmse_std": float(scores.std()),
        "val_rmse": rmse(y_val, predictions),
        "test_rmse": None,
        "test_mae": None,
        "test_r2": None,
        "notes": "Training-only model selection"
    }

    return result


def residual_analysis(test, predictions):

    result = test.copy()

    result["prediction"] = predictions

    result["residual"] = (
        result["delivery_time_min"] -
        result["prediction"]
    )

    result["distance_band"] = pd.cut(
        result["distance_km"],
        bins=[0, 3, 7, np.inf],
        labels=["short", "medium", "long"]
    ).astype(object)

    result["distance_band"] = (
        result["distance_band"]
        .fillna("distance missing")
    )

    def summarize(column):

        rows = []

        for name, group in result.groupby(column):

            rows.append({
                column: name,
                "orders": len(group),
                "RMSE": rmse(
                    group["delivery_time_min"],
                    group["prediction"]
                ),
                "Residual mean":
                    group["residual"].mean(),
                "Residual std":
                    group["residual"].std()
            })

        return pd.DataFrame(rows)

    return (
        result,
        summarize("city"),
        summarize("distance_band")
    )