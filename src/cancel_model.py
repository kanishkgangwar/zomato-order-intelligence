import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score
)

from sklearn.preprocessing import FunctionTransformer

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

from xgboost import XGBClassifier

from src.features import (
    build_features,
    make_preprocessor,
    make_pipeline
)


CV = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


SCORING = {
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "pr_auc": "average_precision",
    "roc_auc": "roc_auc"
}


def make_classifiers(freq_counts, y):

    ratio = (
        (y == 0).sum() /
        (y == 1).sum()
    )

    models = {}

    # 1. Default logistic regression
    models["Logistic Default"] = make_pipeline(
        LogisticRegression(
            random_state=42
        ),
        freq_counts,
        linear=True
    )

    # 2. Class-weighted logistic regression
    models["Logistic Balanced"] = make_pipeline(
        LogisticRegression(
            class_weight="balanced",
            random_state=42
        ),
        freq_counts,
        linear=True
    )

    # 3. SMOTE inside cross-validation
    models["Logistic SMOTE"] = ImbPipeline([
        (
            "features",
            FunctionTransformer(
                build_features,
                kw_args={
                    "freq_counts": freq_counts
                }
            )
        ),
        (
            "preprocessor",
            make_preprocessor(linear=True)
        ),
        (
            "smote",
            SMOTE(random_state=42)
        ),
        (
            "model",
            LogisticRegression(
                random_state=42
            )
        )
    ])

    # 4. Class-weighted Random Forest
    models["Random Forest Balanced"] = make_pipeline(
        RandomForestClassifier(
            n_estimators=150,
            max_depth=10,
            min_samples_leaf=10,
            class_weight="balanced",
            random_state=42,
            n_jobs=2
        ),
        freq_counts,
        linear=False
    )

    # 5. XGBoost with positive-class weighting
    models["XGBoost Weighted"] = make_pipeline(
        XGBClassifier(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=float(ratio),
            eval_metric="logloss",
            random_state=42,
            n_jobs=2
        ),
        freq_counts,
        linear=False
    )

    return models


def classification_metrics(
    y_true, probabilities, threshold=0.5
):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    # Manual metric calculations
    precision = (
        tp / (tp + fp)
        if tp + fp else 0.0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn else 0.0
    )

    f1 = (
        2 * precision * recall /
        (precision + recall)
        if precision + recall else 0.0
    )

    # Verify against scikit-learn
    assert np.isclose(
        precision,
        precision_score(
            y_true, predictions,
            zero_division=0
        ),
        atol=1e-9,
        rtol=0
    )

    assert np.isclose(
        recall,
        recall_score(
            y_true, predictions,
            zero_division=0
        ),
        atol=1e-9,
        rtol=0
    )

    assert np.isclose(
        f1,
        f1_score(
            y_true, predictions,
            zero_division=0
        ),
        atol=1e-9,
        rtol=0
    )

    cost = (
        (120 * fn + 15 * fp) /
        len(y_true)
    ) * 1000

    return {
        "Threshold": threshold,
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "PR-AUC": average_precision_score(
            y_true, probabilities
        ),
        "ROC-AUC": roc_auc_score(
            y_true, probabilities
        ),
        "Cost per 1000 orders": cost
    }


def threshold_sweep(y_true, probabilities):

    rows = []

    for threshold in np.arange(5, 96) / 100:

        result = classification_metrics(
            y_true,
            probabilities,
            float(threshold)
        )

        rows.append(result)

    table = pd.DataFrame(rows)

    assert len(table) == 91

    best = table.sort_values(
        ["Cost per 1000 orders", "Threshold"]
    ).iloc[0]

    return table, float(best["Threshold"])