import argparse
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, mean_squared_error
from src.serving import load_artifacts, raw_inputs, RAW_FEATURES, prepared, feature_names


def data_gate(train, models, minority_floor=0.05):
    reasons = []
    if set(RAW_FEATURES) - set(train.columns):
        return False, ["Missing required raw inputs"]
    if raw_inputs(train).shape[1] != len(RAW_FEATURES):
        reasons.append("Raw feature count differs from expected 11")
    y = train["cancelled"]
    if y.isna().any() or set(y.unique()) != {0, 1}:
        reasons.append("cancelled must contain both binary labels with no missing target")
    elif y.value_counts(normalize=True).min() < minority_floor:
        reasons.append(f"Minority-class share below {minority_floor:.1%}")
    const = [c for c in RAW_FEATURES if train[c].nunique(dropna=True) <= 1]
    if const:
        reasons.append("Constant raw feature(s): " + ", ".join(const))
    for name, pipeline in models.items():
        try:
            matrix = prepared(pipeline, raw_inputs(train))
            expected = int(pipeline.steps[-1][1].n_features_in_)
            names = feature_names(pipeline)
            if matrix.shape[1] != expected or len(names) != expected:
                reasons.append(f"{name}: encoded feature count {matrix.shape[1]} != fitted count {expected}")
            if not np.isfinite(matrix).all():
                reasons.append(f"{name}: missing or infinite values after preprocessing")
            else:
                fixed = np.flatnonzero(np.ptp(matrix, axis=0) == 0)
                if fixed.size:
                    reasons.append(f"{name}: constant transformed inputs " +
                                   ", ".join(names[i] for i in fixed))
            print(f"{name}: transformed count {matrix.shape[1]}, expected {expected}")
        except Exception as exc:
            reasons.append(f"{name}: preprocessing failed ({type(exc).__name__})")
    return not reasons, reasons


def evaluate_models(train, test, models, threshold):
    y_eta = test.delivery_time_min
    y_cancel = test.cancelled
    raw = raw_inputs(test)
    eta = np.asarray(models["eta"].predict(raw), dtype=float)
    p = np.asarray(models["cancel"].predict_proba(raw)[:, 1], dtype=float)
    labels = (p >= threshold).astype(int)
    baseline = float(np.sqrt(mean_squared_error(y_eta, np.full(len(test), train.delivery_time_min.mean()))))
    errors = []
    if not np.isfinite(eta).all():
        errors.append("ETA contains NaN or infinity")
        rmse = float("inf")
    else:
        rmse = float(np.sqrt(mean_squared_error(y_eta, eta)))
    if rmse > 0.7 * baseline:
        errors.append("ETA RMSE is not at least 30% below mean baseline")
    if not np.isfinite(p).all() or not ((p >= 0) & (p <= 1)).all():
        errors.append("Cancel probabilities invalid")
        ap = float("nan")
    else:
        ap = float(average_precision_score(y_cancel, p))
        if ap < 2 * y_cancel.mean():
            errors.append("Cancel PR-AUC (average precision) below twice positive rate")
    print(f"ETA baseline RMSE {baseline:.6f}; model RMSE {rmse:.6f}; target <= {0.7*baseline:.6f}")
    print(f"Cancellation AP {ap:.6f}; required >= {2*y_cancel.mean():.6f}")
    return (not errors, errors), eta, labels, p


def output_gate(eta, labels, probs):
    errors = []
    if not np.isin(labels, [0, 1]).all():
        errors.append("Invalid cancellation labels")
    if not np.isfinite(eta).all() or not (eta > 0).all():
        errors.append("ETA predictions must be finite and positive")
    if not np.isfinite(probs).all() or not ((0 <= probs)&(probs <= 1)).all():
        errors.append("Cancellation probabilities invalid")
    return not errors, errors


def main(fail=False, minority=0.05):
    models, _, threshold = load_artifacts()
    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")
    checked = train.copy()
    if fail:
        checked["items"] = 1
        print("Deliberate negative test: items set to 1 in memory only.")
    quality = data_gate(checked, models, minority)
    model_gate, eta, labels, probs = evaluate_models(train, test, models, threshold)
    results = {"data-quality": quality, "model": model_gate,
               "output": output_gate(eta, labels, probs)}
    for name, (passed, reasons) in results.items():
        print(f"{name}: {'PASS' if passed else 'FAIL'} — " +
              ("; ".join(reasons) if reasons else "all checks met"))
    print("A configurable minority floor avoids impossible gates for naturally rare events while checking adequate positive support.")
    return 0 if all(ok for ok, reasons in results.values()) else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fail", action="store_true")
    parser.add_argument("--minority-floor", type=float, default=.05)
    args = parser.parse_args()
    assert 0 <= args.minority_floor <= .5
    sys.exit(main(args.fail, args.minority_floor))
