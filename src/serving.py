"""Shared artefact loading and exact training/serving inputs."""
from pathlib import Path
import hashlib
import json
import joblib
import numpy as np
import pandas as pd

RAW_FEATURES = [
    "restaurant_id", "order_ts", "city", "items", "order_value_inr",
    "distance_km", "prep_time_min", "rider_load", "weather",
    "payment_mode", "promo_used",
]
ROOT = Path(__file__).resolve().parents[1]


def load_artifacts():
    # Joblib can execute code. Load only your own trusted artefacts.
    models, versions = {}, {}
    for name in ("eta", "cancel"):
        path = ROOT / "models" / f"{name}_pipeline.joblib"
        pipeline = joblib.load(path)
        assert pipeline.steps[0][1].func.__name__ == "build_features", (
            f"{name} pipeline must start with the original build_features transformer")
        assert "freq_counts" in pipeline.steps[0][1].kw_args
        models[name] = pipeline
        versions[name] = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    info = json.loads((ROOT / "models/cancel_threshold.json").read_text(encoding="utf-8"))
    threshold = float(info["threshold"])
    assert 0 <= threshold <= 1
    return models, versions, threshold


def feature_names(pipeline):
    return list(pipeline.named_steps["preprocessor"].get_feature_names_out())


def features_in(pipeline):
    return pipeline.steps[0][1].transform


def columns_used(pipeline):
    return list(pipeline.named_steps["preprocessor"].feature_names_in_)


def prepared(pipeline, raw):
    # Never run SMOTE or refit the transformers during inference.
    engineered = features_in(pipeline)(raw)
    values = pipeline.named_steps["preprocessor"].transform(engineered)
    if hasattr(values, "toarray"):
        values = values.toarray()
    return np.asarray(values, dtype=float)


def raw_inputs(frame):
    return frame[RAW_FEATURES].copy()


def eligible(frame):
    return frame.dropna(subset=RAW_FEATURES)


def payload(row):
    return json.loads(row[RAW_FEATURES].to_json())


def eta_quality():
    # A global evaluation-quality proxy, not calibrated per-order confidence.
    try:
        exp = pd.read_csv(ROOT / "experiments/experiment_log.csv")
        score = float(exp.loc[exp.run_id == "FINAL", "test_r2"].iloc[0])
        if np.isfinite(score):
            return float(np.clip(score, 0, 1))
    except (OSError, KeyError, ValueError, IndexError):
        pass
    return None
