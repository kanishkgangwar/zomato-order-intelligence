import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

NUMERIC = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
WEATHER = ["clear", "rain", "heavy_rain", "missing"]


def psi_counts(expected, actual):
    e = np.asarray(expected, dtype=float)
    a = np.asarray(actual, dtype=float)
    e /= e.sum()
    a /= a.sum()
    e[e == 0] += 1e-4
    a[a == 0] += 1e-4
    return float(np.sum((a-e)*np.log(a/e)))


def numeric_drift(reference, actual):
    ref = reference.dropna().to_numpy(dtype=float)
    cur = actual.dropna().to_numpy(dtype=float)
    # Extend the outer edges to include out-of-support observations.
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, 11)))
    if len(edges) < 2:
        edges = np.array([-np.inf, np.inf])
    else:
        edges[0], edges[-1] = -np.inf, np.inf
    expected = np.histogram(ref, bins=edges)[0]
    observed = np.histogram(cur, bins=edges)[0]
    test = ks_2samp(ref, cur)
    return len(edges)-1, float(test.statistic), float(test.pvalue), psi_counts(expected, observed)


def weather_counts(s):
    counts = s.fillna("missing").value_counts().reindex(WEATHER, fill_value=0)
    assert counts.sum() == len(s)
    return counts.to_numpy()


def flag(psi):
    return "significant drift" if psi > .2 else "monitor" if psi >= .1 else "no drift"


def drift_table(reference, actual, used=None):
    rows = []
    for col in NUMERIC:
        n, stat, pval, psi = numeric_drift(reference[col], actual[col])
        rows.append(dict(feature=col, bins=n, KS=stat, p_value=pval, PSI=psi,
                         flag=flag(psi), model_use="model feature" if used is None or col in used else "not a model feature"))
    psi = psi_counts(weather_counts(reference.weather), weather_counts(actual.weather))
    rows.append(dict(feature="weather", bins=4, KS="N/A", p_value="N/A", PSI=psi, flag=flag(psi),
                     model_use="model feature" if used is None or "weather" in used else "not a model feature"))
    return pd.DataFrame(rows)


def shifted_copy(test):
    shifted = test.copy()
    shifted["distance_km"] += 4
    eligible = shifted.index[shifted.weather.fillna("missing") != "heavy_rain"]
    target = round(len(test)*.25)
    count = int((shifted.weather == "heavy_rain").sum())
    assert count <= target
    selected = np.random.default_rng(42).choice(eligible, size=target-count, replace=False)
    shifted.loc[selected, "weather"] = "heavy_rain"
    assert int((shifted.weather == "heavy_rain").sum()) == target
    return shifted


def run():
    from src.serving import load_artifacts, columns_used
    models, _, _ = load_artifacts()
    used = set().union(*(columns_used(p) for p in models.values()))
    reference = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")
    shifted = shifted_copy(test)
    print(f"Missing weather: train {reference.weather.isna().sum()}, test {test.weather.isna().sum()}")
    print(f"Heavy rain: before {(test.weather == 'heavy_rain').sum()}, "
          f"after {(shifted.weather == 'heavy_rain').sum()}")
    original = drift_table(reference, test, used)
    shifted_table = drift_table(reference, shifted, used)
    return original, shifted_table


if __name__ == "__main__":
    a, b = run()
    print("Unshifted\n" + a.to_string(index=False) + "\nShifted\n" + b.to_string(index=False))
