from pathlib import Path
from mlops.drift import run
from app.support_common import table

original, shifted = run()
print("Unshifted comparison:\n", original.to_string(index=False))
print("Shifted comparison:\n", shifted.to_string(index=False))
no_false_alarm = bool((original.PSI <= .2).all())
distance_detected = bool(shifted.loc[shifted.feature == "distance_km", "PSI"].iloc[0] > .2)
text = "\n\n".join([
    "# Part E — Serving and responsible AI",
    "## Monitoring and release verification",
    "Actual API, release gate and latency measurements are recorded in docs/verification_log.md.",
    "ETA confidence in prediction logs is the clipped overall test R2 quality proxy; it is not an individual confidence interval. "
    "Classification confidence is the score of the assigned class, which may be uncalibrated.",
    "## Drift detection",
    "The reference is the original training split. Missing numeric values are skipped; weather missingness is a separate category. "
    "Ten reference-quantile bins are requested, repeated edges are removed, and outer edges extend to infinity. "
    "PSI uses 0.0001 for empty proportions. Promo usage has one reference-quantile bin, so its PSI is zero.",
    "### Original test distribution",
    table(original),
    "### Shifted test distribution",
    "Distance increased by 4 km. Seed 42 relabelled other weather values, including missing values, to heavy rain until exactly 25% (rounded).",
    table(shifted),
    f"Unshifted has no significant PSI: {no_false_alarm}. Shifted distance significant: {distance_detected}.",
    "If PSI exceeds 0.2 on a material input, investigate ingestion and segment-level errors and collect a recent labelled sample before retraining. "
    "If drift persists or the release criteria fail, retrain with a documented time-based holdout and deploy only after passing the same gates."
]) + "\n"
path = Path("reports/partE_serving_and_responsible_ai.md")
path.parent.mkdir(exist_ok=True)
marker = "<!-- PART E DRIFT END -->"
if path.exists() and marker in path.read_text(encoding="utf-8"):
    tail = path.read_text(encoding="utf-8").split(marker, 1)[1]
elif path.exists():
    tail = "\n\n" + path.read_text(encoding="utf-8")
else:
    tail = "\n"
path.write_text(text + marker + tail, encoding="utf-8")
assert no_false_alarm and distance_detected, "Review drift metrics before submission"
print("Drift acceptance checks passed")
