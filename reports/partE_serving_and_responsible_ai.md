# Part E — Serving and responsible AI

## Monitoring and release verification

Actual API, release gate and latency measurements are recorded in docs/verification_log.md.

ETA confidence in prediction logs is the clipped overall test R2 quality proxy; it is not an individual confidence interval. Classification confidence is the score of the assigned class, which may be uncalibrated.

## Drift detection

The reference is the original training split. Missing numeric values are skipped; weather missingness is a separate category. Ten reference-quantile bins are requested, repeated edges are removed, and outer edges extend to infinity. PSI uses 0.0001 for empty proportions. Promo usage has one reference-quantile bin, so its PSI is zero.

### Original test distribution

| feature | bins | KS | p_value | PSI | flag | model_use |
| --- | --- | --- | --- | --- | --- | --- |
| items | 6 | 0.00805 | 0.99962 | 0.00074 | no drift | model feature |
| order_value_inr | 10 | 0.01327 | 0.88611 | 0.00168 | no drift | model feature |
| distance_km | 10 | 0.01418 | 0.84707 | 0.00309 | no drift | model feature |
| prep_time_min | 10 | 0.01436 | 0.83238 | 0.00297 | no drift | model feature |
| rider_load | 5 | 0.00477 | 1.00000 | 0.00090 | no drift | model feature |
| promo_used | 1 | 0.00805 | 0.99962 | 0.00000 | no drift | model feature |
| weather | 4 | N/A | N/A | 0.00068 | no drift | model feature |

### Shifted test distribution

Distance increased by 4 km. Seed 42 relabelled other weather values, including missing values, to heavy rain until exactly 25% (rounded).

| feature | bins | KS | p_value | PSI | flag | model_use |
| --- | --- | --- | --- | --- | --- | --- |
| items | 6 | 0.00805 | 0.99962 | 0.00074 | no drift | model feature |
| order_value_inr | 10 | 0.01327 | 0.88611 | 0.00168 | no drift | model feature |
| distance_km | 10 | 0.61784 | 0.00000 | 4.89453 | significant drift | model feature |
| prep_time_min | 10 | 0.01436 | 0.83238 | 0.00297 | no drift | model feature |
| rider_load | 5 | 0.00477 | 1.00000 | 0.00090 | no drift | model feature |
| promo_used | 1 | 0.00805 | 0.99962 | 0.00000 | no drift | model feature |
| weather | 4 | N/A | N/A | 0.23256 | significant drift | model feature |

Unshifted has no significant PSI: True. Shifted distance significant: True.

If PSI exceeds 0.2 on a material input, investigate ingestion and segment-level errors and collect a recent labelled sample before retraining. If drift persists or the release criteria fail, retrain with a documented time-based holdout and deploy only after passing the same gates.
<!-- PART E DRIFT END -->
