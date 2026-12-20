<!-- MODEL CARD START -->
# Model card — eta

## Intended use

Estimate delivery minutes at order time; use an approximate ETA, not a guarantee. Educational prototype only; not a live Zomato system.

## Training data and model

Synthetic Jan–Apr 2026 orders, Part A stratified 80/20 split (seed 42); 9,568 training and 2,392 held-out orders. Missing inputs are handled by the fitted pipeline. Training CSV SHA-256: `6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411`. Estimator: `Lasso`. Engineered inputs: items, order_value_inr, distance_km, prep_time_min, rider_load, promo_used, rating, avg_prep_min, price_tier, hour, is_peak_hour, hour_sin, hour_cos, restaurant_frequency, distance_rain, city, weather, payment_mode, cuisine, distance_band. Model version: `884b540473e3`; artifact SHA-256: `884b540473e3c93322d18516c825697fbef2362b67a17fb45936c37f1069b9bf`; size 3,470 bytes. Load only trusted joblib files.

## Metrics — overall and by city on the held-out set

| segment | orders | RMSE | MAE | R2 |
| --- | --- | --- | --- | --- |
| Overall | 2392 | 4.9196 | 3.5356 | 0.8887 |
| Bengaluru | 518 | 4.6206 | 3.4726 | 0.8971 |
| Delhi | 450 | 4.7440 | 3.3700 | 0.8869 |
| Hyderabad | 426 | 4.9311 | 3.4166 | 0.8953 |
| Mumbai | 525 | 4.8229 | 3.5610 | 0.8894 |
| Pune | 473 | 5.4664 | 3.8412 | 0.8752 |

## Limitations

Highest city RMSE: Pune (5.47 min). Synthetic data and missing inputs limit generalisation; the service score is a global R2 proxy, not a prediction interval. Large distances and distribution shift require monitoring.

## Ethical considerations

Do not penalise riders or restaurants for an uncertain individual estimate; communicate uncertainty and offer escalation. Store no customer identifiers in monitoring logs; no real-world personal data was used. Review gate, drift and fairness evidence before any release. Human review and user recourse remain necessary.

## Distance-segment performance

| segment | orders | RMSE | MAE | R2 |
| --- | --- | --- | --- | --- |
| distance missing | 91 | 13.7956 | 10.2232 | 0.2188 |
| long >7 km | 330 | 5.5883 | 4.3455 | 0.8343 |
| medium 3–7 km | 1021 | 4.2003 | 3.3451 | 0.8048 |
| short <=3 km | 950 | 3.5915 | 2.8185 | 0.8416 |
<!-- MODEL CARD END -->
