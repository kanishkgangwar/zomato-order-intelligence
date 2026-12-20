<!-- MODEL CARD START -->
# Model card — cancel

## Intended use

Prioritise optional customer confirmation and human support; not automatic cancellation. Educational prototype only; not a live Zomato system.

## Training data and model

Synthetic Jan–Apr 2026 orders, Part A stratified 80/20 split (seed 42); 9,568 training and 2,392 held-out orders. Missing inputs are handled by the fitted pipeline. Training CSV SHA-256: `6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411`. Estimator: `XGBClassifier`. Engineered inputs: items, order_value_inr, distance_km, prep_time_min, rider_load, promo_used, rating, avg_prep_min, price_tier, hour, is_peak_hour, hour_sin, hour_cos, restaurant_frequency, distance_rain, city, weather, payment_mode, cuisine, distance_band. Model version: `89d400ed1cc3`; artifact SHA-256: `89d400ed1cc3b549ded44b4a016b062fc5bf826188facf7edf56076266eadd58`; size 51,365 bytes. Load only trusted joblib files.

## Metrics — overall and by city on the held-out set

| city | orders | positives | negatives | flagged | selection_rate | TPR | FPR | precision | PR_AUC | ROC_AUC | cost_INR_per_1000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Overall | 2392 | 157 | 2235 | 413 | 0.1727 | 0.5924 | 0.1432 | 0.2252 | 0.3426 | 0.7944 | 5217.3913 |
| Bengaluru | 518 | 33 | 485 | 90 | 0.1737 | 0.5152 | 0.1505 | 0.1889 | 0.2367 | 0.7979 | 5820.4633 |
| Delhi | 450 | 25 | 425 | 68 | 0.1511 | 0.6400 | 0.1224 | 0.2353 | 0.4189 | 0.7830 | 4133.3333 |
| Hyderabad | 426 | 29 | 397 | 70 | 0.1643 | 0.6552 | 0.1285 | 0.2714 | 0.3103 | 0.8212 | 4612.6761 |
| Mumbai | 525 | 29 | 496 | 107 | 0.2038 | 0.6897 | 0.1754 | 0.1869 | 0.3690 | 0.7921 | 4542.8571 |
| Pune | 473 | 41 | 432 | 78 | 0.1649 | 0.5122 | 0.1319 | 0.2692 | 0.4173 | 0.7845 | 6881.6068 |

## Limitations

Rare events, sparse city positives (minimum 25), potential calibration error, missing data and distribution shift. Fixed cutoff 0.59 selected during Part B; PR-AUC here is average precision.

## Ethical considerations

Selection ratio 0.7414 (FLAGGED (below 0.80)); monitor city error rates and alert operators. Never refuse an order solely on risk. Store no customer identifiers in monitoring logs; no real-world personal data was used. Review gate, drift and fairness evidence before any release. Human review and user recourse remain necessary.
<!-- MODEL CARD END -->
