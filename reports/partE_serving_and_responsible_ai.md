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

<!-- RESPONSIBLE AI START -->
## Fairness audit at the saved cancellation threshold

Threshold = 0.5900; all 2,392 held-out orders, including missing model inputs handled by the fitted pipeline. Positive = cancelled; selected = model flags (`p >= threshold`). TPR = TP / actual positives; FPR = FP / actual negatives; precision = TP / selected. Undefined denominators are shown as undefined, not zero.

| city | orders | positives | negatives | flagged | selection_rate | TPR | FPR | precision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bengaluru | 518 | 33 | 485 | 90 | 0.1737 | 0.5152 | 0.1505 | 0.1889 |
| Delhi | 450 | 25 | 425 | 68 | 0.1511 | 0.6400 | 0.1224 | 0.2353 |
| Hyderabad | 426 | 29 | 397 | 70 | 0.1643 | 0.6552 | 0.1285 | 0.2714 |
| Mumbai | 525 | 29 | 496 | 107 | 0.2038 | 0.6897 | 0.1754 | 0.1869 |
| Pune | 473 | 41 | 432 | 78 | 0.1649 | 0.5122 | 0.1319 | 0.2692 |

| Measure | Value | Definition |
|---|---:|---|
| Demographic parity difference | 0.0527 | Maximum minus minimum city selection share |
| Equal-opportunity difference | 0.1775 | Maximum minus minimum city TPR |
| Selection ratio | 0.7414 | Lowest divided by highest selection share; FLAGGED (below 0.80) |

Delhi has the lowest selection share (15.11%) and Mumbai the highest (20.38%). The smallest city positive count is 25; city TPR estimates can vary substantially with a few orders. Differences are descriptive, not proof of discrimination: prevalence, weather, delivery distances and model errors can all differ. Flags are extra support, not denial of service. The 0.80 check is a screening rule, not a legal conclusion. Audit group metrics with uncertainty and larger samples before changing operations. One mitigation is to evaluate reweighting underrepresented city/label combinations inside training folds; this may reduce unequal error rates but worsen overall precision, calibration or dispatch cost. Do not tune group thresholds on this held-out test set or use them without a reviewed validation protocol.

## Privacy inventory

The generator produces six CSV files and two JSON arrays. All data in this coursework is synthetic. Categories below use conservative production assumptions; internal IDs identify individual records or entities directly, while event and behaviour combinations can enable linkage. Counts and generic policy text alone are not personal identifiers, but joins can change the risk.

| file | field | classification | reason |
| --- | --- | --- | --- |
| orders.csv | order_id | Direct identifier | Unique transaction key |
| orders.csv | customer_id | Direct identifier | Links customer records |
| orders.csv | restaurant_id | Direct identifier | Links individual restaurant records |
| orders.csv | order_ts | Quasi-identifier | Precise event time |
| orders.csv | city | Quasi-identifier | Location |
| orders.csv | items | Quasi-identifier | Basket fingerprint |
| orders.csv | order_value_inr | Quasi-identifier | Purchase amount |
| orders.csv | distance_km | Quasi-identifier | Location-distance inference |
| orders.csv | prep_time_min | Quasi-identifier | Event timing |
| orders.csv | rider_load | Non-identifying | Operational count alone |
| orders.csv | weather | Non-identifying | Public environmental category |
| orders.csv | payment_mode | Quasi-identifier | Payment preference |
| orders.csv | promo_used | Quasi-identifier | Purchase behaviour |
| orders.csv | delivery_time_min | Quasi-identifier | Event duration |
| orders.csv | cancelled | Quasi-identifier | Outcome linked to order |
| orders.csv | refund_issued | Quasi-identifier | Financial outcome linked to order |
| restaurants.csv | restaurant_id | Direct identifier | Unique restaurant key |
| restaurants.csv | cuisine | Quasi-identifier | Business category |
| restaurants.csv | rating | Quasi-identifier | Business profile |
| restaurants.csv | avg_prep_min | Quasi-identifier | Business profile |
| restaurants.csv | price_tier | Quasi-identifier | Business profile |
| customers.csv | customer_id | Direct identifier | Unique customer key |
| customers.csv | city | Quasi-identifier | Location |
| customers.csv | monthly_orders | Quasi-identifier | Behavioural profile |
| customers.csv | avg_order_value_inr | Quasi-identifier | Spending profile |
| customers.csv | promo_share | Quasi-identifier | Behavioural profile |
| customers.csv | late_night_share | Quasi-identifier | Behavioural profile |
| anomaly_truth.csv | order_id | Direct identifier | Links flagged transaction |
| interactions.csv | user_id | Direct identifier | Links user |
| interactions.csv | restaurant_id | Direct identifier | Links restaurant |
| interactions.csv | rating | Quasi-identifier | Preference profile |
| tickets.csv | ticket_id | Direct identifier | Unique support ticket key |
| tickets.csv | text | Quasi-identifier | Free text may contain direct identifiers; treat as sensitive in production |
| tickets.csv | category | Non-identifying | Issue category alone |
| help_center.json | doc_id | Non-identifying | Public policy document key, not a person |
| help_center.json | text | Non-identifying | Synthetic general policy text |
| golden_set.json | expected_doc_id | Non-identifying | Public policy document reference |
| golden_set.json | question | Non-identifying | Fixed synthetic evaluation question; real questions may identify users |

Pseudonymisation replaces an identifier with a token while allowing a separately held mapping or other information to reconnect it. Anonymisation removes or generalises information so that individuals cannot reasonably be re-identified. Log no identifiers at all, not even stable pseudonyms: the monitoring task needs prediction, endpoint, version, timestamp, confidence and latency, not user history. Raw questions, request bodies, keys, order/customer/restaurant IDs and payment details must not be logged. Production free text should be treated as potentially containing direct identifiers, redacted before any approved retention, with restricted access and retention limits. Even exact timestamps and scores can be linkable; aggregate or coarsen them where operationally possible. Omitting IDs alone is not proof of anonymisation.

## Human oversight policy

The lower and upper cutoffs are 0.59 and 0.69, chosen by this rule: saved threshold; lowest training-sweep cost at least 0.10 above it (lower cutoff breaks ties). We recompute the Part B 0.05–0.95 cost sweep using five shuffled stratified training folds (seed 42) and a clone of the saved classifier pipeline, with the same fixed estimator settings. Training restaurant frequency counts are kept in the transformer. The recomputed minimum is 0.59 (INR 5701.82/1,000); the released binary threshold remains 0.59 even if that minimum differs because of model settings or nondeterminism. The full 91-row sweep is `experiments/oversight_cost_sweep.csv`. Test labels are used only to estimate volumes and proxy costs after the rules are fixed.

| band | action | test_orders | cancellations | orders_per_1000 | cost_proxy_INR_per_1000 |
| --- | --- | --- | --- | --- | --- |
| p < 0.59 | No action | 1979 | 64 | 827.3411 | 3210.7023 |
| 0.59 <= p < 0.69 | Proactive confirmation message | 161 | 22 | 67.3077 | 871.6555 |
| p >= 0.69 | Human support call | 252 | 71 | 105.3512 | 1135.0334 |

The three expected volumes sum to 1,000 per 1,000 orders (before rounding). Cost proxy uses the Stage B assumptions: INR 120 for an unflagged cancelled order and INR 15 for an intervention on a non-cancelled order. Actual message versus human-call prices and preventive success rates are unknown; the high band has a larger staffing burden, and cost savings cannot be claimed from this proxy. Use low-risk no action, a non-coercive confirmation message in the middle band, and a support agent in the highest band; a flag must never automatically cancel, refuse, or penalise an order. Operators may override the model and offer an escalation route.
<!-- RESPONSIBLE AI END -->
