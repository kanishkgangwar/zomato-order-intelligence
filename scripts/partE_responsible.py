"""Generate the final Part E analyses from trusted, already fitted model files."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from src.serving import load_artifacts, raw_inputs, columns_used
from mlops.responsible_ai import (eta_metrics, cancel_metrics, fairness, training_sweep,
    bands_from_sweep, oversight, privacy_inventory, markdown, replace_section)


def main():
    train = pd.read_csv('data/train.csv')
    test = pd.read_csv('data/test.csv')
    assert set(train.order_id).isdisjoint(test.order_id), 'Train/test overlap'
    assert set(test.city) == {'Bengaluru', 'Mumbai', 'Delhi', 'Hyderabad', 'Pune'}
    assert set(train.cancelled) == set(test.cancelled) == {0, 1}
    models, versions, threshold = load_artifacts()
    X = raw_inputs(test)
    actual_eta = test.delivery_time_min.to_numpy()
    actual_cancel = test.cancelled.to_numpy()
    eta = np.asarray(models['eta'].predict(X))
    p = np.asarray(models['cancel'].predict_proba(X)[:, 1])
    assert np.isfinite(eta).all() and (eta > 0).all()
    assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
    eta_table = eta_metrics(test, actual_eta, eta)
    cancel_table = cancel_metrics(test, actual_cancel, p, threshold)
    f = fairness(cancel_table)
    cities = cancel_table[cancel_table.city != 'Overall']
    print('Computing training-only five-fold cost sweep for the oversight policy...', flush=True)
    sweep = training_sweep(models['cancel'], raw_inputs(train), train.cancelled.to_numpy())
    lower, upper, rule = bands_from_sweep(sweep, threshold)
    band_table = oversight(actual_cancel, p, lower, upper)
    privacy = privacy_inventory()
    Path('experiments').mkdir(exist_ok=True)
    sweep.to_csv('experiments/oversight_cost_sweep.csv', index=False)
    ratio = f['selection_ratio']
    flag = 'FLAGGED (below 0.80)' if ratio < .80 else ('not flagged at 0.80' if np.isfinite(ratio) else 'undefined; no selections')
    low = cities.loc[cities.selection_rate.idxmin()]
    high = cities.loc[cities.selection_rate.idxmax()]
    minimum = int(cities.positives.min())
    worst = eta_table[eta_table.segment != 'Overall'].sort_values('RMSE').iloc[-1]
    fair_text = f'''## Fairness audit at the saved cancellation threshold

Threshold = {threshold:.4f}; all {len(test):,} held-out orders, including missing model inputs handled by the fitted pipeline. Positive = cancelled; selected = model flags (`p >= threshold`). TPR = TP / actual positives; FPR = FP / actual negatives; precision = TP / selected. Undefined denominators are shown as undefined, not zero.

{markdown(cities[['city','orders','positives','negatives','flagged','selection_rate','TPR','FPR','precision']])}

| Measure | Value | Definition |
|---|---:|---|
| Demographic parity difference | {f['demographic_parity_difference']:.4f} | Maximum minus minimum city selection share |
| Equal-opportunity difference | {f['equal_opportunity_difference']:.4f} | Maximum minus minimum city TPR |
| Selection ratio | {ratio:.4f} | Lowest divided by highest selection share; {flag} |

{low.city} has the lowest selection share ({low.selection_rate:.2%}) and {high.city} the highest ({high.selection_rate:.2%}). The smallest city positive count is {minimum}; city TPR estimates can vary substantially with a few orders. Differences are descriptive, not proof of discrimination: prevalence, weather, delivery distances and model errors can all differ. Flags are extra support, not denial of service. The 0.80 check is a screening rule, not a legal conclusion. Audit group metrics with uncertainty and larger samples before changing operations. One mitigation is to evaluate reweighting underrepresented city/label combinations inside training folds; this may reduce unequal error rates but worsen overall precision, calibration or dispatch cost. Do not tune group thresholds on this held-out test set or use them without a reviewed validation protocol.'''
    privacy_text = f'''## Privacy inventory

The generator produces six CSV files and two JSON arrays. All data in this coursework is synthetic. Categories below use conservative production assumptions; internal IDs identify individual records or entities directly, while event and behaviour combinations can enable linkage. Counts and generic policy text alone are not personal identifiers, but joins can change the risk.

{markdown(privacy)}

Pseudonymisation replaces an identifier with a token while allowing a separately held mapping or other information to reconnect it. Anonymisation removes or generalises information so that individuals cannot reasonably be re-identified. Log no identifiers at all, not even stable pseudonyms: the monitoring task needs prediction, endpoint, version, timestamp, confidence and latency, not user history. Raw questions, request bodies, keys, order/customer/restaurant IDs and payment details must not be logged. Production free text should be treated as potentially containing direct identifiers, redacted before any approved retention, with restricted access and retention limits. Even exact timestamps and scores can be linkable; aggregate or coarsen them where operationally possible. Omitting IDs alone is not proof of anonymisation.'''
    best = sweep.sort_values(['cost_INR_per_1000','threshold']).iloc[0]
    oversight_text = f'''## Human oversight policy

The lower and upper cutoffs are {lower:.2f} and {upper:.2f}, chosen by this rule: {rule}. We recompute the Part B 0.05–0.95 cost sweep using five shuffled stratified training folds (seed 42) and a clone of the saved classifier pipeline, with the same fixed estimator settings. Training restaurant frequency counts are kept in the transformer. The recomputed minimum is {best.threshold:.2f} (INR {best.cost_INR_per_1000:.2f}/1,000); the released binary threshold remains {threshold:.2f} even if that minimum differs because of model settings or nondeterminism. The full 91-row sweep is `experiments/oversight_cost_sweep.csv`. Test labels are used only to estimate volumes and proxy costs after the rules are fixed.

{markdown(band_table)}

The three expected volumes sum to 1,000 per 1,000 orders (before rounding). Cost proxy uses the Stage B assumptions: INR 120 for an unflagged cancelled order and INR 15 for an intervention on a non-cancelled order. Actual message versus human-call prices and preventive success rates are unknown; the high band has a larger staffing burden, and cost savings cannot be claimed from this proxy. Use low-risk no action, a non-coercive confirmation message in the middle band, and a support agent in the highest band; a flag must never automatically cancel, refuse, or penalise an order. Operators may override the model and offer an escalation route.'''
    replace_section('reports/partE_serving_and_responsible_ai.md', 'RESPONSIBLE AI', '\n\n'.join([fair_text, privacy_text, oversight_text]))
    Path('docs').mkdir(exist_ok=True)
    data_hash = hashlib.sha256(Path('data/train.csv').read_bytes()).hexdigest()
    for name, filename, intended, table, limitations, ethical in [
        ('eta','model_card_eta.md', 'Estimate delivery minutes at order time; use an approximate ETA, not a guarantee.', eta_table,
         f'Highest city RMSE: {worst.segment} ({worst.RMSE:.2f} min). Synthetic data and missing inputs limit generalisation; the service score is a global R2 proxy, not a prediction interval. Large distances and distribution shift require monitoring.',
         'Do not penalise riders or restaurants for an uncertain individual estimate; communicate uncertainty and offer escalation.'),
        ('cancel','model_card_cancel_risk.md','Prioritise optional customer confirmation and human support; not automatic cancellation.', cancel_table,
         f'Rare events, sparse city positives (minimum {minimum}), potential calibration error, missing data and distribution shift. Fixed cutoff {threshold:.2f} selected during Part B; PR-AUC here is average precision.',
         f'Selection ratio {ratio:.4f} ({flag}); monitor city error rates and alert operators. Never refuse an order solely on risk.')]:
        path = Path(f'models/{name}_pipeline.joblib')
        full_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        text = f'''# Model card — {name}

## Intended use

{intended} Educational prototype only; not a live Zomato system.

## Training data and model

Synthetic Jan–Apr 2026 orders, Part A stratified 80/20 split (seed 42); {len(train):,} training and {len(test):,} held-out orders. Missing inputs are handled by the fitted pipeline. Training CSV SHA-256: `{data_hash}`. Estimator: `{type(models[name].steps[-1][1]).__name__}`. Engineered inputs: {', '.join(map(str, columns_used(models[name])))}. Model version: `{versions[name]}`; artifact SHA-256: `{full_hash}`; size {path.stat().st_size:,} bytes. Load only trusted joblib files.

## Metrics — overall and by city on the held-out set

{markdown(table)}

## Limitations

{limitations}

## Ethical considerations

{ethical} Store no customer identifiers in monitoring logs; no real-world personal data was used. Review gate, drift and fairness evidence before any release. Human review and user recourse remain necessary.
'''
        if name == 'eta':
            # Report another operational segment, including missing distance explicitly.
            segments = pd.cut(test.distance_km, [-np.inf, 3, 7, np.inf], labels=['short <=3 km','medium 3–7 km','long >7 km']).astype(object).fillna('distance missing')
            extra = eta_metrics(pd.DataFrame({'city':segments}), actual_eta, eta)
            text += '\n## Distance-segment performance\n\n' + markdown(extra[extra.segment != 'Overall']) + '\n'
        replace_section(Path('docs')/filename, 'MODEL CARD', text)
    decisions = f'''# Engineering decision records

| Context | Decision | Consequence |
|---|---|---|
| Training-serving skew | Use the saved first-step feature transformer and training frequency counts at inference | No request-time refitting; preserve offline/online parity |
| Rare cancellations and asymmetric costs | Keep saved Part B threshold {threshold:.2f}; use training cost sweep for human escalation bands | More support workload may be acceptable when missed cancellations are costly; no automatic refusal |
| Customer privacy | Do not persist identifiers or raw request bodies in logs | Lower linkage risk; cannot reconstruct a specific customer incident solely from logs |
| Different city workloads | Audit held-out city selection and error rates, not only pooled accuracy | Small positive samples create uncertainty; mitigation needs fresh validation |
| Changing data and unreliable support answers | Monitor PSI and guardrail failures, require human escalation for uncertainty | More maintenance and human review; never silently replace a model |

## Risk register

| Risk | Impact | Mitigation and owner |
|---|---|---|
| Distance/weather drift | Bad estimates and risk flags | ML engineer: monitor PSI; investigate >0.2, validate on newly labelled data before release |
| Unequal city error rates | Uneven support and missed cancellations | Operations/ML: review city counts and error rates; test mitigation on validation |
| Unsupported policy generation | Wrong customer advice | Support lead: review retrieval and groundedness; refuse or escalate uncertain answers |
| Identifier leakage | Privacy harm | Service owner: minimise logs, enforce output masking, retention and access controls |
| Untrusted model artifacts | Code execution or corrupted results | Release engineer: trusted source, hash verification, pinned environment |
| Over-intervention | Customer friction and agent capacity | Operations lead: human override, non-punitive messaging, review costs |
'''
    replace_section('docs/decisions.md','DECISIONS', decisions)
    print(cities.to_string(index=False))
    print('Fairness measures:', f, flag)
    print(band_table.to_string(index=False))
    print(f'Privacy inventory: {len(privacy)} fields across {privacy.file.nunique()} generated files.')
    print('Responsible AI report, two model cards, decision records and oversight sweep written.')


if __name__ == '__main__':
    main()
