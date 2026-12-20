"""Responsible-AI calculations; no model selection or threshold fitting on test data."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, mean_absolute_error,
                             mean_squared_error, r2_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.base import clone


def divide(a, b):
    return float(a / b) if b else float('nan')


def eta_metrics(frame, actual, pred):
    rows = []
    for city in ['Overall', *sorted(frame.city.unique())]:
        mask = np.ones(len(frame), dtype=bool) if city == 'Overall' else frame.city.to_numpy() == city
        a, p = actual[mask], pred[mask]
        rows.append(dict(segment=city, orders=len(a), RMSE=np.sqrt(mean_squared_error(a, p)),
                         MAE=mean_absolute_error(a, p), R2=r2_score(a, p)))
    return pd.DataFrame(rows)


def cancel_metrics(frame, actual, probability, threshold):
    rows = []
    for city in ['Overall', *sorted(frame.city.unique())]:
        mask = np.ones(len(frame), dtype=bool) if city == 'Overall' else frame.city.to_numpy() == city
        y, p = actual[mask], probability[mask]
        flag = p >= threshold
        tp = int(np.sum(flag & (y == 1)))
        fp = int(np.sum(flag & (y == 0)))
        fn = int(np.sum(~flag & (y == 1)))
        tn = int(np.sum(~flag & (y == 0)))
        rows.append(dict(city=city, orders=len(y), positives=tp+fn, negatives=tn+fp,
                         flagged=tp+fp, selection_rate=divide(tp+fp, len(y)),
                         TPR=divide(tp, tp+fn), FPR=divide(fp, fp+tn),
                         precision=divide(tp, tp+fp),
                         PR_AUC=average_precision_score(y, p) if tp+fn else float('nan'),
                         ROC_AUC=roc_auc_score(y, p) if len(np.unique(y)) == 2 else float('nan'),
                         cost_INR_per_1000=1000*divide(120*fn+15*fp, len(y))))
    return pd.DataFrame(rows)


def fairness(table):
    cities = table[table.city != 'Overall']
    assert len(cities) == 5
    selection, tpr = cities.selection_rate, cities.TPR
    return dict(demographic_parity_difference=float(selection.max()-selection.min()),
                equal_opportunity_difference=float(tpr.max()-tpr.min()),
                selection_ratio=divide(selection.min(), selection.max()))


def training_sweep(pipeline, X, y):
    """Reproduce Stage 2's cost sweep for the saved model family, training only.
    Clone retains model settings and original training restaurant counts; fold-wise fitting
    preserves the imbalanced-learn pipeline, if used. Never overwrite saved artifacts.
    """
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_predict(clone(pipeline), X, y, cv=cv, method='predict_proba', n_jobs=1)[:, 1]
    assert np.isfinite(scores).all() and np.all((scores >= 0) & (scores <= 1))
    rows = []
    for t in np.arange(5, 96)/100:
        flag = scores >= t
        fn = int(np.sum(~flag & (y == 1)))
        fp = int(np.sum(flag & (y == 0)))
        rows.append(dict(threshold=t, FN=fn, FP=fp, cost_INR_per_1000=1000*(120*fn+15*fp)/len(y)))
    return pd.DataFrame(rows)


def bands_from_sweep(sweep, chosen):
    # Keep the original release threshold as the intervention boundary. Select a
    # stricter cutoff on the training sweep, not on test performance.
    candidates = sweep[sweep.threshold >= chosen + .10 - 1e-10]
    if len(candidates):
        upper = candidates.sort_values(['cost_INR_per_1000', 'threshold']).iloc[0].threshold
        return chosen, float(upper), 'saved threshold; lowest training-sweep cost at least 0.10 above it (lower cutoff breaks ties)'
    candidates = sweep[sweep.threshold <= chosen - .10 + 1e-10]
    assert len(candidates), 'No two distinct thresholds available'
    lower = candidates.sort_values(['cost_INR_per_1000', 'threshold']).iloc[0].threshold
    return float(lower), chosen, 'saved threshold as upper cutoff; lowest training-sweep cost at least 0.10 below it (lower cutoff breaks ties)'


def oversight(y, p, lower, upper):
    rows = []
    n = len(y)
    for name, mask, action in [
        (f'p < {lower:.2f}', p < lower, 'No action'),
        (f'{lower:.2f} <= p < {upper:.2f}', (p >= lower) & (p < upper), 'Proactive confirmation message'),
        (f'p >= {upper:.2f}', p >= upper, 'Human support call')]:
        cnt = int(mask.sum())
        positives = int(y[mask].sum())
        negatives = cnt-positives
        # Only the original cost assumptions are known: FN 120; FP 15.
        # No claim about actual intervention effectiveness or message/call prices.
        proxy = (120*positives if action == 'No action' else 15*negatives)*1000/n
        rows.append(dict(band=name, action=action, test_orders=cnt, cancellations=positives,
                         orders_per_1000=1000*cnt/n, cost_proxy_INR_per_1000=proxy))
    assert sum(r['test_orders'] for r in rows) == n
    return pd.DataFrame(rows)


D = 'Direct identifier'
Q = 'Quasi-identifier'
N = 'Non-identifying'
# Conservative classifications for deployment. Synthetic IDs directly identify a
# record even though this coursework contains no real person or real policy.
SCHEMA = {
    'orders.csv': {
        'order_id': (D, 'Unique transaction key'), 'customer_id': (D, 'Links customer records'),
        'restaurant_id': (D, 'Links individual restaurant records'), 'order_ts': (Q, 'Precise event time'),
        'city': (Q, 'Location'), 'items': (Q, 'Basket fingerprint'),
        'order_value_inr': (Q, 'Purchase amount'), 'distance_km': (Q, 'Location-distance inference'),
        'prep_time_min': (Q, 'Event timing'), 'rider_load': (N, 'Operational count alone'),
        'weather': (N, 'Public environmental category'), 'payment_mode': (Q, 'Payment preference'),
        'promo_used': (Q, 'Purchase behaviour'), 'delivery_time_min': (Q, 'Event duration'),
        'cancelled': (Q, 'Outcome linked to order'), 'refund_issued': (Q, 'Financial outcome linked to order')},
    'restaurants.csv': {'restaurant_id': (D, 'Unique restaurant key'), 'cuisine': (Q, 'Business category'),
        'rating': (Q, 'Business profile'), 'avg_prep_min': (Q, 'Business profile'), 'price_tier': (Q, 'Business profile')},
    'customers.csv': {'customer_id': (D, 'Unique customer key'), 'city': (Q, 'Location'),
        'monthly_orders': (Q, 'Behavioural profile'), 'avg_order_value_inr': (Q, 'Spending profile'),
        'promo_share': (Q, 'Behavioural profile'), 'late_night_share': (Q, 'Behavioural profile')},
    'anomaly_truth.csv': {'order_id': (D, 'Links flagged transaction')},
    'interactions.csv': {'user_id': (D, 'Links user'), 'restaurant_id': (D, 'Links restaurant'), 'rating': (Q, 'Preference profile')},
    'tickets.csv': {'ticket_id': (D, 'Unique support ticket key'), 'text': (Q, 'Free text may contain direct identifiers; treat as sensitive in production'), 'category': (N, 'Issue category alone')},
    'help_center.json': {'doc_id': (N, 'Public policy document key, not a person'), 'text': (N, 'Synthetic general policy text')},
    'golden_set.json': {'question': (N, 'Fixed synthetic evaluation question; real questions may identify users'), 'expected_doc_id': (N, 'Public policy document reference')},
}


def privacy_inventory(root=Path('data')):
    rows = []
    for filename, schema in SCHEMA.items():
        path = root / filename
        if path.suffix == '.csv':
            actual = list(pd.read_csv(path, nrows=0).columns)
        else:
            records = json.loads(path.read_text(encoding='utf-8'))
            actual = sorted(set().union(*(r.keys() for r in records)))
        assert set(actual) == set(schema), f'{filename} schema changed: {actual}'
        rows.extend(dict(file=filename, field=field, classification=schema[field][0], reason=schema[field][1]) for field in actual)
    return pd.DataFrame(rows)


def markdown(df):
    def cell(v):
        if isinstance(v, (float, np.floating)):
            return 'undefined' if not np.isfinite(v) else f'{v:.4f}'
        return str(v).replace('|', r'\|').replace('\n', ' ')
    def line(values):
        return '| ' + ' | '.join(map(cell, values)) + ' |'
    return '\n'.join([line(df.columns), line(['---']*len(df.columns)),
                      *(line(row) for row in df.itertuples(index=False, name=None))])


def replace_section(path, marker, body):
    start, end = f'<!-- {marker} START -->', f'<!-- {marker} END -->'
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    old = path.read_text(encoding='utf-8') if path.exists() else ''
    block = f'{start}\n{body.strip()}\n{end}'
    if start in old:
        prefix, tail = old.split(start, 1)
        old = prefix + block + tail.split(end, 1)[1]
    else:
        old = old.rstrip() + '\n\n' + block + '\n'
    path.write_text(old.lstrip('\n'), encoding='utf-8')
