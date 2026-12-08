import json
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp

KS_ALPHA = 0.01
PSI_LIMIT = 0.2
PSI_BINS = 10
MIN_WINDOW = 50
CONSECUTIVE_DAYS = 3
MAX_ACCURACY_DROP = 0.05


def read_jsonl(path, start=0):
    path = Path(path)
    if not path.exists():
        return []
    with path.open(encoding='utf-8') as file:
        return [json.loads(line) for line in file.readlines()[start:] if line.strip()]


def append_jsonl(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as file:
        file.write(json.dumps(record) + '\n')


def psi(reference, current, bins=PSI_BINS, epsilon=1e-6):
    edges = np.quantile(reference, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    expected = np.histogram(reference, edges)[0] / len(reference)
    actual = np.histogram(current, edges)[0] / len(current)
    expected, actual = np.clip(expected, epsilon, None), np.clip(actual, epsilon, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def drift_check(reference, current):
    current = np.asarray(current, dtype=np.float64)
    if len(current) < MIN_WINDOW:
        return dict(window=len(current), ks_statistic=None, ks_p_value=None, psi=None, alert=False,
                    reason=f'fewer than {MIN_WINDOW} requests')
    test = ks_2samp(reference, current)
    value = psi(reference, current)
    reasons = [f'KS p={test.pvalue:.2e} < {KS_ALPHA}'] if test.pvalue < KS_ALPHA else []
    reasons += [f'PSI={value:.3f} > {PSI_LIMIT}'] if value > PSI_LIMIT else []
    return dict(window=len(current), current_mean=float(current.mean()), ks_statistic=float(test.statistic),
                ks_p_value=float(test.pvalue), psi=value, alert=bool(reasons), reason='; '.join(reasons) or 'no drift')


def retraining_decision(daily_checks, reference_accuracy, consecutive=CONSECUTIVE_DAYS,
                        max_drop=MAX_ACCURACY_DROP):
    streak = 0
    for check in reversed(daily_checks):
        if not check['alert']:
            break
        streak += 1
    latest = daily_checks[-1]
    drop = None if latest.get('accuracy') is None else reference_accuracy - latest['accuracy']
    reasons = [f'drift alert on {streak} consecutive days'] if streak >= consecutive else []
    reasons += [f'accuracy dropped by {drop:.3f} (> {max_drop})'] if drop is not None and drop > max_drop else []
    return dict(date=latest['date'], retrain=bool(reasons), drift_streak=streak, accuracy_drop=drop,
                reason='; '.join(reasons) or 'policy conditions not met')
