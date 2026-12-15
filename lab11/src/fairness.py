import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from common import DATA, RESULTS, SEED, save_csv

NUMERIC = ['age', 'fnlwgt', 'education-num', 'capital-gain', 'capital-loss', 'hours-per-week', 'capital_net',
           'hours_per_age']
CATEGORICAL = ['workclass', 'education', 'marital-status', 'occupation', 'relationship', 'native-country']
SENSITIVE = ['sex', 'race']
VALIDATION_SHARE = 0.2
MAX_ACCURACY_LOSS = 0.01
MAX_F1_LOSS = 0.01
THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.01), 2)
BOOTSTRAP = 1000


def load():
    frame = pd.read_csv(DATA / 'lab04' / 'processed.csv')
    frame['label'] = frame['income'].eq('>50K').astype(int)
    train, test = frame[frame.split == 'train'], frame[frame.split == 'test']
    fit, validation = train_test_split(train, test_size=VALIDATION_SHARE, stratify=train.label, random_state=SEED)
    return fit, validation, test


def fit_model(fit, categorical, weights=None):
    encoder = ColumnTransformer([('numeric', StandardScaler(), NUMERIC),
                                 ('categorical', OneHotEncoder(handle_unknown='ignore'), categorical)])
    model = LogisticRegression(solver='liblinear', C=1.0, max_iter=1000, random_state=SEED)
    with warnings.catch_warnings(), threadpool_limits(limits=1):
        warnings.simplefilter('error', ConvergenceWarning)
        model.fit(encoder.fit_transform(fit), fit.label, sample_weight=weights)
    return lambda frame: model.predict_proba(encoder.transform(frame))[:, 1]


def reweighting(fit, attribute='sex'):
    joint = fit.groupby([attribute, 'label']).size() / len(fit)
    group = fit[attribute].value_counts(normalize=True)
    label = fit.label.value_counts(normalize=True)
    weights = fit.apply(lambda r: group[r[attribute]] * label[r.label] / joint[(r[attribute], r.label)], axis=1)
    return weights.to_numpy(), {f'{g}_{y}': float(group[g] * label[y] / joint[(g, y)]) for g, y in joint.index}


def rates(labels, predicted):
    positives, negatives = labels == 1, labels == 0
    return dict(n=len(labels), base_rate=labels.mean(), accuracy=(labels == predicted).mean(),
                positive_rate=predicted.mean(),
                tpr=predicted[positives].mean() if positives.any() else np.nan,
                fpr=predicted[negatives].mean() if negatives.any() else np.nan)


def gaps(labels, predicted, groups):
    table = pd.DataFrame([rates(labels[groups == g], predicted[groups == g]) for g in np.unique(groups)])
    tpr, fpr = table.tpr.dropna(), table.fpr.dropna()
    return table.positive_rate.max() - table.positive_rate.min(), max(tpr.max() - tpr.min(), fpr.max() - fpr.min())


def bootstrap(labels, predicted, groups, seed=SEED):
    generator = np.random.default_rng(seed)
    values = []
    for _ in range(BOOTSTRAP):
        sample = generator.integers(0, len(labels), len(labels))
        values.append(gaps(labels[sample], predicted[sample], groups[sample]))
    return np.percentile(np.array(values), [2.5, 97.5], axis=0)


def decide(frame, scores, thresholds):
    if isinstance(thresholds, dict):
        cut = frame.sex.map(thresholds).to_numpy()
    else:
        cut = thresholds
    return (scores >= cut).astype(int)


def group_thresholds(validation, scores, max_f1_loss=MAX_F1_LOSS):
    labels, groups = validation.label.to_numpy(), validation.sex.to_numpy()
    floor = accuracy_score(labels, scores >= 0.5) - MAX_ACCURACY_LOSS
    f1_floor = f1_score(labels, scores >= 0.5) - max_f1_loss
    best = None
    for female in THRESHOLDS:
        for male in THRESHOLDS:
            predicted = decide(validation, scores, {'Female': female, 'Male': male})
            value = accuracy_score(labels, predicted)
            if value < floor or f1_score(labels, predicted) < f1_floor:
                continue
            _, eod = gaps(labels, predicted, groups)
            key = (round(eod, 6), -value)
            if best is None or key < best[0]:
                best = (key, {'Female': float(female), 'Male': float(male)})
    return best[1]


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    fit, validation, test = load()
    print(f'fit {len(fit)}, validation {len(validation)}, test {len(test)}', flush=True)
    aware = fit_model(fit, CATEGORICAL + SENSITIVE)
    unaware = fit_model(fit, CATEGORICAL)
    weights, weight_table = reweighting(fit)
    reweighted = fit_model(fit, CATEGORICAL, weights)
    thresholds = group_thresholds(validation, unaware(validation))
    accuracy_only = group_thresholds(validation, unaware(validation), max_f1_loss=1.0)
    print(f'reweighting weights {weight_table}; group thresholds {thresholds}; accuracy only {accuracy_only}', flush=True)
    variants = [('aware_baseline', 'sex and race used as inputs, threshold 0.5', aware, 0.5),
                ('unaware_baseline', 'sex and race excluded, threshold 0.5', unaware, 0.5),
                ('reweighting', 'sex x label reweighting (Kamiran and Calders), threshold 0.5', reweighted, 0.5),
                ('group_thresholds', 'unaware model, per-sex thresholds chosen on validation', unaware, thresholds),
                ('group_thresholds_accuracy_only', 'as group_thresholds, without the F1 constraint', unaware,
                 accuracy_only)]
    labels = test.label.to_numpy()
    summary, groups = [], []
    for name, description, model, threshold in variants:
        predicted = decide(test, model(test), threshold)
        row = dict(variant=name, description=description, threshold=str(threshold),
                   accuracy=accuracy_score(labels, predicted), f1=f1_score(labels, predicted),
                   positive_rate=predicted.mean())
        for attribute in SENSITIVE:
            values = test[attribute].to_numpy()
            dpd, eod = gaps(labels, predicted, values)
            (dpd_low, eod_low), (dpd_high, eod_high) = bootstrap(labels, predicted, values)
            row.update({f'{attribute}_dpd': dpd, f'{attribute}_dpd_ci': f'{dpd_low:.4f}-{dpd_high:.4f}',
                        f'{attribute}_eod': eod, f'{attribute}_eod_ci': f'{eod_low:.4f}-{eod_high:.4f}'})
            for group in np.unique(values):
                mask = values == group
                groups.append(dict(variant=name, attribute=attribute, group=group,
                                   **rates(labels[mask], predicted[mask])))
        summary.append(row)
        print(f"{name}: accuracy={row['accuracy']:.4f} sex DPD={row['sex_dpd']:.4f} EOD={row['sex_eod']:.4f} "
              f"race DPD={row['race_dpd']:.4f} EOD={row['race_eod']:.4f}", flush=True)
    save_csv(RESULTS / 'fairness_summary.csv', summary)
    save_csv(RESULTS / 'fairness_groups.csv', groups)
    save_csv(RESULTS / 'reweighting_weights.csv', [dict(cell=k, weight=v) for k, v in weight_table.items()])


if __name__ == '__main__':
    main()
