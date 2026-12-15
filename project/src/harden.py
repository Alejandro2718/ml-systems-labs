import csv
import json
import random
import re
from statistics import median
from time import perf_counter_ns

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from corruptions import CORRUPTIONS, leetspeak, typos
from data_pipeline import RESULTS, load_config, run
from model import MODEL_FILES, load_artifacts
from text_features import build_vectorizer
from training import choose_threshold, setup, train_network

HARDENED = RESULTS / 'hardened'
VARIANTS = [('word', False, False, False), ('word_augmented', False, False, True), ('word_char', True, False, False),
            ('word_char_augmented', True, False, True), ('normalized_word', False, True, False),
            ('normalized_word_char_augmented', True, True, True)]
SLICES = {
    'all messages': lambda t: True,
    'length < 50 characters': lambda t: len(t) < 50,
    'length 50-160 characters': lambda t: 50 <= len(t) <= 160,
    'length > 160 characters': lambda t: len(t) > 160,
    'contains a URL': lambda t: bool(re.search(r'https?://|www\.|\.com|\.co\.uk', t, re.I)),
    'contains a long number': lambda t: bool(re.search(r'\d{5,}', t)),
    'contains a currency sign': lambda t: bool(re.search(r'[£$€]|\bpounds?\b', t, re.I)),
    'no long number, URL or currency': lambda t: not re.search(r'\d{5,}|https?://|www\.|[£$€]', t, re.I),
    'mostly uppercase letters': lambda t: sum(c.isupper() for c in t) > 0.5 * max(1, sum(c.isalpha() for c in t)),
}


def predictor(vectorizer, model, threshold):
    @torch.inference_mode()
    def probabilities(texts):
        return torch.sigmoid(model(torch.from_numpy(vectorizer.transform(texts).toarray())).squeeze(1)).numpy()
    return probabilities, threshold


def metrics(labels, predicted):
    tp = int(((predicted == 1) & (labels == 1)).sum())
    fp = int(((predicted == 1) & (labels == 0)).sum())
    fn = int(((predicted == 0) & (labels == 1)).sum())
    return dict(spam_f1=2 * tp / (2 * tp + fp + fn) if tp + fp + fn else float('nan'),
                spam_precision=tp / (tp + fp) if tp + fp else float('nan'),
                spam_recall=tp / (tp + fn) if tp + fn else float('nan'), false_positives=fp, missed_spam=fn)


def corruption_study(name, model, texts, labels, seed):
    probabilities, threshold = model
    rows = []
    for corruption, rates, function in CORRUPTIONS:
        for rate in rates:
            generator = random.Random(seed)
            corrupted = [function(t, rate, generator) for t in texts]
            predicted = (probabilities(corrupted) >= threshold).astype(int)
            rows.append(dict(model=name, corruption=corruption, rate=rate, **metrics(labels, predicted)))
    return rows


def slice_study(name, model, texts, labels):
    probabilities, threshold = model
    predicted = (probabilities(texts) >= threshold).astype(int)
    rows = []
    for slice_name, rule in SLICES.items():
        mask = np.array([rule(t) for t in texts])
        rows.append(dict(model=name, slice=slice_name, messages=int(mask.sum()), spam=int(labels[mask].sum()),
                         errors=int((predicted[mask] != labels[mask]).sum()), **metrics(labels[mask], predicted[mask])))
    return rows, predicted


def augment(texts, labels, config):
    values = config['hardening']['augmentation']
    generator = random.Random(config['seed'] + 1000)
    copies = [typos(t, values['typos'], generator) if generator.random() < 0.5 else
              leetspeak(t, values['leetspeak'], generator) for t in texts]
    return texts + copies, np.r_[labels, labels]


def fit_variant(config, texts, labels, characters, normalize, augmented):
    setup(config)
    train_texts, train_labels = augment(texts['train'], labels['train'], config) if augmented else \
        (texts['train'], labels['train'])
    vectorizer = build_vectorizer(config, characters, normalize)
    x_train = torch.from_numpy(vectorizer.fit_transform(train_texts).toarray())
    x_val = torch.from_numpy(vectorizer.transform(texts['validation']).toarray())
    network, best_epoch, _ = train_network(x_train, torch.from_numpy(train_labels).float(), x_val,
                                           torch.from_numpy(labels['validation']).float(), config)
    with torch.inference_mode():
        probabilities = torch.sigmoid(network(x_val).squeeze(1)).numpy()
    threshold = choose_threshold(labels['validation'], probabilities, config['threshold_grid'])
    return vectorizer, network, threshold, best_epoch, int(x_train.shape[1])


def latency(model, texts, warmups):
    probabilities, threshold = model
    for text in texts[:warmups]:
        probabilities([text])
    measured = []
    for text in texts:
        start = perf_counter_ns()
        bool(probabilities([text])[0] >= threshold)
        measured.append((perf_counter_ns() - start) / 1e6)
    return dict(median_ms=median(measured), p95_ms=float(np.percentile(measured, 95)))


def save_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def plot():
    data = pd.read_csv(RESULTS / 'hardening_corruption.csv')
    families = [c for c in data.corruption.unique() if c != 'uppercase']
    fig, axes = plt.subplots(1, len(families), figsize=(4 * len(families), 3.6), sharey=True)
    for ax, family in zip(axes, families):
        for model, style in [('baseline', 'o-'), ('hardened', 's-')]:
            part = data[(data.model == model) & (data.corruption == family)]
            ax.plot(part.rate, part.spam_f1, style, label=f'{model} F1')
            ax.plot(part.rate, part.spam_recall, style[0] + ':', color=ax.lines[-1].get_color(),
                    label=f'{model} recall')
        ax.set(title=family, xlabel='corruption rate')
        ax.grid(alpha=0.3)
    axes[0].set_ylabel('Test spam metric (776 messages)')
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(RESULTS / 'hardening.png', dpi=160)
    plt.close(fig)


def main():
    config = load_config()
    setup(config)
    parts, _ = run(config)
    texts = {n: p.text.tolist() for n, p in parts.items()}
    labels = {n: p.label.eq('spam').astype(int).to_numpy() for n, p in parts.items()}
    seed = config['seed']
    variants = []
    for name, characters, normalize, augmented in VARIANTS:
        vectorizer, network, threshold, epoch, features = fit_variant(config, texts, labels, characters, normalize,
                                                                      augmented)
        rows = corruption_study(name, predictor(vectorizer, network, threshold), texts['validation'],
                                labels['validation'], seed + 1)
        held_out = config['hardening']['held_out_corruption']
        variants.append(dict(variant=name, character_ngrams=characters, normalization=normalize,
                             augmentation=augmented, features=features, best_epoch=epoch, threshold=threshold,
                             validation_clean_f1=rows[0]['spam_f1'],
                             validation_mean_corrupted_f1=float(np.mean([r['spam_f1'] for r in rows])),
                             validation_worst_f1=float(min(r['spam_f1'] for r in rows)),
                             validation_held_out_f1=float(np.mean([r['spam_f1'] for r in rows
                                                                   if r['corruption'] == held_out and r['rate']]))))
        print({k: round(v, 4) if isinstance(v, float) else v for k, v in variants[-1].items()}, flush=True)
    floor = variants[0]['validation_clean_f1'] - config['hardening']['max_clean_f1_loss']
    chosen = max((v for v in variants if v['validation_clean_f1'] >= floor),
                 key=lambda v: v['validation_mean_corrupted_f1'])
    save_csv(RESULTS / 'hardening_variants.csv', variants)
    print(f"Selected {chosen['variant']}", flush=True)

    _, characters, normalize, augmented = next(v for v in VARIANTS if v[0] == chosen['variant'])
    vectorizer, network, threshold, epoch, features = fit_variant(config, texts, labels, characters, normalize,
                                                                  augmented)
    HARDENED.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, HARDENED / 'vectorizer.joblib', compress=3)
    torch.save(network.state_dict(), HARDENED / 'model_fp32.pt')
    metadata = dict(labels=['ham', 'spam'], positive_label='spam', threshold=threshold, input_features=features,
                    hidden=config['neural']['hidden'], variant=chosen['variant'],
                    vectorizer='TF-IDF words (1-2) and character n-grams (2-5), fitted on augmented training text')
    (HARDENED / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')

    old = predictor(*load_artifacts()[:2], load_artifacts()[2]['threshold'])
    loaded = load_artifacts(HARDENED)
    new = predictor(loaded[0], loaded[1], loaded[2]['threshold'])
    corruption = corruption_study('baseline', old, texts['test'], labels['test'], seed) + \
        corruption_study('hardened', new, texts['test'], labels['test'], seed)
    old_slices, old_predicted = slice_study('baseline', old, texts['test'], labels['test'])
    new_slices, new_predicted = slice_study('hardened', new, texts['test'], labels['test'])
    errors = [dict(source_row=int(r), label=l, baseline=('spam' if a else 'ham'), hardened=('spam' if b else 'ham'),
                   text=t) for r, l, a, b, t in zip(parts['test'].source_row, parts['test'].label, old_predicted,
                                                     new_predicted, texts['test'])
              if (a != (l == 'spam')) or (b != (l == 'spam'))]
    save_csv(RESULTS / 'hardening_corruption.csv', corruption)
    save_csv(RESULTS / 'hardening_slices.csv', old_slices + new_slices)
    save_csv(RESULTS / 'hardening_errors.csv', errors)
    sizes = {n: (HARDENED / n).stat().st_size for n in MODEL_FILES}
    summary = dict(selected=chosen, best_epoch=epoch, threshold=threshold, features=features,
                   artifact_bytes=sizes, total_artifact_bytes=sum(sizes.values()),
                   baseline_artifact_bytes=sum((RESULTS / n).stat().st_size for n in MODEL_FILES),
                   latency_baseline=latency(old, texts['test'], config['latency']['warmups']),
                   latency_hardened=latency(new, texts['test'], config['latency']['warmups']),
                   test_clean=dict(baseline=corruption[0], hardened=corruption[len(corruption) // 2]))
    (RESULTS / 'hardening_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2), flush=True)
    plot()


if __name__ == '__main__':
    main()
