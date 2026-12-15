import json
import platform
import warnings
from importlib.metadata import version
from statistics import median
from time import perf_counter, perf_counter_ns

import joblib
import mlflow
import numpy as np
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from data_pipeline import DATA, RESULTS, load_config, run
from model import MODEL_FILES, load_artifacts
from training import choose_threshold, make_vectorizer, scores, setup, train_network

def pipeline_latency(texts, predict, warmups):
    for text in texts[:warmups]:
        predict(text)
    measured = []
    for text in texts:
        start = perf_counter_ns()
        predict(text)
        measured.append((perf_counter_ns() - start) / 1e6)
    return dict(median_ms=median(measured), p95_ms=float(np.percentile(measured, 95)),
                max_ms=max(measured), messages=len(measured))


def main():
    config = load_config()
    setup(config)
    parts, audit = run(config)
    labels = {n: p.label.eq(config['dataset']['positive_label']).astype(int).to_numpy() for n, p in parts.items()}
    texts = {n: p.text.tolist() for n, p in parts.items()}
    vectorizer = make_vectorizer(config)
    matrices = {'train': vectorizer.fit_transform(texts['train'])}
    for name in ('validation', 'test'):
        matrices[name] = vectorizer.transform(texts[name])
    print(f'TF-IDF fitted on training text only: {matrices["train"].shape[1]} features', flush=True)

    logistic = LogisticRegression(random_state=config['seed'], **config['logistic_regression'])
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        logistic.fit(matrices['train'], labels['train'])
    log_val = logistic.predict_proba(matrices['validation'])[:, 1]
    log_threshold = choose_threshold(labels['validation'], log_val, config['threshold_grid'])

    dense = {n: torch.from_numpy(m.toarray()) for n, m in matrices.items()}
    targets = {n: torch.from_numpy(v).float() for n, v in labels.items()}
    start = perf_counter()
    network, best_epoch, history = train_network(dense['train'], targets['train'], dense['validation'],
                                                 targets['validation'], config)
    training_seconds = perf_counter() - start
    with torch.inference_mode():
        probabilities = {n: torch.sigmoid(network(dense[n]).squeeze(1)).numpy() for n in ('validation', 'test')}
    threshold = choose_threshold(labels['validation'], probabilities['validation'], config['threshold_grid'])

    joblib.dump(vectorizer, RESULTS / 'vectorizer.joblib', compress=3)
    joblib.dump(logistic, RESULTS / 'logistic_regression.joblib', compress=3)
    torch.save(network.state_dict(), RESULTS / 'model_fp32.pt')
    metadata = dict(labels=['ham', 'spam'], positive_label='spam', threshold=threshold,
                    input_features=int(matrices['train'].shape[1]), hidden=config['neural']['hidden'],
                    vectorizer='TF-IDF, fitted on the training split only')
    (RESULTS / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')

    load_times = []
    for _ in range(5):
        begin = perf_counter()
        loaded_vectorizer, loaded_model, loaded_metadata = load_artifacts()
        load_times.append((perf_counter() - begin) * 1000)
    with torch.inference_mode():
        reloaded = torch.sigmoid(loaded_model(torch.from_numpy(
            loaded_vectorizer.transform(texts['test']).toarray())).squeeze(1)).numpy()
    if not np.allclose(reloaded, probabilities['test'], atol=1e-6):
        raise AssertionError('Reloaded artifacts changed the predictions')

    @torch.inference_mode()
    def predict(text):
        features = torch.from_numpy(loaded_vectorizer.transform([text]).toarray())
        return float(torch.sigmoid(loaded_model(features))[0, 0]) >= loaded_metadata['threshold']

    def predict_logistic(text):
        return bool(logistic.predict_proba(vectorizer.transform([text]))[0, 1] >= log_threshold)

    warmups = config['latency']['warmups']
    artifact_bytes = {name: (RESULTS / name).stat().st_size for name in MODEL_FILES}
    total_bytes = sum(artifact_bytes.values())
    neural = dict(model='TF-IDF + MLP (FP32)', parameters=sum(p.numel() for p in network.parameters()),
                  best_epoch=best_epoch, training_seconds=training_seconds,
                  validation=scores(labels['validation'], probabilities['validation'], threshold),
                  test=scores(labels['test'], probabilities['test'], threshold),
                  latency_batch1=pipeline_latency(texts['test'], predict, warmups),
                  load_ms_median=median(load_times), artifact_bytes=artifact_bytes, total_artifact_bytes=total_bytes)
    baseline = dict(model='TF-IDF + Logistic Regression',
                    validation=scores(labels['validation'], log_val, log_threshold),
                    test=scores(labels['test'], logistic.predict_proba(matrices['test'])[:, 1], log_threshold),
                    latency_batch1=pipeline_latency(texts['test'], predict_logistic, warmups),
                    artifact_bytes=(RESULTS / 'logistic_regression.joblib').stat().st_size
                    + artifact_bytes['vectorizer.joblib'])
    goals = config['targets']
    checks = dict(spam_f1=bool(neural['test']['spam_f1'] >= goals['spam_f1']),
                  p95_latency=bool(neural['latency_batch1']['p95_ms'] <= goals['p95_latency_ms']),
                  artifact_size=bool(total_bytes <= goals['artifact_megabytes'] * 1_000_000))
    metrics = dict(project='Local SMS Spam Classification', milestone='Lab 8 baseline', dataset=audit,
                   environment=dict(python=platform.python_version(), platform=platform.platform(),
                                    torch_threads=config['threads'],
                                    packages={n: version(n) for n in ['torch', 'scikit-learn', 'numpy', 'mlflow']}),
                   models=dict(logistic_regression=baseline, neural_fp32=neural),
                   targets=goals, fp32_targets_met=checks,
                   notes=['Thresholds were selected on validation F1; the test split was evaluated once.',
                          'Latency covers TF-IDF transform, model forward pass and threshold for one message.',
                          'Artifact loading is excluded from latency and reported as load_ms_median.'])

    mlflow.set_tracking_uri((DATA / 'mlruns').as_uri())
    mlflow.set_experiment(config['tracking']['experiment'])
    with mlflow.start_run(run_name='baseline_fp32') as active:
        mlflow.log_params({'seed': config['seed'], 'max_features': config['vectorizer']['max_features'],
                           'ngram_range': str(config['vectorizer']['ngram_range']), 'hidden': config['neural']['hidden'],
                           'epochs': config['neural']['epochs'], 'best_epoch': best_epoch,
                           'learning_rate': config['neural']['learning_rate'], 'threshold': threshold})
        for row in history:
            mlflow.log_metrics({'train_loss': row['train_loss'], 'validation_loss': row['validation_loss']},
                               step=row['epoch'])
        mlflow.log_metrics({'test_spam_f1': neural['test']['spam_f1'], 'validation_spam_f1': neural['validation']['spam_f1'],
                            'p95_latency_ms': neural['latency_batch1']['p95_ms'], 'artifact_bytes': total_bytes})
        metrics['mlflow_run_id'] = active.info.run_id
        (RESULTS / 'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
        for name in MODEL_FILES + ['metrics.json']:
            mlflow.log_artifact(str(RESULTS / name))
    (RESULTS / 'training_history.csv').write_text(
        'epoch,train_loss,validation_loss\n' + ''.join(
            f"{r['epoch']},{r['train_loss']:.6f},{r['validation_loss']:.6f}\n" for r in history), encoding='utf-8')
    print(f"Logistic Regression test F1={baseline['test']['spam_f1']:.4f}; "
          f"MLP test F1={neural['test']['spam_f1']:.4f}, p95={neural['latency_batch1']['p95_ms']:.3f} ms, "
          f"artifacts={total_bytes:,} bytes", flush=True)


if __name__ == '__main__':
    main()
