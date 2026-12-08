import csv
import json
import tempfile
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from fastapi.testclient import TestClient

from common import REGRESSION_PATH, REPETITIONS, RESULTS, ROOT, WARMUP, load_metadata, save_csv
from preprocessing import normalize_pixels, validate_image
from service import PredictRequest, create_app, load_session


def time_calls(call, items):
    for item in items[:WARMUP]:
        call(item)
    measured = []
    for item in items[WARMUP:WARMUP + REPETITIONS]:
        start = perf_counter_ns()
        call(item)
        measured.append((perf_counter_ns() - start) / 1e6)
    return measured


def row(stage, values, description):
    return dict(stage=stage, description=description, calls=len(values), p50_ms=float(np.percentile(values, 50)),
                p95_ms=float(np.percentile(values, 95)), p99_ms=float(np.percentile(values, 99)))


def lab09_rows():
    with (ROOT / 'lab09' / 'results' / 'latency_summary.csv').open(newline='') as file:
        return [dict(stage=f"lab09_{r['runtime']}", description='Lab 9 Lab 3 CNN, 10 fresh processes',
                     calls=int(r['pooled_samples']), p50_ms=float(r['pooled_p50_ms']),
                     p95_ms=float(r['pooled_p95_ms']), p99_ms=float(r['pooled_p99_ms']))
                for r in csv.DictReader(file)]


def main():
    metadata = load_metadata()
    schema = metadata['input_schema']
    images = normalize_pixels(np.load(REGRESSION_PATH)['pixels'], schema['mean'], schema['std'])
    items = images[:WARMUP + REPETITIONS]
    bodies = [json.dumps({'image': image.tolist()}) for image in items]
    session = load_session(ROOT / 'lab10' / 'model' / 'model.onnx', metadata['threads'])
    rows = [row('model_only', time_calls(lambda x: session.run(['logits'], {'images': x[None, None]}), items),
                'ONNX Runtime forward pass, batch 1'),
            row('parse_and_validate', time_calls(
                lambda body: validate_image(PredictRequest.model_validate_json(body).image, schema['min'],
                                            schema['max']), bodies),
                'JSON parsing, pydantic schema and range validation')]
    record = dict(time='2026-01-01T00:00:00.000+00:00', status=200, input_hash='0' * 64, prediction=0,
                  confidence=1.0, latency_ms=0.5, input_mean=0.0, input_std=1.0, model_version='v')
    with tempfile.TemporaryDirectory() as folder, TestClient(create_app(log_path=Path(folder) / 'r.jsonl')) as client:
        headers = {'Content-Type': 'application/json'}
        rows.append(row('log_write', time_calls(lambda _: client.app.state.log.write(record), bodies),
                        'Append one JSON line to the request log'))
        rows.append(row('health_request', time_calls(lambda _: client.get('/health'), bodies),
                        'GET /health through TestClient: framework floor'))
        rows.append(row('in_process_request', time_calls(
            lambda body: client.post('/predict', content=body, headers=headers), bodies),
            'Complete /predict request through TestClient, no network'))
    rows += lab09_rows()
    for result in rows:
        print(f"{result['stage']}: p50 {result['p50_ms']:.4f} ms, p99 {result['p99_ms']:.4f} ms", flush=True)
    save_csv(RESULTS / 'offline_latency.csv', rows)


if __name__ == '__main__':
    main()
