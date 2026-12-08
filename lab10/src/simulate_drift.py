import json
import urllib.error
import urllib.request
from datetime import date, timedelta

import numpy as np

from common import LOGS, REFERENCE_PATH, REGRESSION_PATH, RESULTS, SEED, load_metadata, save_csv
from local_server import running_server
from monitoring import append_jsonl, drift_check, read_jsonl, retraining_decision
from preprocessing import normalize_pixels

PORT = 8011
REQUESTS_PER_DAY = 200
START = date(2026, 12, 1)
SCENARIO = [('normal traffic', 0.0), ('normal traffic', 0.0), ('brightness +0.10', 0.10),
            ('brightness +0.10', 0.10), ('brightness +0.10', 0.10), ('brightness +0.30', 0.30)]
INVALID = [{'image': [[0.0] * 28] * 27}, {'image': [[9.0] * 28] * 28}, {'pixels': []}]


def post(url, body):
    request = urllib.request.Request(f'{url}/predict', data=json.dumps(body).encode('utf-8'),
                                     headers={'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def main():
    metadata = load_metadata()
    schema = metadata['input_schema']
    data = np.load(REGRESSION_PATH)
    reference = np.load(REFERENCE_PATH)['image_mean']
    files = {name: LOGS / f'{name}.jsonl' for name in ('requests', 'drift_checks', 'alerts', 'retraining_decisions')}
    for path in files.values():
        path.unlink(missing_ok=True)
    generator = np.random.default_rng(SEED)
    checks, rows = [], []
    with running_server(PORT, files['requests']) as url:
        for day, (scenario, shift) in enumerate(SCENARIO):
            today = (START + timedelta(days=day)).isoformat()
            first_line = len(read_jsonl(files['requests']))
            chosen = generator.choice(len(data['labels']), REQUESTS_PER_DAY, replace=False)
            pixels = np.clip(data['pixels'][chosen].astype(np.float32) + shift * 255, 0, 255)
            images = normalize_pixels(pixels, schema['mean'], schema['std'])
            predictions = [post(url, {'image': image.tolist()})[1]['prediction'] for image in images]
            rejected = [post(url, body)[0] for body in INVALID] if day == 0 else []
            records = read_jsonl(files['requests'], first_line)
            served = [r for r in records if r['status'] == 200]
            check = drift_check(reference, [r['input_mean'] for r in served])
            accuracy = float(np.mean(np.asarray(predictions) == data['labels'][chosen]))
            check = dict(date=today, scenario=scenario, pixel_shift=shift, requests=len(records),
                         rejected_requests=len(records) - len(served), accuracy=accuracy, **check)
            checks.append(check)
            append_jsonl(files['drift_checks'], check)
            if check['alert']:
                append_jsonl(files['alerts'], dict(date=today, type='drift', severity='warning',
                                                   message=f"input drift detected: {check['reason']}"))
            decision = retraining_decision(checks, metadata['regression_accuracy'])
            append_jsonl(files['retraining_decisions'], decision)
            if decision['retrain']:
                append_jsonl(files['alerts'], dict(date=today, type='retraining_trigger', severity='critical',
                                                   message=f"retraining triggered: {decision['reason']}"))
            rows.append(dict(check, retrain=decision['retrain'], decision=decision['reason'],
                             rejected_statuses=' '.join(str(s) for s in rejected)))
            print(f"{today} {scenario}: KS p={check['ks_p_value']:.2e}, PSI={check['psi']:.3f}, "
                  f"accuracy={accuracy:.3f}, alert={check['alert']}, retrain={decision['retrain']}", flush=True)
    save_csv(RESULTS / 'drift_simulation.csv', rows)


if __name__ == '__main__':
    main()
