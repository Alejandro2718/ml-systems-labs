import csv
import json
import os
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
ROOT = LAB.parent
MODEL_DIR = LAB / 'model'
RESULTS = LAB / 'results'
LOGS = LAB / 'logs'
DATA = ROOT / 'data' / 'lab10'
MODEL_PATH = MODEL_DIR / 'model.onnx'
METADATA_PATH = MODEL_DIR / 'metadata.json'
REGRESSION_PATH = MODEL_DIR / 'regression_set.npz'
REFERENCE_PATH = MODEL_DIR / 'drift_reference.npz'
REQUEST_LOG = Path(os.environ.get('LAB10_REQUEST_LOG', LOGS / 'requests.jsonl'))

SEED = 42
THREADS = 4
REGRESSION_IMAGES = 1000
WARMUP = 10
REPETITIONS = 100


def load_metadata():
    return json.loads(METADATA_PATH.read_text(encoding='utf-8'))


def save_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
