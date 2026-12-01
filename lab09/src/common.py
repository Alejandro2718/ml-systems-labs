import csv
import importlib.util
import random
import sys
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
import torch

LAB = Path(__file__).resolve().parents[1]
ROOT = LAB.parent
RESULTS = LAB / 'results'
DATA = ROOT / 'data' / 'lab09'
CHECKPOINT = ROOT / 'data' / 'lab03_models' / 'cnn.pth'
INPUTS = DATA / 'inputs.npy'
ONNX_PATH = DATA / 'cnn.onnx'

SEED = 42
THREADS = 4
WARMUP = 10
REPETITIONS = 100
PROCESS_RUNS = 10
ROUNDS = 3
BATCH_SIZES = [1, 2, 4, 8, 16, 32, 64, 128]
PHYSICAL_CORES = 16
LOGICAL_CORES = 32
THREAD_COUNTS = [1, 2, 4, 8, PHYSICAL_CORES, LOGICAL_CORES]
MATMUL_SIZES = [128, 256, 512, 1024, 2048]
ADD_EXPONENTS = [16, 18, 20, 22, 24, 26]
LOAD_LIMIT = 10.0


def module(name, path):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[name])
    return sys.modules[name]


def setup(threads=THREADS):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(threads)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)


def make_cnn():
    return module('lab03_models', ROOT / 'lab03' / 'src' / 'models.py').make_model('CNN')


def load_cnn():
    model = make_cnn()
    model.load_state_dict(torch.load(CHECKPOINT, weights_only=True))
    return model.eval()


def lab07():
    return module('lab07_common', ROOT / 'lab07' / 'src' / 'common.py')


def time_calls(call, warmup=WARMUP, repetitions=REPETITIONS):
    for _ in range(warmup):
        call()
    measured = []
    for _ in range(repetitions):
        start = perf_counter_ns()
        call()
        measured.append((perf_counter_ns() - start) / 1e6)
    return measured


def percentiles(values):
    return dict(p50_ms=float(np.percentile(values, 50)), p95_ms=float(np.percentile(values, 95)),
                p99_ms=float(np.percentile(values, 99)), mean_ms=float(np.mean(values)),
                min_ms=float(np.min(values)), max_ms=float(np.max(values)))


def round_orders(items):
    shuffle = random.Random(SEED)
    for _ in range(ROUNDS):
        order = list(items)
        shuffle.shuffle(order)
        yield order


def median_of(values):
    return float(median(values))


def save_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
