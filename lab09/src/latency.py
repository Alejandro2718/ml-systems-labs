import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from scipy.stats import mannwhitneyu

from common import (CHECKPOINT, INPUTS, ONNX_PATH, PROCESS_RUNS, REPETITIONS, RESULTS, ROOT, SEED, THREADS,
                    WARMUP, lab07, load_cnn, percentiles, save_csv, setup)

WORKER = Path(__file__).resolve().parent / 'latency_worker.py'
RUNTIMES = ['pytorch', 'onnxruntime']
BOOTSTRAP = 10000


def prepare_inputs(test):
    order = torch.randperm(len(test), generator=torch.Generator().manual_seed(SEED))[:WARMUP + REPETITIONS]
    images = torch.stack([test[int(i)][0] for i in order]).numpy().astype(np.float32)
    np.save(INPUTS, images)
    save_csv(RESULTS / 'latency_inputs.csv', [dict(call=n + 1, test_index=int(i)) for n, i in enumerate(order)])


@torch.inference_mode()
def export_and_check(model, test):
    torch.onnx.export(model, torch.zeros(1, 1, 28, 28), ONNX_PATH, opset_version=17, input_names=['images'],
                      output_names=['logits'], dynamic_axes={'images': {0: 'batch'}, 'logits': {0: 'batch'}})
    onnx.checker.check_model(onnx.load(ONNX_PATH))
    options = ort.SessionOptions()
    options.intra_op_num_threads = THREADS
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(ONNX_PATH), options, providers=['CPUExecutionProvider'])
    images = torch.stack([x for x, _ in test])
    labels = torch.tensor([int(y) for _, y in test])
    reference = model(images)
    exported = torch.from_numpy(session.run(['logits'], {'images': images.numpy()})[0])
    difference = float((reference - exported).abs().max())
    row = dict(opset=17, onnxruntime=ort.__version__, onnx_bytes=ONNX_PATH.stat().st_size, test_images=len(labels),
               max_abs_logit_difference=difference, tolerance=1e-4, within_tolerance=difference <= 1e-4,
               prediction_agreement=float((reference.argmax(1) == exported.argmax(1)).float().mean()),
               pytorch_test_accuracy=float((reference.argmax(1) == labels).float().mean()),
               onnx_test_accuracy=float((exported.argmax(1) == labels).float().mean()))
    save_csv(RESULTS / 'onnx_check.csv', [row])
    if not row['within_tolerance']:
        raise AssertionError(f'ONNX output differs by {difference}')
    print(f"ONNX check: max |diff|={difference:.2e}, test accuracy {row['pytorch_test_accuracy']:.4f}", flush=True)


def launch(runtime):
    model = CHECKPOINT if runtime == 'pytorch' else ONNX_PATH
    command = [sys.executable, '-W', 'ignore', str(WORKER), runtime, str(THREADS), str(WARMUP), str(REPETITIONS),
               str(INPUTS), str(model), str(ROOT / 'lab03' / 'src' / 'models.py')]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    return json.loads(result.stdout.strip().splitlines()[-1])


def bootstrap_difference(first, second):
    generator = np.random.default_rng(SEED)
    first, second = np.asarray(first), np.asarray(second)
    samples = [np.median(generator.choice(first, len(first))) - np.median(generator.choice(second, len(second)))
               for _ in range(BOOTSTRAP)]
    return float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))


def compare(runs):
    p50 = {r: [row['p50_ms'] for row in runs if row['runtime'] == r] for r in RUNTIMES}
    low, high = bootstrap_difference(p50['pytorch'], p50['onnxruntime'])
    overlap = min(p50['pytorch']) <= max(p50['onnxruntime']) and min(p50['onnxruntime']) <= max(p50['pytorch'])
    difference = float(np.median(p50['pytorch']) - np.median(p50['onnxruntime']))
    row = dict(metric='per-process p50 latency (ms)', runs_per_runtime=PROCESS_RUNS,
               pytorch_median=float(np.median(p50['pytorch'])), onnxruntime_median=float(np.median(p50['onnxruntime'])),
               difference_pytorch_minus_onnxruntime=difference,
               speed_ratio=float(np.median(p50['pytorch']) / np.median(p50['onnxruntime'])),
               bootstrap_ci95_low=low, bootstrap_ci95_high=high,
               pytorch_run_range=f"{min(p50['pytorch']):.4f}-{max(p50['pytorch']):.4f}",
               onnxruntime_run_range=f"{min(p50['onnxruntime']):.4f}-{max(p50['onnxruntime']):.4f}",
               pytorch_run_cv=float(np.std(p50['pytorch']) / np.mean(p50['pytorch'])),
               onnxruntime_run_cv=float(np.std(p50['onnxruntime']) / np.mean(p50['onnxruntime'])),
               ranges_overlap=overlap,
               mann_whitney_p=float(mannwhitneyu(p50['pytorch'], p50['onnxruntime']).pvalue))
    row['exceeds_run_to_run_variation'] = (not overlap) and (low > 0 or high < 0)
    save_csv(RESULTS / 'runtime_comparison.csv', [row])
    print(f"PyTorch p50 {row['pytorch_median']:.4f} ms vs ONNX Runtime {row['onnxruntime_median']:.4f} ms; "
          f"CI [{low:.4f}, {high:.4f}], exceeds variation: {row['exceeds_run_to_run_variation']}", flush=True)


def main():
    setup()
    model = load_cnn()
    _, _, test = lab07().load_data()
    prepare_inputs(test)
    export_and_check(model, test)
    calls, runs = [], []
    for run in range(1, PROCESS_RUNS + 1):
        for runtime in (RUNTIMES if run % 2 else RUNTIMES[::-1]):
            result = launch(runtime)
            values = result['calls']
            for index, value in enumerate(values, 1):
                calls.append(dict(runtime=runtime, run=run, call=index,
                                  phase='warmup' if index <= WARMUP else 'measured', latency_ms=value))
            measured = values[WARMUP:]
            runs.append(dict(runtime=runtime, run=run, import_ms=result['import_ms'], load_ms=result['load_ms'],
                             first_call_ms=values[0], second_call_ms=values[1],
                             warmup_median_ms=float(np.median(values[:WARMUP])), **percentiles(measured)))
            print(f"{runtime} run {run}: first call {values[0]:.3f} ms, p50 {runs[-1]['p50_ms']:.4f} ms, "
                  f"p99 {runs[-1]['p99_ms']:.4f} ms", flush=True)
    save_csv(RESULTS / 'latency_calls.csv', calls)
    save_csv(RESULTS / 'latency_runs.csv', runs)
    summary = []
    for runtime in RUNTIMES:
        part = [r for r in runs if r['runtime'] == runtime]
        pooled = [c['latency_ms'] for c in calls if c['runtime'] == runtime and c['phase'] == 'measured']
        p50 = [r['p50_ms'] for r in part]
        summary.append(dict(runtime=runtime, runs=len(part), pooled_samples=len(pooled),
                            **{f'pooled_{k}': v for k, v in percentiles(pooled).items()},
                            median_run_p50_ms=float(np.median(p50)),
                            median_run_p95_ms=float(np.median([r['p95_ms'] for r in part])),
                            median_run_p99_ms=float(np.median([r['p99_ms'] for r in part])),
                            run_p50_min_ms=min(p50), run_p50_max_ms=max(p50),
                            median_import_ms=float(np.median([r['import_ms'] for r in part])),
                            median_load_ms=float(np.median([r['load_ms'] for r in part])),
                            median_first_call_ms=float(np.median([r['first_call_ms'] for r in part])),
                            first_call_over_p50=float(np.median([r['first_call_ms'] / r['p50_ms'] for r in part]))))
    save_csv(RESULTS / 'latency_summary.csv', summary)
    compare(runs)


if __name__ == '__main__':
    main()
