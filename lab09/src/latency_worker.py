import importlib.util
import json
import sys
from contextlib import nullcontext
from time import perf_counter_ns

import numpy as np


def elapsed(start):
    return (perf_counter_ns() - start) / 1e6


def pytorch_runner(model_path, models_path, threads):
    start = perf_counter_ns()
    import torch
    import_ms = elapsed(start)
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    start = perf_counter_ns()
    spec = importlib.util.spec_from_file_location('lab03_models', models_path)
    models = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(models)
    model = models.make_model('CNN')
    model.load_state_dict(torch.load(model_path, weights_only=True))
    model.eval()
    load_ms = elapsed(start)
    return import_ms, load_ms, model, torch.from_numpy, torch.inference_mode()


def onnxruntime_runner(model_path, threads):
    start = perf_counter_ns()
    import onnxruntime as ort
    import_ms = elapsed(start)
    start = perf_counter_ns()
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    session = ort.InferenceSession(str(model_path), options, providers=['CPUExecutionProvider'])
    load_ms = elapsed(start)
    run = lambda x: session.run(['logits'], {'images': x})
    return import_ms, load_ms, run, np.ascontiguousarray, nullcontext()


def main():
    runtime, threads, warmup, repetitions, inputs_path, model_path = sys.argv[1:7]
    threads, calls = int(threads), int(warmup) + int(repetitions)
    if runtime == 'pytorch':
        import_ms, load_ms, run, convert, context = pytorch_runner(model_path, sys.argv[7], threads)
    else:
        import_ms, load_ms, run, convert, context = onnxruntime_runner(model_path, threads)
    images = np.load(inputs_path)
    inputs = [convert(images[i:i + 1]) for i in range(calls)]
    measured = []
    with context:
        for x in inputs:
            start = perf_counter_ns()
            run(x)
            measured.append(elapsed(start))
    print(json.dumps(dict(runtime=runtime, import_ms=import_ms, load_ms=load_ms, calls=measured)))


if __name__ == '__main__':
    main()
