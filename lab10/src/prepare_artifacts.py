import csv
import hashlib
import importlib.util
import json
import sys

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torchvision import datasets

from common import (DATA, METADATA_PATH, MODEL_DIR, MODEL_PATH, REFERENCE_PATH, REGRESSION_IMAGES, REGRESSION_PATH,
                    RESULTS, ROOT, SEED, THREADS, save_csv)
from preprocessing import normalize_pixels, valid_range

CLASSES = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat', 'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
MEAN, STD = 0.2860, 0.3530
VERSION = 'fashion-cnn-filters50-onnx-v1'


def lab07_module(name):
    key = f'lab07_{name}'
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, ROOT / 'lab07' / 'src' / f'{name}.py')
        sys.modules[key] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[key])
    return sys.modules[key]


def lab08_choice():
    with (ROOT / 'lab08' / 'results' / 'variant_comparison.csv').open(newline='') as file:
        row = next(r for r in csv.DictReader(file) if r['variant'] == 'pruned')
    return row['source_model'], float(row['test_accuracy'])


def main():
    common, models = lab07_module('common'), lab07_module('models')
    common.setup()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    name, lab08_accuracy = lab08_choice()
    shape, _ = models.filter_pruned_teacher(models.teacher_cnn(), int(name.split('_')[1]) / 100)
    model = common.load_state(shape, name)
    torch.onnx.export(model, torch.zeros(1, 1, 28, 28), MODEL_PATH, opset_version=17, input_names=['images'],
                      output_names=['logits'], dynamic_axes={'images': {0: 'batch'}, 'logits': {0: 'batch'}})
    onnx.checker.check_model(onnx.load(MODEL_PATH))

    raw = datasets.FashionMNIST(ROOT / 'data', train=False, download=True)
    indices = torch.randperm(len(raw), generator=torch.Generator().manual_seed(SEED))[:REGRESSION_IMAGES].numpy()
    pixels = raw.data.numpy()[indices]
    labels = raw.targets.numpy()[indices]
    np.savez_compressed(REGRESSION_PATH, pixels=pixels, labels=labels, test_indices=indices)

    train, _, test = common.load_data()
    reference = torch.stack([train[i][0] for i in range(len(train))]).numpy()
    np.savez_compressed(REFERENCE_PATH, image_mean=reference.mean(axis=(1, 2, 3)).astype(np.float32),
                        image_std=reference.std(axis=(1, 2, 3)).astype(np.float32))

    options = ort.SessionOptions()
    options.intra_op_num_threads = THREADS
    session = ort.InferenceSession(str(MODEL_PATH), options, providers=['CPUExecutionProvider'])
    inputs = normalize_pixels(pixels, MEAN, STD)[:, None]
    exported = session.run(['logits'], {'images': inputs})[0]
    with torch.inference_mode():
        reference_inputs = torch.stack([test[int(i)][0] for i in indices])
        original = model(reference_inputs).numpy()
    preprocessing_difference = float(np.abs(inputs - reference_inputs.numpy()).max())
    logit_difference = float(np.abs(exported - original).max())
    accuracy = float((exported.argmax(1) == labels).mean())
    if preprocessing_difference > 1e-5 or logit_difference > 1e-4:
        raise AssertionError('Service preprocessing or ONNX output does not match the PyTorch model')
    low, high = valid_range(MEAN, STD)
    metadata = dict(model_version=VERSION, source_checkpoint=f'data/lab07/{name}.pth', source_lab='Lab 7 and Lab 8',
                    runtime='onnxruntime', opset=17, onnx_sha256=hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest(),
                    input_schema=dict(shape=[28, 28], dtype='float32', normalization='(pixel / 255 - mean) / std',
                                      mean=MEAN, std=STD, min=low, max=high),
                    output_schema=dict(probabilities=10, classes=CLASSES),
                    lab08_test_accuracy=lab08_accuracy, regression_threshold=round(lab08_accuracy - 0.02, 4),
                    regression_images=REGRESSION_IMAGES, regression_accuracy=accuracy, threads=THREADS)
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    save_csv(RESULTS / 'artifact_check.csv', [dict(
        model_version=VERSION, source=name, onnx_bytes=MODEL_PATH.stat().st_size, lab08_test_accuracy=lab08_accuracy,
        regression_threshold=metadata['regression_threshold'], regression_accuracy=accuracy,
        max_preprocessing_difference=preprocessing_difference, max_logit_difference=logit_difference,
        reference_images=len(reference), regression_set_bytes=REGRESSION_PATH.stat().st_size,
        reference_bytes=REFERENCE_PATH.stat().st_size)])
    print(f'{VERSION}: regression accuracy {accuracy:.4f} (threshold {metadata["regression_threshold"]}), '
          f'max logit difference {logit_difference:.2e}', flush=True)


if __name__ == '__main__':
    main()
