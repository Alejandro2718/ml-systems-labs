import numpy as np
import torch
from torch import nn

from common import RESULTS, SEED, accuracy, load_deployed, load_pixels, save_csv, setup

BITS = range(8)
FLIPS = [10, 100, 1000]
TRIALS = 10


def quantize(model):
    layers = [m for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    codes, scales = [], []
    with torch.no_grad():
        for layer in layers:
            scale = layer.weight.abs().max() / 127
            code = torch.round(layer.weight / scale).clamp(-127, 127).to(torch.int8)
            layer.weight.copy_(code.float() * scale)
            codes.append(code)
            scales.append(scale)
    return layers, codes, scales


def load_codes(layers, codes, scales):
    with torch.no_grad():
        for layer, code, scale in zip(layers, codes, scales):
            layer.weight.copy_(code.float() * scale)


def flip(codes, bit, count, generator):
    sizes = np.array([c.numel() for c in codes])
    chosen = torch.randperm(int(sizes.sum()), generator=generator)[:count].numpy()
    flipped = [c.clone() for c in codes]
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    rows = []
    for position in chosen:
        layer = int(np.searchsorted(starts, position, side='right') - 1)
        flat = flipped[layer].view(-1)
        before = int(flat[position - starts[layer]])
        after = int(np.array([before], dtype=np.int8).view(np.uint8)[0] ^ (1 << bit))
        after = int(np.array([after], dtype=np.uint8).view(np.int8)[0])
        flat[position - starts[layer]] = after
        rows.append(abs(after - before))
    return flipped, float(np.mean(rows))


def main():
    setup()
    _, _, test = load_pixels()
    images, labels = test.tensors
    fp32 = accuracy(load_deployed(), images, labels)
    model = load_deployed()
    layers, codes, scales = quantize(model)
    int8 = accuracy(model, images, labels)
    print(f'FP32 {fp32:.4f}, INT8 weights {int8:.4f}, {sum(c.numel() for c in codes):,} weights', flush=True)
    rows = []
    for count in FLIPS:
        for bit in BITS:
            generator = torch.Generator().manual_seed(SEED + 100 * count + bit)
            results, changes = [], []
            for _ in range(TRIALS):
                flipped, change = flip(codes, bit, count, generator)
                load_codes(layers, flipped, scales)
                results.append(accuracy(model, images, labels))
                changes.append(change)
            load_codes(layers, codes, scales)
            rows.append(dict(flips=count, bit=bit, trials=TRIALS, fp32_accuracy=fp32, int8_accuracy=int8,
                             mean_accuracy=float(np.mean(results)), worst_accuracy=float(np.min(results)),
                             mean_drop=int8 - float(np.mean(results)), worst_drop=int8 - float(np.min(results)),
                             mean_code_change=float(np.mean(changes))))
            print(f"{count} flips bit {bit}: mean {rows[-1]['mean_accuracy']:.4f} "
                  f"worst {rows[-1]['worst_accuracy']:.4f}", flush=True)
    save_csv(RESULTS / 'bit_flips.csv', rows)


if __name__ == '__main__':
    main()
