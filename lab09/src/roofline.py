import numpy as np
import torch

from common import (ADD_EXPONENTS, MATMUL_SIZES, PHYSICAL_CORES, RESULTS, ROOT, SEED, lab07, load_cnn, module,
                    save_csv, setup, time_calls)

FLOP_PER_CYCLE = 32
BASE_GHZ = 2.5
BOOST_GHZ = 5.4
MEMORY_CHANNELS = 2
CHANNEL_BYTES = 8
MEMORY_MTS = 4800
PEAK_FLOPS = PHYSICAL_CORES * FLOP_PER_CYCLE * BASE_GHZ * 1e9
BOOST_FLOPS = PHYSICAL_CORES * FLOP_PER_CYCLE * BOOST_GHZ * 1e9
PEAK_BANDWIDTH = MEMORY_CHANNELS * CHANNEL_BYTES * MEMORY_MTS * 1e6
RIDGE = PEAK_FLOPS / PEAK_BANDWIDTH
LARGE_REPETITIONS = 20


def classify(intensity):
    return 'compute-bound' if intensity > RIDGE else 'memory-bound'


def row(workload, size, flops, traffic, values):
    median_s = float(np.median(values)) / 1000
    intensity = flops / traffic
    achieved = flops / median_s
    bandwidth = traffic / median_s
    attainable = min(PEAK_FLOPS, intensity * PEAK_BANDWIDTH)
    return dict(workload=workload, size=size, median_ms=median_s * 1000,
                p95_ms=float(np.percentile(values, 95)), flops=flops, bytes=traffic,
                arithmetic_intensity=intensity, achieved_gflops=achieved / 1e9,
                achieved_bandwidth_gbs=bandwidth / 1e9, attainable_gflops=attainable / 1e9,
                fraction_of_peak_flops=achieved / PEAK_FLOPS, fraction_of_peak_bandwidth=bandwidth / PEAK_BANDWIDTH,
                fraction_of_roof=achieved / attainable, classification=classify(intensity))


@torch.inference_mode()
def main():
    setup(PHYSICAL_CORES)
    generator = torch.Generator().manual_seed(SEED)
    rows = []
    for n in MATMUL_SIZES:
        a, b, c = torch.randn(n, n, generator=generator), torch.randn(n, n, generator=generator), torch.empty(n, n)
        values = time_calls(lambda: torch.mm(a, b, out=c), repetitions=LARGE_REPETITIONS if n >= 2048 else 100)
        rows.append(row('matmul', n, 2 * n ** 3, 3 * 4 * n * n, values))
        print(f"matmul {n}: {rows[-1]['achieved_gflops']:.1f} GFLOP/s", flush=True)
    for exponent in ADD_EXPONENTS:
        n = 2 ** exponent
        a, b, c = torch.randn(n, generator=generator), torch.randn(n, generator=generator), torch.empty(n)
        values = time_calls(lambda: torch.add(a, b, out=c))
        rows.append(row('elementwise_add', n, n, 3 * 4 * n, values))
        print(f"add 2^{exponent}: {rows[-1]['achieved_bandwidth_gbs']:.1f} GB/s", flush=True)
    model = load_cnn()
    macs = module('lab07_models', ROOT / 'lab07' / 'src' / 'models.py').count_macs(model)[0]
    weights = 4 * sum(p.numel() for p in model.parameters())
    _, _, test = lab07().load_data()
    order = torch.randperm(len(test), generator=torch.Generator().manual_seed(SEED))[:128]
    images = torch.stack([test[int(i)][0] for i in order])
    for batch in (1, 128):
        x = images[:batch]
        values = time_calls(lambda: model(x))
        rows.append(row('cnn_inference', batch, 2 * macs * batch, weights + 4 * batch * (784 + 10), values))
        print(f"CNN batch {batch}: {rows[-1]['achieved_gflops']:.2f} GFLOP/s", flush=True)
    save_csv(RESULTS / 'roofline.csv', rows)
    save_csv(RESULTS / 'roofline_peaks.csv', [dict(
        cores=PHYSICAL_CORES, flop_per_cycle_per_core=FLOP_PER_CYCLE, base_ghz=BASE_GHZ, boost_ghz=BOOST_GHZ,
        peak_gflops_base=PEAK_FLOPS / 1e9, peak_gflops_boost=BOOST_FLOPS / 1e9, memory_channels=MEMORY_CHANNELS,
        memory_mts=MEMORY_MTS, peak_bandwidth_gbs=PEAK_BANDWIDTH / 1e9, ridge_flop_per_byte=RIDGE,
        threads=PHYSICAL_CORES)])


if __name__ == '__main__':
    main()
