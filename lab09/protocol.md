# Lab 9 Benchmark Protocol

I wrote this protocol before collecting any Lab 9 measurement. The scripts follow it, and the report states every deviation.

## 1. Purpose and question

How fast is single-sample inference of my Fashion-MNIST CNN on this laptop CPU, how does it scale with batch size and threads, and is ONNX Runtime faster than PyTorch by more than the run-to-run variation? A secondary question is where the CPU sits on a roofline (compute-bound or memory-bound) and what one training run and one inference run cost in estimated energy and carbon.

## 2. System under test

- Hardware: AMD Ryzen 9 7945HX laptop CPU (16 cores, 32 threads, 64 MB L3), 2 × 16 GB DDR5. The exact values are recorded by [environment.py](src/environment.py) in `results/environment.csv`.
- Software: Windows 11, Python 3.11.8, PyTorch 2.3.1 (CPU, OpenMP, oneDNN and MKL), ONNX Runtime 1.18.0 (CPUExecutionProvider), CodeCarbon 2.4.2. All package versions are written to `results/versions.txt`.
- Model: the Lab 3 CNN (Conv 1→16, pool, Conv 16→32, pool, Linear 1568→10; 20,490 parameters), loaded from its trained Lab 3 checkpoint. This is the architecture with the best Lab 3 test accuracy (89.27%), which Lab 6 also reused.

## 3. Workload

- Main workload: single-sample inference, batch size 1, input shape 1 × 1 × 28 × 28, float32, normalized with mean 0.2860 and standard deviation 0.3530.
- Inputs: 110 real test images chosen with seed 42, one image per call. Inputs are prepared before timing, so data loading and tensor conversion are not timed.
- Scaling workloads: the same model at batch sizes 1, 2, 4, 8, 16, 32, 64 and 128 with 4 threads, and at 1, 2, 4, 8, 16 (physical cores) and 32 (max logical) threads with batch sizes 1 and 128.
- Micro-benchmarks for the roofline: square FP32 matrix multiplication for n = 128, 256, 512, 1024 and 2048, and FP32 element-wise addition `c = a + b` for N = 2^16 to 2^26 elements.

## 4. Metrics

- Latency in milliseconds per call: p50, p95 and p99. With 100 repetitions, p99 is close to the slowest call, so I also report percentiles over all pooled runs.
- Throughput: images per second = batch size / median batch latency.
- Thread speedup = median time with 1 thread / median time with t threads, compared with ideal linear speedup t.
- Achieved FLOP/s = 2n³ / time for matrix multiplication; achieved bandwidth = 3 · 4 · N / time for addition (two reads and one write of 4-byte values).
- Energy (J, kWh) and carbon (g CO₂eq) from CodeCarbon, as estimates.

## 5. Measurement procedure

1. Seed 42 for Python, NumPy and PyTorch. PyTorch uses deterministic algorithms, 4 intra-op threads (unless the thread study changes it) and 1 inter-op thread. ONNX Runtime uses the same 4 intra-op threads and 1 inter-op thread.
2. Timer: `time.perf_counter_ns` around one forward call, under `torch.inference_mode()` for PyTorch.
3. Every measurement series uses 10 untimed warm-up calls followed by 100 timed repetitions.
4. Run-to-run variation: the single-sample protocol is repeated in 10 fresh Python processes per runtime, alternating PyTorch and ONNX Runtime, so slow drift affects both equally. Each fresh process also records import time, model load time and the first calls, which are the cold-start measurements. The 10 warm-up calls are kept in the raw data but excluded from percentiles.
5. Batch and thread studies run in 3 rounds. Each round visits every setting in a new seeded random order, and the median over the rounds is reported.
6. Roofline micro-benchmarks run with 16 threads, one per physical core, because the published peak is for the whole chip. Each matrix size and vector size has 10 warm-ups and 100 timed repetitions; the 2048 matrix uses 20 repetitions to bound the run time.
7. Energy: one training run (the Lab 3 recipe: 5 epochs, batch 128, Adam, learning rate 0.001, seed 42, 4 threads) and one inference run (all 10,000 test images, one at a time) are each wrapped in a CodeCarbon offline tracker for Poland.

## 6. Controlled conditions (Chapter 12.4 checklist)

- The laptop is plugged in. The power source and the active Windows power plan are recorded before measurement.
- Other applications are closed. Background CPU load is sampled for 5 s before the benchmark and recorded; a load above 10% is reported as a deviation.
- No other benchmark or training runs at the same time.
- Same machine, same build and same input data for every compared configuration.
- The full software environment is recorded, and the raw per-call data is saved so the analysis can be repeated.

## 7. Analysis rules declared in advance

- Throughput "stops improving" at the smallest batch size that reaches at least 90% of the maximum measured throughput.
- A workload is compute-bound when its arithmetic intensity (FLOP per byte of DRAM traffic) is above the ridge point, peak FLOP/s / peak bandwidth, and memory-bound below it. The peaks are derived from AMD's published specifications.
- The PyTorch and ONNX Runtime difference is reported as larger than the run-to-run variation only if both of these hold: the ranges of the 10 per-process p50 values do not overlap, and the 95% bootstrap confidence interval (10,000 resamples, seed 42) for the difference of medians excludes zero.

## 8. Known limitations

- A laptop CPU changes its clock with temperature and power limits; the recorded power plan affects absolute values.
- Windows background services cannot be fully stopped.
- CodeCarbon cannot read power sensors for this AMD CPU on Windows, so it uses a constant CPU power estimate. Energy is therefore power × time, not a measured power difference.
- The results describe this machine and this small model; they do not rank runtimes in general.
