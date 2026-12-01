# Lab 9: Benchmarking and Acceleration Concepts

## 1. Goal

I benchmarked single-sample inference of my Fashion-MNIST CNN under a protocol written before any measurement. I report latency percentiles, cold-start costs, batch and thread scaling, a roofline classification of matrix multiplication, element-wise addition and the CNN itself, energy and carbon estimates for training and inference, and a statistically checked comparison of PyTorch and ONNX Runtime.

## 2. Method

[protocol.md](protocol.md) defines the workload, metrics, procedure, controlled conditions and decision rules. It was committed to the repository before the first measurement. The scripts implement it as written. Run everything from the repository root with `.\.venv\Scripts\python.exe lab09\src\run_lab.py`; Lab 3 must have been run first because its CNN checkpoint is used.

The model is the Lab 3 CNN (Conv 1→16, pool, Conv 16→32, pool, Linear 1568→10). It has 20,490 parameters and 1.03 M MACs (2.06 MFLOP) per image, and was loaded from its trained checkpoint. Its test accuracy here, 89.27%, matches Lab 3, which confirms the same weights and normalization. The inputs are 110 real test images chosen with seed 42 ([latency_inputs.csv](results/latency_inputs.csv)).

- **Single-sample latency.** Each runtime ran in 10 fresh Python processes, alternating PyTorch and ONNX Runtime. Each process makes 10 warm-up calls and then 100 timed calls with `perf_counter_ns`, one image per call, using 4 intra-op threads and 1 inter-op thread. Each process also records import time, model load time and every warm-up call, which gives the cold-start data.
- **Batch and thread scaling.** These run in one process: batch sizes 1–128 with 4 threads, and 1, 2, 4, 8, 16 and 32 threads with batch sizes 1 and 128. Each setting has 10 warm-ups and 100 repetitions, repeated in 3 rounds with a new seeded order each round. The median of the round medians is reported.
- **Roofline.** FP32 `torch.mm` for n = 128–2048 and `torch.add(a, b, out=c)` for N = 2^16–2^26 run with 16 threads, one per physical core. The CNN is also timed at batch 1 and 128 under the same conditions.
- **Energy.** CodeCarbon 2.4.2 in offline mode for Poland wraps one training run (the Lab 3 recipe: 5 epochs, batch 128, Adam 0.001) and one inference run (all 10,000 test images, one at a time).
- **ONNX.** The model is exported with opset 17 and checked on all 10,000 test images: the maximum logit difference was 1.3e-5 (tolerance 1e-4) with 100% prediction agreement ([onnx_check.csv](results/onnx_check.csv)).

### Conditions and deviations

[environment.csv](results/environment.csv) records the system under test:
- **CPU:** AMD Ryzen 9 7945HX, 16 cores and 32 threads, 64 MB L3.
- **Memory:** 2 × 16 GB DDR5-4800.
- **Power and load:** AC power. Background CPU load was 5.1% over 5 s, below the 10% limit.
- **Software:** Windows 11, PyTorch 2.3.1 (OpenMP, oneDNN, Intel MKL) and ONNX Runtime 1.18.0. All versions are in [versions.txt](results/versions.txt).

There were three deviations from the protocol:
1. **Power plan.** The active Windows power plan was the vendor's **Silent** profile, which limits CPU power. I recorded it rather than change a system setting. All absolute numbers are for this power mode and are lower than a performance mode would give.
2. **Within-process latency variation.** Batch-1 latency measured inside one long process changed between moments: 0.26 ms in the batch study, and round medians between 0.32 and 0.54 ms in the thread study, both with 4 threads. Clock speed changes under the power limit are the likely cause. For this reason, the main latency claim relies on the fresh-process repetitions, and the scaling results are read as relative values.
3. **Energy repetitions.** I executed the energy measurement three times while adding the GPU columns to the output. The training energy totals were 4.89, 4.57 and 4.88 kJ, so the estimate itself varies by about 7%. The table shows the final execution.

## 3. Results

### Single-sample latency and cold start

| Runtime | p50 | p95 | p99 | Range of the 10 per-process p50s | Run-to-run CV |
| --- | --- | --- | --- | --- | --- |
| PyTorch | 0.359 ms | 0.507 ms | 0.737 ms | 0.335–0.389 ms | 4.4% |
| ONNX Runtime | 0.052 ms | 0.061 ms | 0.070 ms | 0.051–0.053 ms | 1.0% |

The percentiles pool all 1,000 timed calls (10 processes × 100) for each runtime. Within a single 100-call process, p99 is close to the slowest call; the per-process medians of p95 and p99 are 0.498 and 0.669 ms for PyTorch. Details: [latency_summary.csv](results/latency_summary.csv), [latency_runs.csv](results/latency_runs.csv) and every call in [latency_calls.csv](results/latency_calls.csv).

![Latency histogram](results/latency_histogram.png)

The PyTorch distribution has a long right tail: p99 is twice p50. These occasional slow calls come from operating-system scheduling, interrupts and thread wake-up. ONNX Runtime has a much tighter distribution.

![Cold start](results/cold_start.png)

| Cold-start cost (median of 10 processes) | PyTorch | ONNX Runtime |
| --- | --- | --- |
| Import the runtime | 3,376 ms | 116 ms |
| Load model or create session | 5.5 ms | 19.1 ms |
| First inference call | 4.49 ms (12.5× steady p50) | 0.27 ms (5.1× steady p50) |
| Time to first prediction | about 3.39 s | about 0.14 s |

The first call is slow because the runtime allocates memory, creates kernel primitives and fills caches. PyTorch's calls 2–9 are still 8–27% above its steady state and ONNX Runtime's 4–37%, which is why the protocol excludes warm-up calls from the percentiles. For a service that starts on demand, PyTorch's start-up (import, load and first call) costs about 9,400× one steady inference, mostly from importing the library.

### Throughput against batch size

| Batch | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Images/s | 3,880 | 3,946 | 5,861 | 8,187 | 11,038 | 11,044 | 12,291 | 12,846 |
| Share of maximum | 30% | 31% | 46% | 64% | 86% | 86% | 96% | 100% |

![Batch scaling](results/batch_scaling.png)

Throughput rose 3.3× from batch 1 to 128. Batching shares the fixed per-call cost (Python dispatch, kernel launch and thread synchronization) across more images, and larger batches give the kernels more work for each thread. By the pre-declared rule (the smallest batch with at least 90% of the maximum), throughput stops improving at **batch 64**. The practical knee is at batch 16: 16 to 32 gave no gain, and the last two doublings added only 16%. Details: [batch_scaling.csv](results/batch_scaling.csv).

### Thread scaling

| Threads | 1 | 2 | 4 | 8 | 16 (physical cores) | 32 (max) |
| --- | --- | --- | --- | --- | --- | --- |
| Batch 128 speedup | 1.00× | 1.90× | 3.59× | 4.97× | 7.16× | 7.72× |
| Batch 128 efficiency | 100% | 95% | 90% | 62% | 45% | 24% |
| Batch 1 speedup | 1.00× | 1.23× | 0.99× | 1.29× | 0.96× | 0.87× |

![Thread scaling](results/thread_scaling.png)

Batch 128 scales almost ideally up to 4 threads and then falls away from the ideal line. The serial parts of the model (Python dispatch, pooling, the small final layer) do not parallelize, so by Amdahl's law they cap the speedup. Synchronization also costs more as threads are added. Under the Silent power limit, the all-core clock is lower than the clock with few active cores. The 16 extra SMT threads added only 8%, because two threads on one core share its vector units.

Batch 1 does not scale at all. One image has only 1 M MACs, too little work to split, and every additional thread adds wake-up and synchronization cost. The batch-1 differences between thread counts are within the measurement variation (the round ranges overlap), so the honest conclusion is "no speedup" rather than a best thread count. Details: [thread_scaling.csv](results/thread_scaling.csv).

### Roofline

AMD does not publish a FLOP/s figure, so I derived the peaks from AMD's published specifications for the Ryzen 9 7945HX ([roofline_peaks.csv](results/roofline_peaks.csv)):
- **Compute:** 16 Zen 4 cores, each issuing two 256-bit FMA per cycle (8 FP32 lanes × 2 FLOP × 2 = 32 FLOP/cycle). At the 2.5 GHz base clock this is 16 × 32 × 2.5 GHz = **1,280 GFLOP/s**. The 5.4 GHz maximum boost is a single-core figure, so 2,765 GFLOP/s is only an upper bound.
- **Memory:** two DDR5 channels of 8 bytes at the installed 4,800 MT/s give **76.8 GB/s**. AMD supports up to DDR5-5200, which would give 83.2 GB/s.
- **Ridge point:** 1,280 / 76.8 = **16.7 FLOP/byte**.

The arithmetic intensity of n × n matrix multiplication is 2n³ / (3 · 4 · n²) = n/6 FLOP/byte. For addition it is N / (3 · 4 · N) = 1/12 FLOP/byte. Both use the minimum DRAM traffic from the manual's formulas.

| Workload | Size | Intensity (FLOP/byte) | Achieved | Share of peak | Classification |
| --- | --- | --- | --- | --- | --- |
| Matrix multiply | 128 | 21 | 66 GFLOP/s | 5% | compute-bound |
| Matrix multiply | 256 | 43 | 244 GFLOP/s | 19% | compute-bound |
| Matrix multiply | 512 | 85 | 365 GFLOP/s | 29% | compute-bound |
| Matrix multiply | 1024 | 171 | 427 GFLOP/s | 33% | compute-bound |
| Matrix multiply | 2048 | 341 | 518 GFLOP/s | 40% | compute-bound |
| Add | 2^16 (0.8 MB total) | 0.083 | 64 GB/s | 83% of DRAM | memory-bound |
| Add | 2^18 (3 MB) | 0.083 | 160 GB/s | above DRAM (cache) | memory-bound |
| Add | 2^20 (12 MB) | 0.083 | 320 GB/s | above DRAM (cache) | memory-bound |
| Add | 2^22 (48 MB) | 0.083 | 318 GB/s | above DRAM (cache) | memory-bound |
| Add | 2^24 (192 MB) | 0.083 | 36 GB/s | 46% of DRAM | memory-bound |
| Add | 2^26 (768 MB) | 0.083 | 31 GB/s | 40% of DRAM | memory-bound |
| CNN inference | batch 1 | 24 | 3.2 GFLOP/s | 0.25% | overhead-bound |
| CNN inference | batch 128 | 541 | 49 GFLOP/s | 3.8% | compute-bound, poorly utilized |

![Roofline](results/roofline.png)

- **Matrix multiplication** is compute-bound at every size, because its intensity is above the ridge point. Efficiency rises with size, from 5% to 40% of the base-clock peak. Large matrices reuse each loaded value many times from cache and keep the FMA units busy. At n = 128, one multiplication takes 63 µs, so splitting it over 16 threads costs more than it gains. The remaining gap to the peak comes from the Silent power limit and sustained all-core clocks below 2.5 GHz. MKL's code path on AMD processors may also be a factor.
- **Element-wise addition** is memory-bound at every size: it does one FLOP for every 12 bytes moved. While its three arrays fit in the 16 MB of L2 and 64 MB of L3, it reaches 320 GB/s, above the DRAM roof, because the data never leaves the caches. Above 2^24 elements the data must come from DRAM, and bandwidth drops to 31–36 GB/s, 40–46% of the theoretical peak. A write normally reads the destination line first (write-allocate), so the real traffic is 4 · 4 · N. Counting it gives 41–47 GB/s, 53–62% of the peak.
- **The CNN** is the most useful case. At batch 1 its intensity (24) is above the ridge point, so the roofline would call it compute-bound, but it reaches only 0.25% of the compute peak. Neither roof limits it. Fixed per-call overhead does: dispatch, kernel launches and thread synchronization around 2 MFLOP of work. At batch 128 it is compute-bound but still uses only 3.8% of the peak, because convolutions with 16 and 32 channels give the kernels small matrices, like the n = 128 multiplication. A roofline gives an upper bound; it does not show framework overhead.

Details: [roofline.csv](results/roofline.csv).

### Energy and carbon

| Run | Wall time | CodeCarbon total | CPU + RAM part | Per sample (CPU + RAM) | CO₂eq total |
| --- | --- | --- | --- | --- | --- |
| Training, 5 epochs (275,000 sample passes) | 65.7 s | 4,883 J (1.36 Wh) | 3,558 J | 12.9 mJ per training sample | 0.86 g |
| Inference, 10,000 images at batch 1 | 2.3 s | 245 J | 124 J | 12.4 mJ per image | 0.043 g |

The newly trained model reached 89.27% test accuracy, exactly the Lab 3 result, because training is deterministic with the same seed, data order and recipe. Details: [energy_carbon.csv](results/energy_carbon.csv).

Using the CPU + RAM estimate (3,558 J ÷ 12.4 mJ), one training run costs as much energy as about **288,000 single-image inferences** (200,000 using CodeCarbon's total). A deployed model that serves more than a few hundred thousand requests therefore spends more energy on inference than on training. This is the training-versus-inference point of Chapter 18.3.4. Per sample, a batch-1 inference cost about as much as a training sample. Training runs at batch 128 and makes good use of the CPU, while single-image inference wastes most of its time on overhead.

These numbers are estimates:
- **CPU power.** CodeCarbon cannot read power sensors for this AMD CPU on Windows, so it assumes a constant 42.5 W for the CPU. The CPU energy is therefore just 42.5 W × time; it cannot show that a busier CPU uses more power.
- **RAM power.** RAM power (11.7 W for 32 GB) comes from a per-gigabyte rule of thumb, not a measurement.
- **GPU.** The total includes a real sensor reading from the laptop's RTX 4080 GPU, which my CPU-only workload did not use. Over 65.7 s it averaged 20 W. Over the 2.3 s inference window the value (53 W) is unreliable, because CodeCarbon samples power only once per second.
- **Carbon.** Carbon uses Poland's annual average grid intensity, 633 g CO₂eq/kWh, not the hour-by-hour mix. It excludes the energy and carbon of manufacturing the hardware, power-supply losses, the screen and cooling.
- **Repeatability.** Repeated executions differed by about 7%.

### PyTorch against ONNX Runtime

| | PyTorch | ONNX Runtime |
| --- | --- | --- |
| Median of per-process p50 | 0.361 ms | 0.052 ms |
| Range over 10 processes | 0.335–0.389 ms | 0.051–0.053 ms |

![Runtime comparison](results/runtime_comparison.png)

ONNX Runtime was 6.96× faster at batch 1. The difference of medians is 0.309 ms, with a 95% bootstrap confidence interval of [0.291, 0.316] ms that excludes zero. The two ranges of per-process medians do not overlap, and a Mann–Whitney U test gives p = 0.0002. Under the pre-declared rule, **the difference exceeds the run-to-run variation**. The largest PyTorch variation between processes (0.054 ms) is about one sixth of the difference.

The reason is per-call overhead, not arithmetic. The model has only 2 MFLOP per image. ONNX Runtime runs a pre-optimized graph from C++ with fused operators. Eager PyTorch passes every layer through the Python interpreter and its operator dispatcher. Both runtimes give the same predictions. The conclusion applies to this small model at batch 1 on this CPU: at large batch sizes, where the arithmetic dominates, the gap would be smaller (Lab 8 measured 1.6× for a larger CNN at batch 128). Details: [runtime_comparison.csv](results/runtime_comparison.csv).

## 4. Conclusions

1. A benchmark has to be defined before measuring and repeated. One process was 16% faster than another, cold start is 12× steady state, and a long single process drifted by up to 2× under the laptop's power limit. Percentiles over independent repetitions, with the conditions recorded, are needed before any claim.
2. Hardware peaks only bound performance. Large matrix multiplication reached 40% of the compute peak, and streaming addition 40–46% of DRAM bandwidth. The small CNN reached under 4% of peak even at batch 128, because overhead and small convolutions dominate. Batching and threads help only when each call contains enough work.
3. The runtime choice and the serving pattern matter more than raw FLOPs for this model. ONNX Runtime cut batch-1 latency by 7× (well beyond run-to-run variation) and start-up time by 25×. Over a few hundred thousand requests, inference energy exceeds the energy of training the model.

Sources: supplied Lab 9 manual; Vijay Janapa Reddi, Introduction to Machine Learning Systems, Chapter 11 (§11.3 AI compute primitives, §11.4 AI memory systems), Chapter 12 (§§12.4–12.8 benchmark components, granularity, training, inference and energy measurement; §12.9 challenges and limitations) and Chapter 18 (§18.3 AI carbon footprint, §18.3.4 training vs. inference impact); Williams, Waterman and Patterson (2009), Roofline: An Insightful Visual Performance Model for Multicore Architectures; AMD Ryzen 9 7945HX product specifications; CodeCarbon and ONNX Runtime documentation.
