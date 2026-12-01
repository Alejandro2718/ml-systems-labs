import numpy as np
import torch

from common import (BATCH_SIZES, RESULTS, SEED, THREAD_COUNTS, THREADS, lab07, load_cnn, median_of, round_orders,
                    save_csv, setup, time_calls)

THREAD_BATCHES = [1, 128]


def images(test, count):
    order = torch.randperm(len(test), generator=torch.Generator().manual_seed(SEED))[:count]
    return torch.stack([test[int(i)][0] for i in order])


@torch.inference_mode()
def measure(model, settings, inputs):
    samples = {setting: [] for setting in settings}
    for order in round_orders(settings):
        for setting in order:
            threads, batch = setting
            torch.set_num_threads(threads)
            samples[setting].append(time_calls(lambda: model(inputs[:batch])))
    torch.set_num_threads(THREADS)
    return samples


def batch_study(model, inputs):
    samples = measure(model, [(THREADS, b) for b in BATCH_SIZES], inputs)
    rows = []
    for (_, batch), rounds in samples.items():
        medians = [float(np.median(r)) for r in rounds]
        median_ms = median_of(medians)
        rows.append(dict(batch_size=batch, threads=THREADS, median_ms=median_ms,
                         p95_ms=float(np.percentile(np.concatenate(rounds), 95)),
                         round_min_ms=min(medians), round_max_ms=max(medians),
                         throughput_images_s=batch / median_ms * 1000,
                         throughput_round_min=batch / max(medians) * 1000,
                         throughput_round_max=batch / min(medians) * 1000))
    best = max(r['throughput_images_s'] for r in rows)
    plateau = min(r['batch_size'] for r in rows if r['throughput_images_s'] >= 0.9 * best)
    for row in rows:
        row['fraction_of_max'] = row['throughput_images_s'] / best
        row['plateau_batch'] = row['batch_size'] == plateau
        print(f"batch {row['batch_size']}: {row['throughput_images_s']:,.0f} images/s", flush=True)
    save_csv(RESULTS / 'batch_scaling.csv', rows)


def thread_study(model, inputs):
    samples = measure(model, [(t, b) for b in THREAD_BATCHES for t in THREAD_COUNTS], inputs)
    medians = {key: median_of([float(np.median(r)) for r in rounds]) for key, rounds in samples.items()}
    rows = []
    for (threads, batch), median_ms in medians.items():
        speedup = medians[(1, batch)] / median_ms
        rows.append(dict(threads=threads, batch_size=batch, median_ms=median_ms,
                         round_min_ms=min(float(np.median(r)) for r in samples[(threads, batch)]),
                         round_max_ms=max(float(np.median(r)) for r in samples[(threads, batch)]),
                         throughput_images_s=batch / median_ms * 1000, speedup=speedup, ideal_speedup=threads,
                         parallel_efficiency=speedup / threads))
        print(f"threads {threads}, batch {batch}: {median_ms:.3f} ms, speedup {speedup:.2f}x", flush=True)
    save_csv(RESULTS / 'thread_scaling.csv', sorted(rows, key=lambda r: (r['batch_size'], r['threads'])))


def main():
    setup()
    model = load_cnn()
    _, _, test = lab07().load_data()
    inputs = images(test, max(BATCH_SIZES))
    batch_study(model, inputs)
    thread_study(model, inputs)


if __name__ == '__main__':
    main()
