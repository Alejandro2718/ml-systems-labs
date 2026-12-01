import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import PHYSICAL_CORES, RESULTS, WARMUP

NAMES = {'pytorch': 'PyTorch', 'onnxruntime': 'ONNX Runtime'}
COLORS = {'pytorch': 'tab:blue', 'onnxruntime': 'tab:orange'}


def finish(fig, name):
    fig.tight_layout()
    fig.savefig(RESULTS / name, dpi=160)
    plt.close(fig)


def latency_plots(calls, runs):
    measured = calls.loc[calls.phase.eq('measured')]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, runtime in zip(axes, NAMES):
        values = measured.loc[measured.runtime.eq(runtime), 'latency_ms']
        ax.hist(values, bins=60, color=COLORS[runtime], alpha=0.8)
        for q, style in [(50, '-'), (95, '--'), (99, ':')]:
            value = np.percentile(values, q)
            ax.axvline(value, color='black', linestyle=style, label=f'p{q} = {value:.4f} ms')
        ax.set(xlabel='Single-sample latency (ms)', ylabel='Calls', yscale='log',
               title=f'{NAMES[runtime]}: {len(values)} calls from {runs.run.nunique()} processes')
        ax.legend(fontsize=8)
    finish(fig, 'latency_histogram.png')

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for runtime in NAMES:
        part = calls.loc[calls.runtime.eq(runtime)].groupby('call').latency_ms
        index = part.median().index
        axes[0].plot(index, part.median(), color=COLORS[runtime], label=f'{NAMES[runtime]} median')
        axes[0].fill_between(index, part.min(), part.max(), color=COLORS[runtime], alpha=0.2,
                             label=f'{NAMES[runtime]} min-max')
    axes[0].axvspan(0.5, WARMUP + 0.5, color='grey', alpha=0.15, label='Warm-up calls')
    axes[0].set(xlabel='Call number in a fresh process', ylabel='Latency (ms)', yscale='log',
                title='Cold start: every call of every process')
    axes[0].legend(fontsize=7)
    summary = runs.groupby('runtime')[['import_ms', 'load_ms', 'first_call_ms', 'p50_ms']].median()
    labels = ['Import runtime', 'Load model', 'First call', 'Steady p50']
    width = 0.38
    for offset, runtime in zip((-width / 2, width / 2), NAMES):
        values = summary.loc[runtime].to_numpy()
        bars = axes[1].bar(np.arange(4) + offset, values, width, color=COLORS[runtime], label=NAMES[runtime])
        axes[1].bar_label(bars, labels=[f'{v:.3g}' for v in values], fontsize=7)
    axes[1].set(xticks=range(4), xticklabels=labels, ylabel='Median over processes (ms)', yscale='log',
                title='Start-up costs before steady state')
    axes[1].legend(fontsize=8)
    finish(fig, 'cold_start.png')

    fig, ax = plt.subplots(figsize=(6, 4))
    for position, runtime in enumerate(NAMES):
        values = runs.loc[runs.runtime.eq(runtime), 'p50_ms']
        ax.scatter(np.full(len(values), position) + np.linspace(-0.08, 0.08, len(values)), values,
                   color=COLORS[runtime], alpha=0.8)
        ax.hlines(values.median(), position - 0.2, position + 0.2, color='black')
    ax.set(xticks=[0, 1], xticklabels=list(NAMES.values()), ylabel='p50 latency per process (ms)', yscale='log',
           title='Run-to-run variation, 10 processes each')
    finish(fig, 'runtime_comparison.png')


def scaling_plots(batches, threads):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    errors = [batches.throughput_images_s - batches.throughput_round_min,
              batches.throughput_round_max - batches.throughput_images_s]
    axes[0].errorbar(batches.batch_size, batches.throughput_images_s, yerr=errors, fmt='o-', capsize=3,
                     label='Median of 3 rounds (bars: round range)')
    plateau = batches.loc[batches.plateau_batch].iloc[0]
    axes[0].axhline(0.9 * batches.throughput_images_s.max(), color='grey', linestyle='--', label='90% of maximum')
    axes[0].annotate(f'Plateau at batch {plateau.batch_size}', (plateau.batch_size, plateau.throughput_images_s),
                     textcoords='offset points', xytext=(-90, 10), fontsize=8)
    axes[0].set(xscale='log', xlabel='Batch size', ylabel='Images per second', title='Throughput, 4 threads')
    axes[0].set_xticks(batches.batch_size, [str(b) for b in batches.batch_size])
    axes[0].legend(fontsize=8)
    axes[1].plot(batches.batch_size, batches.median_ms / batches.batch_size * 1000, 'o-')
    axes[1].set(xscale='log', yscale='log', xlabel='Batch size', ylabel='Time per image (µs)',
                title='Cost per image falls as fixed overhead is shared')
    axes[1].set_xticks(batches.batch_size, [str(b) for b in batches.batch_size])
    finish(fig, 'batch_scaling.png')

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    counts = sorted(threads.threads.unique())
    ax.plot(counts, counts, 'k--', label='Ideal linear speedup')
    for batch, part in threads.groupby('batch_size'):
        ax.plot(part.threads, part.speedup, 'o-', label=f'Batch {batch}')
    ax.axvline(PHYSICAL_CORES, color='grey', linestyle=':', label='Physical cores')
    ax.set(xscale='log', yscale='log', xlabel='Intra-op threads', ylabel='Speedup over 1 thread',
           title='Thread scaling of CNN inference')
    ax.set_xticks(counts, [str(c) for c in counts])
    ax.legend(fontsize=8)
    finish(fig, 'thread_scaling.png')


def roofline_plot(points, peaks):
    peak = peaks.peak_gflops_base
    bandwidth = peaks.peak_bandwidth_gbs
    intensity = np.logspace(-2, 3, 200)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(intensity, np.minimum(peak, intensity * bandwidth), 'k-',
            label=f'Roof: {peak:.0f} GFLOP/s (base clock), {bandwidth:.1f} GB/s')
    ax.axhline(peaks.peak_gflops_boost, color='grey', linestyle=':',
               label=f'Upper bound at boost clock: {peaks.peak_gflops_boost:.0f} GFLOP/s')
    ax.axvline(peaks.ridge_flop_per_byte, color='grey', linestyle='--',
               label=f'Ridge point: {peaks.ridge_flop_per_byte:.1f} FLOP/byte')
    styles = {'matmul': ('o', 'tab:blue', 'Matrix multiply n'), 'elementwise_add': ('s', 'tab:orange', 'Add N'),
              'cnn_inference': ('^', 'tab:green', 'CNN batch')}
    for workload, part in points.groupby('workload'):
        marker, color, label = styles[workload]
        ax.scatter(part.arithmetic_intensity, part.achieved_gflops, marker=marker, color=color, s=50,
                   label=label.rsplit(' ', 1)[0])
        labels = {}
        for _, row in part.iterrows():
            text = f'2^{int(np.log2(row["size"]))}' if workload == 'elementwise_add' else str(int(row['size']))
            key = (row.arithmetic_intensity, round(float(np.log10(row.achieved_gflops)), 2))
            labels[key] = f'{labels[key]}, {text}' if key in labels else text
        for number, ((x, y), text) in enumerate(labels.items()):
            ax.annotate(text, (x, 10 ** y), textcoords='offset points', fontsize=7,
                        xytext=(6, -3) if number % 2 == 0 or workload != 'elementwise_add' else (-42, -3))
    ax.set(xscale='log', yscale='log', xlabel='Arithmetic intensity (FLOP per byte of DRAM traffic)',
           ylabel='Achieved GFLOP/s', title='Roofline, AMD Ryzen 9 7945HX, 16 threads, FP32')
    ax.legend(fontsize=7, loc='upper left')
    finish(fig, 'roofline.png')


def main():
    plt.rcParams.update({'font.size': 10, 'axes.grid': True, 'grid.alpha': 0.25})
    latency_plots(pd.read_csv(RESULTS / 'latency_calls.csv'), pd.read_csv(RESULTS / 'latency_runs.csv'))
    scaling_plots(pd.read_csv(RESULTS / 'batch_scaling.csv'), pd.read_csv(RESULTS / 'thread_scaling.csv'))
    roofline_plot(pd.read_csv(RESULTS / 'roofline.csv'), pd.read_csv(RESULTS / 'roofline_peaks.csv').iloc[0])


if __name__ == '__main__':
    main()
