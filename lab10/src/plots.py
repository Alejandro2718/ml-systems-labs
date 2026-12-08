import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import LOGS, REFERENCE_PATH, RESULTS, load_metadata
from monitoring import KS_ALPHA, MAX_ACCURACY_DROP, PSI_LIMIT, read_jsonl


def finish(fig, name):
    fig.tight_layout()
    fig.savefig(RESULTS / name, dpi=160)
    plt.close(fig)


def load_plot(load, offline):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for column, style in [('p50_ms', 'o-'), ('p95_ms', 's-'), ('p99_ms', '^-')]:
        axes[0].plot(load.concurrent_users, load[column], style, label=f'End-to-end {column[:3]}')
    axes[0].plot(load.concurrent_users, load.server_p50_ms, 'o--', color='grey', label='Server-side p50 (logged)')
    model = offline.set_index('stage').loc['model_only', 'p50_ms']
    axes[0].axhline(model, color='black', linestyle=':', label=f'Offline model only p50 ({model:.2f} ms)')
    axes[0].set(xscale='log', yscale='log', xlabel='Concurrent users', ylabel='Latency (ms)',
                title='Online latency under load (Locust, 60 s per level)')
    axes[0].set_xticks(load.concurrent_users, [str(u) for u in load.concurrent_users])
    axes[0].legend(fontsize=7)
    axes[1].plot(load.concurrent_users, load.requests_per_s, 'o-')
    axes[1].set(xscale='log', xlabel='Concurrent users', ylabel='Requests per second',
                title='Throughput of one uvicorn worker')
    axes[1].set_xticks(load.concurrent_users, [str(u) for u in load.concurrent_users])
    finish(fig, 'load_test.png')


def drift_plot(days, reference_accuracy):
    reference = np.load(REFERENCE_PATH)['image_mean']
    requests = [r for r in read_jsonl(LOGS / 'requests.jsonl') if r['status'] == 200]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    bins = np.linspace(-1, 2, 61)
    axes[0].hist(reference, bins=bins, density=True, color='grey', alpha=0.5, label='Training reference (55,000)')
    offset = 0
    for _, day in days.iterrows():
        served = day.requests - day.rejected_requests
        values = [r['input_mean'] for r in requests[offset:offset + served]]
        offset += served
        if day.date in (days.date.iloc[1], days.date.iloc[2], days.date.iloc[-1]):
            axes[0].hist(values, bins=bins, density=True, histtype='step', linewidth=1.5,
                         label=f'{day.date}: {day.scenario}')
    axes[0].set(xlabel='Mean normalized pixel value per request', ylabel='Density', title='Logged input distribution')
    axes[0].legend(fontsize=7)
    labels = [d[5:] for d in days.date]
    colors = ['tab:red' if a else 'tab:green' for a in days.alert]
    axes[1].bar(np.arange(len(days)) - 0.2, -np.log10(days.ks_p_value), 0.4, color=colors, label='-log10 KS p')
    axes[1].axhline(-np.log10(KS_ALPHA), color='black', linestyle='--', label=f'KS alert: p < {KS_ALPHA}')
    twin = axes[1].twinx()
    twin.plot(np.arange(len(days)) + 0.2, days.psi, 'D', color='tab:blue', label='PSI')
    twin.axhline(PSI_LIMIT, color='tab:blue', linestyle=':', label=f'PSI alert: > {PSI_LIMIT}')
    twin.set(ylabel='PSI', yscale='log')
    axes[1].set(xticks=range(len(days)), xticklabels=labels, ylabel='-log10(KS p-value)', yscale='log',
                title='Daily drift checks (red = alert)')
    handles = axes[1].get_legend_handles_labels()[0] + twin.get_legend_handles_labels()[0]
    axes[1].legend(handles, [h.get_label() for h in handles], fontsize=7, loc='upper left')
    axes[2].plot(labels, days.accuracy, 'o-', label='Daily accuracy (200 labelled requests)')
    axes[2].axhline(reference_accuracy, color='grey', linestyle='--', label='Reference accuracy')
    axes[2].axhline(reference_accuracy - MAX_ACCURACY_DROP, color='tab:red', linestyle=':',
                    label='Retraining limit (5-point drop)')
    for x, (_, day) in enumerate(days.iterrows()):
        if day.retrain:
            axes[2].annotate('retrain', (x, day.accuracy), textcoords='offset points', xytext=(-15, 8), fontsize=8,
                             color='tab:red')
    axes[2].set_ylim(min(days.accuracy.min(), reference_accuracy - MAX_ACCURACY_DROP) - 0.02,
                     max(days.accuracy.max(), reference_accuracy) + 0.02)
    axes[2].set(xlabel='Simulated day (December 2026)', ylabel='Accuracy', title='Accuracy and retraining triggers')
    axes[2].legend(fontsize=7, loc='lower left')
    finish(fig, 'drift_monitoring.png')


def main():
    plt.rcParams.update({'font.size': 10, 'axes.grid': True, 'grid.alpha': 0.25})
    load_plot(pd.read_csv(RESULTS / 'load_test.csv'), pd.read_csv(RESULTS / 'offline_latency.csv'))
    drift_plot(pd.read_csv(RESULTS / 'drift_simulation.csv'), load_metadata()['regression_accuracy'])


if __name__ == '__main__':
    main()
