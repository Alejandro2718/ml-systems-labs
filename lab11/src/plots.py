import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker
import pandas as pd
import torch

from common import CLASSES, RESULTS, fgsm, load_deployed, load_pixels
from robustness import CORRUPTIONS

VARIANT_COLORS = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red', 'tab:purple']
STYLES = {'deployed': ('tab:blue', 'o-'), 'standard': ('tab:orange', 's-'), 'adversarial': ('tab:green', '^-')}
NAMES = {'deployed': 'Deployed (Lab 7/8 filters_50)', 'standard': 'Standard training',
         'adversarial': 'Adversarial training (FGSM 0.03)'}


def finish(fig, name):
    fig.tight_layout()
    fig.savefig(RESULTS / name, dpi=160)
    plt.close(fig)


def robustness_curves(corruption):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for ax, (name, parameter, levels, _) in zip(axes, CORRUPTIONS):
        for model, (color, style) in STYLES.items():
            part = corruption[(corruption.model == model) & (corruption.corruption == name)]
            ax.plot(part.level, part.accuracy, style, color=color, label=NAMES[model])
        ax.set(xlabel=parameter, title=name.replace('_', ' ').capitalize(), xticks=levels)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel('Test accuracy (10,000 images)')
    axes[0].legend(fontsize=7, loc='lower left')
    finish(fig, 'robustness_curves.png')


def adversarial_tradeoff(attacks, history):
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    for model, (color, style) in STYLES.items():
        for attack, line in [('fgsm', '-'), ('pgd10', ':')]:
            part = attacks[(attacks.model == model) & (attacks.attack == attack)]
            axes[0].plot(part.epsilon, part.accuracy, style[0] + line, color=color,
                         label=f'{NAMES[model].split(" (")[0]}, {attack.upper()}')
    axes[0].set(xlabel='epsilon (pixel scale 0-1)', ylabel='Test accuracy', title='Accuracy under attack')
    axes[0].legend(fontsize=6.5)
    for model, (color, _) in STYLES.items():
        part = attacks[attacks.model == model].set_index(['attack', 'epsilon']).accuracy
        axes[1].scatter(part[('fgsm', 0)], part[('fgsm', 0.05)], color=color, s=60, label=NAMES[model])
        axes[1].scatter(part[('fgsm', 0)], part[('pgd10', 0.05)], color=color, s=60, marker='x')
    axes[1].xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
    axes[1].set(xlabel='Clean accuracy', ylabel='Robust accuracy at epsilon 0.05',
                title='Clean vs robust (dot FGSM, cross PGD-10)')
    axes[1].legend(fontsize=6.5)
    for model in ['standard', 'adversarial']:
        color = STYLES[model][0]
        part = history[history.model == model]
        axes[2].plot(part.epoch, part.validation_clean_accuracy, '-', color=color, label=f'{model}: clean')
        axes[2].plot(part.epoch, part.validation_fgsm003_accuracy, '--', color=color, label=f'{model}: FGSM 0.03')
    axes[2].set(xlabel='Epoch', ylabel='Validation accuracy', title='Training curves (5,000 validation images)')
    axes[2].legend(fontsize=6.5)
    for ax in axes:
        ax.grid(alpha=0.3)
    finish(fig, 'adversarial_tradeoff.png')


def examples():
    _, _, test = load_pixels()
    images, labels = test.tensors[0][:1], test.tensors[1][:1]
    panels = [('clean', images)]
    for name, parameter, levels, function in CORRUPTIONS:
        level = max(levels) if name != 'brightness' else min(levels)
        panels.append((f'{name.replace("_", " ")} {parameter}={level}', function(images, level)))
    panels.append(('FGSM epsilon=0.1', fgsm(load_deployed(), images, labels, 0.1)))
    fig, axes = plt.subplots(1, len(panels), figsize=(2.2 * len(panels), 2.6))
    model = load_deployed()
    for ax, (title, image) in zip(axes, panels):
        with torch.inference_mode():
            predicted = CLASSES[int(model(image).argmax(1))]
        ax.imshow(image[0, 0], cmap='gray', vmin=0, vmax=1)
        ax.set_title(f'{title}\npredicted: {predicted}', fontsize=7)
        ax.axis('off')
    fig.suptitle(f'Test image 0 (true class: {CLASSES[int(labels)]}) as seen by the deployed model', fontsize=9)
    finish(fig, 'corruption_examples.png')


def fairness(groups, summary):
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8), gridspec_kw=dict(width_ratios=[1.1, 1.2, 1]))
    variants = list(summary.variant)
    sex = groups[groups.attribute == 'sex']
    width = 0.16
    for i, variant in enumerate(variants):
        part = sex[sex.variant == variant].set_index('group')
        for j, metric in enumerate(['positive_rate', 'tpr', 'fpr']):
            gap = part.loc['Male', metric] - part.loc['Female', metric]
            axes[0].bar(j + (i - 2) * width, gap, width, color=VARIANT_COLORS[i], label=variant if j == 0 else None)
    axes[0].set_xticks(range(3), ['Positive rate', 'TPR', 'FPR'])
    axes[0].set(ylabel='Male minus Female', title='Sex gaps on the test split')
    axes[0].axhline(0, color='black', linewidth=0.8)
    axes[0].legend(fontsize=6.5)
    race = groups[(groups.attribute == 'race') & (groups.variant == 'unaware_baseline')].sort_values('n')
    axes[1].barh(race.group + ' (n=' + race.n.astype(str) + ')', race.positive_rate, color='tab:grey',
                 label='Predicted positive rate')
    axes[1].scatter(race.base_rate, race.group + ' (n=' + race.n.astype(str) + ')', color='black', zorder=3,
                    label='True >50K rate')
    axes[1].set(xlabel='Rate', title='Race groups, unaware baseline')
    axes[1].legend(fontsize=6.5)
    for i, row in summary.iterrows():
        axes[2].scatter(row.sex_eod, row.accuracy, s=60, color=VARIANT_COLORS[i])
        axes[2].annotate(row.variant, (row.sex_eod, row.accuracy), textcoords='offset points', xytext=(5, 4),
                         fontsize=7)
    axes[2].set(xlabel='Sex equalized odds difference', ylabel='Test accuracy', title='Fairness vs accuracy')
    for ax in axes:
        ax.grid(alpha=0.3)
    finish(fig, 'fairness.png')


def bit_flips(flips):
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    width = 0.27
    for i, count in enumerate(sorted(flips.flips.unique())):
        part = flips[flips.flips == count]
        ax.bar(part.bit + (i - 1) * width, part.mean_drop * 100, width, label=f'{count} flipped weight(s): mean')
        ax.scatter(part.bit + (i - 1) * width, part.worst_drop * 100, color='black', marker='_', s=80,
                   label=f'worst of {part.trials.iloc[0]} trials' if i == 0 else None)
    ax.set(xlabel='Flipped bit of the INT8 weight (7 = sign bit)', ylabel='Accuracy drop (points)',
           title='Bit flips in quantized weights (deployed model)', xticks=range(8))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    finish(fig, 'bit_flips.png')


def main():
    robustness_curves(pd.read_csv(RESULTS / 'corruption.csv'))
    adversarial_tradeoff(pd.read_csv(RESULTS / 'adversarial.csv'), pd.read_csv(RESULTS / 'training_history.csv'))
    examples()
    fairness(pd.read_csv(RESULTS / 'fairness_groups.csv'), pd.read_csv(RESULTS / 'fairness_summary.csv'))
    bit_flips(pd.read_csv(RESULTS / 'bit_flips.csv'))


if __name__ == '__main__':
    main()
