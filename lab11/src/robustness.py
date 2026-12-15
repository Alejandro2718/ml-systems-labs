import math

import torch
from torchvision.transforms import functional as TF

from common import (CLASSES, RESULTS, SEED, accuracy, attacked_accuracy, fgsm, load_deployed, load_pixels, load_trained,
                    pgd, predict, save_csv, setup)

NOISE_SIGMAS = [0, 0.05, 0.1, 0.2]
BLUR_RADII = [0, 1, 2]
BRIGHTNESS_FACTORS = [0.5, 0.75, 1.0, 1.25, 1.5]
EPSILONS = [0, 0.01, 0.02, 0.05, 0.1]
PGD_STEPS = 10


def gaussian_noise(images, sigma, seed=SEED):
    noise = torch.randn(images.shape, generator=torch.Generator().manual_seed(seed))
    return (images + sigma * noise).clamp(0, 1)


def blur(images, radius):
    if radius == 0:
        return images
    return TF.gaussian_blur(images, kernel_size=2 * math.ceil(3 * radius) + 1, sigma=radius)


def brightness(images, factor):
    return (images * factor).clamp(0, 1)


CORRUPTIONS = [('gaussian_noise', 'sigma', NOISE_SIGMAS, gaussian_noise), ('blur', 'radius', BLUR_RADII, blur),
               ('brightness', 'factor', BRIGHTNESS_FACTORS, brightness)]


def models():
    return {'deployed': load_deployed(), 'standard': load_trained('standard'), 'adversarial': load_trained('adversarial')}


def main():
    setup()
    _, _, test = load_pixels()
    images, labels = test.tensors
    corruption, attacks, classes = [], [], []
    for name, model in models().items():
        clean = accuracy(model, images, labels)
        for corruption_name, parameter, levels, function in CORRUPTIONS:
            for level in levels:
                value = accuracy(model, function(images, level), labels)
                corruption.append(dict(model=name, corruption=corruption_name, parameter=parameter, level=level,
                                       accuracy=value, accuracy_drop=clean - value))
                print(f'{name} {corruption_name} {level}: {value:.4f}', flush=True)
        for attack_name, attack, options in [('fgsm', fgsm, {}), (f'pgd{PGD_STEPS}', pgd, dict(steps=PGD_STEPS))]:
            for epsilon in EPSILONS:
                if attack is pgd:
                    options['generator'] = torch.Generator().manual_seed(SEED)
                value = attacked_accuracy(model, images, labels, attack, epsilon, **options)
                attacks.append(dict(model=name, attack=attack_name, epsilon=epsilon, accuracy=value,
                                    accuracy_drop=clean - value))
                print(f'{name} {attack_name} eps={epsilon}: {value:.4f}', flush=True)
        predicted = predict(model, images)
        adversarial = torch.cat([predict(model, fgsm(model, images[i:i + 1000], labels[i:i + 1000], 0.05))
                                 for i in range(0, len(images), 1000)])
        for index, label in enumerate(CLASSES):
            mask = labels == index
            classes.append(dict(model=name, class_index=index, label=label, images=int(mask.sum()),
                                clean_accuracy=float((predicted[mask] == index).float().mean()),
                                noise02_accuracy=float((predict(model, gaussian_noise(images, 0.2))[mask] == index)
                                                       .float().mean()),
                                fgsm005_accuracy=float((adversarial[mask] == index).float().mean())))
    save_csv(RESULTS / 'corruption.csv', corruption)
    save_csv(RESULTS / 'adversarial.csv', attacks)
    save_csv(RESULTS / 'per_class.csv', classes)


if __name__ == '__main__':
    main()
