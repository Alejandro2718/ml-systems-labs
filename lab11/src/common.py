import csv
import importlib.util
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets

LAB = Path(__file__).resolve().parents[1]
ROOT = LAB.parent
RESULTS = LAB / 'results'
DATA = ROOT / 'data'
CHECKPOINTS = DATA / 'lab11'
SEED = 42
THREADS = 4
MEAN, STD = 0.2860, 0.3530
CLASSES = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat', 'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
DEPLOYED = 'filters_50'
EVAL_BATCH = 1000


def setup(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(THREADS)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True, warn_only=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)


def lab07_module(name):
    key = f'lab07_{name}'
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, ROOT / 'lab07' / 'src' / f'{name}.py')
        sys.modules[key] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[key])
    return sys.modules[key]


class Normalized(nn.Module):
    def __init__(self, network):
        super().__init__()
        self.network = network
        self.register_buffer('mean', torch.tensor(MEAN))
        self.register_buffer('std', torch.tensor(STD))

    def forward(self, x):
        return self.network((x - self.mean) / self.std)


def deployed_architecture():
    models = lab07_module('models')
    shape, _ = models.filter_pruned_teacher(models.teacher_cnn(), int(DEPLOYED.split('_')[1]) / 100)
    return shape


def load_deployed():
    network = deployed_architecture()
    network.load_state_dict(torch.load(DATA / 'lab07' / f'{DEPLOYED}.pth', weights_only=True))
    return Normalized(network).eval()


def load_trained(name):
    model = Normalized(deployed_architecture())
    model.load_state_dict(torch.load(CHECKPOINTS / f'{name}.pth', weights_only=True))
    return model.eval()


def load_pixels():
    train = datasets.FashionMNIST(DATA, train=True, download=True)
    test = datasets.FashionMNIST(DATA, train=False, download=True)
    to_unit = lambda d: (d.data.float() / 255).unsqueeze(1)
    order = torch.randperm(60000, generator=torch.Generator().manual_seed(SEED))
    x, y = to_unit(train), train.targets
    return (TensorDataset(x[order[:55000]], y[order[:55000]]), TensorDataset(x[order[55000:]], y[order[55000:]]),
            TensorDataset(to_unit(test), test.targets))


def batches(dataset, size=EVAL_BATCH):
    return DataLoader(dataset, batch_size=size)


@torch.inference_mode()
def predict(model, images, size=EVAL_BATCH):
    model.eval()
    return torch.cat([model(images[i:i + size]).argmax(1) for i in range(0, len(images), size)])


def accuracy(model, images, labels):
    return float((predict(model, images) == labels).float().mean())


def input_gradient_sign(model, images, labels):
    images = images.clone().requires_grad_(True)
    loss = F.cross_entropy(model(images), labels)
    grad, = torch.autograd.grad(loss, images)
    return grad.sign()


def fgsm(model, images, labels, epsilon):
    if epsilon == 0:
        return images
    was_training = model.training
    model.eval()
    adversarial = (images + epsilon * input_gradient_sign(model, images, labels)).clamp(0, 1).detach()
    model.train(was_training)
    return adversarial


def pgd(model, images, labels, epsilon, steps=10, generator=None):
    if epsilon == 0:
        return images
    model.eval()
    step = epsilon / 4
    noise = torch.empty_like(images).uniform_(-epsilon, epsilon, generator=generator)
    adversarial = (images + noise).clamp(0, 1)
    for _ in range(steps):
        adversarial = adversarial + step * input_gradient_sign(model, adversarial, labels)
        adversarial = torch.min(torch.max(adversarial, images - epsilon), images + epsilon).clamp(0, 1).detach()
    return adversarial


def attacked_accuracy(model, images, labels, attack, epsilon, **options):
    correct = 0
    for i in range(0, len(images), EVAL_BATCH):
        x, y = images[i:i + EVAL_BATCH], labels[i:i + EVAL_BATCH]
        correct += int((predict(model, attack(model, x, y, epsilon, **options)) == y).sum())
    return correct / len(images)


def save_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
