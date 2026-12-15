from time import perf_counter

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from common import (CHECKPOINTS, RESULTS, SEED, Normalized, accuracy, attacked_accuracy, deployed_architecture, fgsm,
                    load_pixels, save_csv, setup)

EPOCHS = 10
BATCH_SIZE = 128
LEARNING_RATE = 1e-3
TRAIN_EPSILON = 0.03


def train(name, adversarial, train_set, validation):
    setup()
    model = Normalized(deployed_architecture())
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, generator=torch.Generator().manual_seed(SEED))
    x_val, y_val = validation.tensors
    history = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        loss_sum = seen = 0
        start = perf_counter()
        for images, labels in loader:
            if adversarial:
                images = torch.cat([images, fgsm(model, images, labels, TRAIN_EPSILON)])
                labels = torch.cat([labels, labels])
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(images), labels)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite loss')
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(labels)
            seen += len(labels)
        seconds = perf_counter() - start
        row = dict(model=name, epoch=epoch, train_loss=loss_sum / seen, epoch_seconds=seconds,
                   validation_clean_accuracy=accuracy(model, x_val, y_val),
                   validation_fgsm003_accuracy=attacked_accuracy(model, x_val, y_val, fgsm, TRAIN_EPSILON))
        history.append(row)
        print(f"{name} {epoch}/{EPOCHS} loss={row['train_loss']:.4f} clean={row['validation_clean_accuracy']:.4f} "
              f"fgsm={row['validation_fgsm003_accuracy']:.4f} ({seconds:.1f}s)", flush=True)
    torch.save(model.state_dict(), CHECKPOINTS / f'{name}.pth')
    return history


def main():
    setup()
    train_set, validation, _ = load_pixels()
    history = train('standard', False, train_set, validation) + train('adversarial', True, train_set, validation)
    save_csv(RESULTS / 'training_history.csv', history)


if __name__ == '__main__':
    main()
