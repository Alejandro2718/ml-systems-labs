import random

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from torch import nn

from model import make_network


def setup(config):
    seed = config['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(config['threads'])
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def make_vectorizer(config):
    values = dict(config['vectorizer'])
    values['ngram_range'] = tuple(values['ngram_range'])
    return TfidfVectorizer(dtype=np.float32, **values)


def scores(labels, probabilities, threshold):
    predicted = (probabilities >= threshold).astype(int)
    matrix = confusion_matrix(labels, predicted, labels=[0, 1])
    return dict(threshold=float(threshold), spam_f1=f1_score(labels, predicted, zero_division=0),
                spam_precision=precision_score(labels, predicted, zero_division=0),
                spam_recall=recall_score(labels, predicted, zero_division=0),
                accuracy=accuracy_score(labels, predicted),
                confusion_matrix={'true_ham': matrix[0].tolist(), 'true_spam': matrix[1].tolist()})


def choose_threshold(labels, probabilities, grid):
    candidates = np.round(np.arange(grid[0], grid[1] + 1e-9, grid[2]), 4)
    results = [(f1_score(labels, probabilities >= t, zero_division=0), -abs(t - 0.5), t) for t in candidates]
    return float(max(results)[2])


def train_network(x_train, y_train, x_val, y_val, config):
    values = config['neural']
    torch.manual_seed(config['seed'])
    model = make_network(x_train.shape[1], values['hidden'])
    optimizer = torch.optim.Adam(model.parameters(), lr=values['learning_rate'], weight_decay=values['weight_decay'])
    loss_function = nn.BCEWithLogitsLoss()
    generator = torch.Generator().manual_seed(config['seed'])
    best, history = None, []
    for epoch in range(1, values['epochs'] + 1):
        model.train()
        order = torch.randperm(len(x_train), generator=generator)
        total = 0.0
        for batch in order.split(values['batch_size']):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(model(x_train[batch]).squeeze(1), y_train[batch])
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        model.eval()
        with torch.inference_mode():
            val_loss = loss_function(model(x_val).squeeze(1), y_val).item()
        history.append(dict(epoch=epoch, train_loss=total / len(x_train), validation_loss=val_loss))
        if best is None or val_loss < best[0]:
            best = (val_loss, epoch, {k: v.clone() for k, v in model.state_dict().items()})
    model.load_state_dict(best[2])
    return model.eval(), best[1], history
