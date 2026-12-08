import json
from pathlib import Path

import joblib
import torch
from torch import nn

RESULTS = Path(__file__).resolve().parents[1] / 'results'
MODEL_FILES = ['vectorizer.joblib', 'model_fp32.pt', 'metadata.json']


def make_network(inputs, hidden):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.ReLU(), nn.Linear(hidden, 1))


def load_artifacts(results=RESULTS):
    vectorizer = joblib.load(results / 'vectorizer.joblib')
    metadata = json.loads((results / 'metadata.json').read_text(encoding='utf-8'))
    model = make_network(metadata['input_features'], metadata['hidden'])
    model.load_state_dict(torch.load(results / 'model_fp32.pt', weights_only=True))
    return vectorizer, model.eval(), metadata
