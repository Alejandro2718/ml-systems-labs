import sys
from pathlib import Path

import numpy as np
import pytest

SRC = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(SRC))

from common import REGRESSION_PATH, load_metadata
from preprocessing import normalize_pixels
from service import create_app


@pytest.fixture(scope='session')
def metadata():
    return load_metadata()


@pytest.fixture(scope='session')
def regression_set(metadata):
    data = np.load(REGRESSION_PATH)
    schema = metadata['input_schema']
    return normalize_pixels(data['pixels'], schema['mean'], schema['std']), data['labels']


@pytest.fixture()
def client(tmp_path):
    from fastapi.testclient import TestClient
    app = create_app(log_path=tmp_path / 'requests.jsonl')
    with TestClient(app) as test_client:
        test_client.log_path = tmp_path / 'requests.jsonl'
        yield test_client
