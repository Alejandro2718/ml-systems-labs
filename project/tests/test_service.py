import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from service import MAX_CHARACTERS, create_app

SPAM = 'WINNER!! You have won a 1000 cash prize. Call 09061701461 now to claim, T&C apply'
HAM = 'Are we still meeting for lunch tomorrow at the usual place?'
OBFUSCATED_SPAM = 'Pl3453 C4LL 08712402779 1mm3d1473ly 45 7h3r3 15 4n urg3n7 m3554g3 w4171ng f0r y0u'


@pytest.fixture()
def client(tmp_path):
    from fastapi.testclient import TestClient
    with TestClient(create_app(log_path=tmp_path / 'requests.jsonl')) as test_client:
        test_client.log_path = tmp_path / 'requests.jsonl'
        yield test_client


def test_health_reports_loaded_model(client):
    body = client.get('/health').json()
    assert body['status'] == 'ok'
    assert body['model_loaded'] is True
    assert body['model_version'].endswith('-v2')
    assert body['threshold'] == 0.28


@pytest.mark.parametrize('text, label', [(SPAM, 'spam'), (HAM, 'ham'), (OBFUSCATED_SPAM, 'spam')])
def test_predict_known_messages(client, text, label):
    response = client.post('/predict', json={'text': text})
    assert response.status_code == 200
    body = response.json()
    assert body['label'] == label
    assert 0.0 <= body['spam_probability'] <= 1.0


@pytest.mark.parametrize('body, message', [
    ({'text': '   '}, 'empty'),
    ({'text': 'a' * (MAX_CHARACTERS + 1)}, 'at most'),
    ({'text': 42}, 'text'),
    ({'message': 'hello'}, 'text'),
])
def test_invalid_requests_return_400(client, body, message):
    response = client.post('/predict', json=body)
    assert response.status_code == 400
    assert message in response.json()['detail']


def test_model_loaded_once_and_requests_logged_without_text(client):
    for _ in range(3):
        client.post('/predict', json={'text': HAM})
    assert client.get('/health').json()['model_loads'] == 1
    records = [json.loads(line) for line in client.log_path.read_text(encoding='utf-8').splitlines()]
    assert len(records) == 3
    assert all(HAM not in json.dumps(r) and len(r['text_hash']) == 64 for r in records)
