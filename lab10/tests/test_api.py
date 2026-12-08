import json

import numpy as np
import pytest


def payload(regression_set, index=0):
    return {'image': regression_set[0][index].tolist()}


def test_health_reports_loaded_model(client, metadata):
    response = client.get('/health')
    assert response.status_code == 200
    body = response.json()
    assert body['status'] == 'ok'
    assert body['model_loaded'] is True
    assert body['model_version'] == metadata['model_version']


def test_predict_returns_ten_probabilities(client, regression_set, metadata):
    response = client.post('/predict', json=payload(regression_set))
    assert response.status_code == 200
    body = response.json()
    assert len(body['probabilities']) == 10
    assert sum(body['probabilities']) == pytest.approx(1.0, abs=1e-5)
    assert body['prediction'] == int(np.argmax(body['probabilities']))
    assert body['label'] == metadata['output_schema']['classes'][body['prediction']]
    assert body['confidence'] == pytest.approx(max(body['probabilities']))


def test_model_is_loaded_once(client, regression_set):
    for index in range(5):
        assert client.post('/predict', json=payload(regression_set, index)).status_code == 200
    assert client.get('/health').json()['model_loads'] == 1


@pytest.mark.parametrize('body, message', [
    ({'image': [[0.0] * 28] * 27}, '28 rows'),
    ({'image': [[0.0] * 27] * 28}, 'row 0'),
    ({'image': [[5.0] * 28] * 28}, 'between'),
    ({'image': [['a'] * 28] * 28}, 'image'),
    ({'pixels': [[0.0] * 28] * 28}, 'image'),
    ({'image': [[0.0] * 28] * 28, 'extra': 1}, 'extra'),
])
def test_invalid_requests_return_clear_400(client, body, message):
    response = client.post('/predict', json=body)
    assert response.status_code == 400
    assert response.json()['error'] == 'invalid input'
    assert message in response.json()['detail']


def test_malformed_json_returns_400(client):
    response = client.post('/predict', content='{"image": [', headers={'Content-Type': 'application/json'})
    assert response.status_code == 400
    assert 'not valid JSON' in response.json()['detail']


def test_every_request_is_logged(client, regression_set):
    client.post('/predict', json=payload(regression_set))
    client.post('/predict', json={'image': [[9.0] * 28] * 28})
    records = [json.loads(line) for line in client.log_path.read_text(encoding='utf-8').splitlines()]
    assert [r['status'] for r in records] == [200, 400]
    for field in ('time', 'input_hash', 'prediction', 'confidence', 'latency_ms'):
        assert field in records[0]
    assert len(records[0]['input_hash']) == 64
    assert records[1]['prediction'] is None and 'between' in records[1]['error']
