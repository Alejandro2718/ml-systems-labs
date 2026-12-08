import hashlib

import numpy as np

from common import MODEL_PATH


def test_model_artifact_matches_metadata(metadata):
    assert hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest() == metadata['onnx_sha256']


def test_threshold_is_lab08_accuracy_minus_two_points(metadata):
    assert metadata['regression_threshold'] == round(metadata['lab08_test_accuracy'] - 0.02, 4)


def test_accuracy_on_fixed_1000_images(client, regression_set, metadata):
    images, labels = regression_set
    assert len(labels) == 1000
    logits = client.app.state.session.run(['logits'], {'images': images[:, None]})[0]
    accuracy = float((logits.argmax(1) == labels).mean())
    assert accuracy >= metadata['regression_threshold'], f'accuracy {accuracy:.4f} below threshold'


def test_api_predictions_match_batch_inference(client, regression_set):
    images, _ = regression_set
    expected = client.app.state.session.run(['logits'], {'images': images[:20, None]})[0].argmax(1)
    served = [client.post('/predict', json={'image': image.tolist()}).json()['prediction'] for image in images[:20]]
    assert np.array_equal(served, expected)
