import numpy as np
import pytest

from preprocessing import InputError, input_hash, normalize_pixels, softmax, summary, valid_range, validate_image

MEAN, STD = 0.2860, 0.3530
LOW, HIGH = valid_range(MEAN, STD)


def image(value=0.0):
    return [[value] * 28 for _ in range(28)]


def test_normalize_pixels_matches_training_transform():
    pixels = np.array([[0, 128, 255]], dtype=np.uint8)
    expected = (pixels / 255.0 - MEAN) / STD
    result = normalize_pixels(pixels, MEAN, STD)
    assert result.dtype == np.float32
    assert np.allclose(result, expected, atol=1e-6)


def test_valid_range_covers_black_and_white_pixels():
    assert LOW == pytest.approx(-0.81020, abs=1e-4)
    assert HIGH == pytest.approx(2.02266, abs=1e-4)


def test_validate_image_returns_model_shape():
    array = validate_image(image(0.5), LOW, HIGH)
    assert array.shape == (1, 1, 28, 28)
    assert array.dtype == np.float32


@pytest.mark.parametrize('bad, message', [
    (image()[:27], '28 rows'),
    ([row[:27] for row in image()], 'row 0 must contain 28 values'),
    ('not a list', '28 rows'),
    (image(3.0), 'between'),
    (image(-1.0), 'between'),
    (image(float('nan')), 'finite'),
])
def test_validate_image_rejects_bad_inputs(bad, message):
    with pytest.raises(InputError, match=message):
        validate_image(bad, LOW, HIGH)


def test_softmax_is_a_stable_probability_distribution():
    probabilities = softmax(np.array([1000.0, 1001.0, 999.0]))
    assert probabilities.sum() == pytest.approx(1.0)
    assert np.argmax(probabilities) == 1
    assert np.isfinite(probabilities).all()


def test_input_hash_is_deterministic_and_sensitive():
    first = validate_image(image(0.1), LOW, HIGH)
    second = first.copy()
    second[0, 0, 0, 0] += 0.01
    assert input_hash(first) == input_hash(first.copy())
    assert input_hash(first) != input_hash(second)


def test_summary_reports_mean_and_standard_deviation():
    mean, std = summary(np.array([0.0, 2.0]))
    assert mean == pytest.approx(1.0)
    assert std == pytest.approx(1.0)
