import hashlib

import numpy as np

IMAGE_SIZE = 28


class InputError(ValueError):
    pass


def normalize_pixels(pixels, mean, std):
    values = np.asarray(pixels, dtype=np.float32) / 255.0
    return ((values - mean) / std).astype(np.float32)


def valid_range(mean, std):
    return (0.0 - mean) / std, (1.0 - mean) / std


def validate_image(image, low, high, tolerance=1e-4):
    if not isinstance(image, list) or len(image) != IMAGE_SIZE:
        raise InputError(f'image must be a list of {IMAGE_SIZE} rows')
    for index, row in enumerate(image):
        if not isinstance(row, list) or len(row) != IMAGE_SIZE:
            raise InputError(f'row {index} must contain {IMAGE_SIZE} values')
    try:
        array = np.asarray(image, dtype=np.float32)
    except (TypeError, ValueError):
        raise InputError('image values must be numbers') from None
    if not np.isfinite(array).all():
        raise InputError('image values must be finite')
    if array.min() < low - tolerance or array.max() > high + tolerance:
        raise InputError(f'normalized values must be between {low:.4f} and {high:.4f}; '
                         f'got {array.min():.4f} to {array.max():.4f}')
    return array.reshape(1, 1, IMAGE_SIZE, IMAGE_SIZE)


def softmax(logits):
    shifted = np.asarray(logits, dtype=np.float64) - np.max(logits)
    exponents = np.exp(shifted)
    return exponents / exponents.sum()


def input_hash(array):
    return hashlib.sha256(np.ascontiguousarray(array, dtype=np.float32).tobytes()).hexdigest()


def summary(array):
    values = np.asarray(array, dtype=np.float64)
    return float(values.mean()), float(values.std())
