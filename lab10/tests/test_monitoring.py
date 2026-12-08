import numpy as np
import pytest

from monitoring import drift_check, psi, retraining_decision

GENERATOR = np.random.default_rng(42)
REFERENCE = GENERATOR.normal(0.0, 1.0, 5000)


def test_psi_is_small_for_the_same_distribution():
    assert psi(REFERENCE, GENERATOR.normal(0.0, 1.0, 1000)) < 0.1


def test_psi_is_large_for_a_shifted_distribution():
    assert psi(REFERENCE, GENERATOR.normal(1.0, 1.0, 1000)) > 0.2


def test_drift_check_alerts_only_on_shift():
    assert drift_check(REFERENCE, GENERATOR.normal(0.0, 1.0, 300))['alert'] is False
    shifted = drift_check(REFERENCE, GENERATOR.normal(0.5, 1.0, 300))
    assert shifted['alert'] is True
    assert shifted['ks_p_value'] < 0.01


def test_drift_check_needs_a_minimum_window():
    assert drift_check(REFERENCE, GENERATOR.normal(3.0, 1.0, 10))['alert'] is False


def days(alerts, accuracy=0.93):
    return [dict(date=f'day-{i + 1}', alert=a, accuracy=accuracy) for i, a in enumerate(alerts)]


@pytest.mark.parametrize('alerts, retrain', [
    ([True, True, False, True, True], False),
    ([False, True, True, True], True),
    ([True, True], False),
])
def test_retraining_needs_three_consecutive_drift_days(alerts, retrain):
    assert retraining_decision(days(alerts), 0.93)['retrain'] is retrain


def test_retraining_on_accuracy_drop():
    decision = retraining_decision(days([False], accuracy=0.87), 0.93)
    assert decision['retrain'] is True
    assert 'accuracy dropped' in decision['reason']
    assert retraining_decision(days([False], accuracy=0.89), 0.93)['retrain'] is False
