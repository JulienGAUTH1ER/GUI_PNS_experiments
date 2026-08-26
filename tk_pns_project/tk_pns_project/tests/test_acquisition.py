"""Tests for pns_interface.core.acquisition.AcquisitionController.

No GUI/Qt dependency: the controller is driven step by step exactly
like the real UI does (propose_next_gradient -> record_response).
"""

import pytest

from pns_interface.core.acquisition import AcquisitionController


def test_start_resets_state():
    controller = AcquisitionController()
    controller.start(max_pulses=10, precision_percent=2)

    assert controller.current_pulse == 0
    assert controller.gradient_values == []
    assert controller.current_gradient is None


def test_propose_then_record_accumulates_data():
    controller = AcquisitionController()
    controller.start(max_pulses=10, precision_percent=2)

    for i in range(5):
        gradient = controller.propose_next_gradient()
        assert gradient is not None
        controller.record_response(stimulated=(i % 2 == 0), tau_us=400)

    assert controller.current_pulse == 5
    assert len(controller.gradient_values) == 5
    assert len(controller.stimulated) == 5
    assert all(tau == 400 for tau in controller.tau_values)


def test_record_response_without_proposal_raises():
    controller = AcquisitionController()
    controller.start(max_pulses=10, precision_percent=2)

    with pytest.raises(RuntimeError):
        controller.record_response(True, tau_us=400)


def test_stops_proposing_at_max_pulses():
    controller = AcquisitionController()
    controller.start(max_pulses=3, precision_percent=0.0001)  # avoid early convergence

    for _ in range(3):
        gradient = controller.propose_next_gradient()
        assert gradient is not None
        controller.record_response(True, tau_us=400)

    assert controller.current_pulse == 3
    assert controller.is_finished() is True
    assert controller.propose_next_gradient() is None


def test_threshold_std_is_none_before_enough_pulses():
    controller = AcquisitionController()
    controller.start(max_pulses=10, precision_percent=0.0001)

    for _ in range(4):
        controller.propose_next_gradient()
        controller.record_response(True, tau_us=400)

    assert controller.current_threshold_std is None
    assert all(std is None for std in controller.threshold_std_estimates)


def test_threshold_std_becomes_available_with_enough_pulses():
    import random
    random.seed(5)

    controller = AcquisitionController()
    controller.start(max_pulses=15, precision_percent=0.0001)

    for _ in range(12):
        controller.propose_next_gradient()
        controller.record_response(random.random() < 0.5, tau_us=400)

    assert controller.current_threshold_std is not None
    assert controller.current_threshold_std >= 0
    assert len(controller.threshold_std_estimates) == 12


def test_fit_threshold_close_to_true_threshold_after_enough_pulses():
    import random
    random.seed(1)

    from pns_interface.core.model import sigmoid

    true_threshold = 50
    true_slope = 4

    controller = AcquisitionController()
    controller.start(max_pulses=60, precision_percent=0.001)  # avoid early convergence

    while not controller.is_finished():
        gradient = controller.propose_next_gradient()
        if gradient is None:
            break
        stimulated = random.random() < sigmoid(gradient, true_threshold, true_slope)
        controller.record_response(stimulated, tau_us=400)

    assert abs(controller.model.threshold - true_threshold) < 10
