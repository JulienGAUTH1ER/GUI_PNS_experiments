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


def test_single_pulseq_file_is_overwritten_at_each_pulse(tmp_path):
    pytest.importorskip("pypulseq")
    controller = AcquisitionController()
    controller.start(max_pulses=5, precision_percent=0.0001, tau_us=120,
                     gradient_axis=[1, 0, 0], pulseq_folder=str(tmp_path))

    paths, contents = set(), []
    for _ in range(4):
        controller.propose_next_gradient()
        paths.add(controller.current_pulse_seq_path)
        # exactly one .seq file, whatever the pulse index
        assert [f.name for f in tmp_path.iterdir()] == ["pns_pulse.seq"]
        contents.append((tmp_path / "pns_pulse.seq").read_text())
        controller.record_response(True, tau_us=120)

    assert len(paths) == 1
    # the file really is rewritten (pulse index / gradient change)
    assert len(set(contents)) > 1


def test_no_pulseq_file_without_folder():
    controller = AcquisitionController()
    controller.start(max_pulses=3, precision_percent=2, tau_us=400)
    controller.propose_next_gradient()
    assert controller.current_pulse_seq_path is None


def test_reached_max_without_stimulation():
    from pns_interface.core.hardware import max_gradient_for_tau
    controller = AcquisitionController()
    controller.start(max_pulses=40, precision_percent=2, tau_us=150)
    assert controller.reached_max_without_stimulation() is False

    # ascending sweep, never stimulated: true only once Gmax has been tested
    g_lim = max_gradient_for_tau(150)
    while True:
        gradient = controller.propose_next_gradient()
        controller.record_response(False, tau_us=150)
        if gradient >= g_lim - 1e-6:
            break
        assert controller.reached_max_without_stimulation() is False
    assert controller.reached_max_without_stimulation() is True


def test_reached_max_false_if_any_stimulation():
    controller = AcquisitionController()
    controller.start(max_pulses=40, precision_percent=2, tau_us=150)
    controller.propose_next_gradient()
    controller.record_response(True, tau_us=150)
    assert controller.reached_max_without_stimulation() is False


def test_proposed_gradient_never_exceeds_hardware_limit():
    """Even if the model misbehaves, the controller caps the proposal."""
    from pns_interface.core.hardware import max_gradient_for_tau
    controller = AcquisitionController()
    controller.start(max_pulses=5, precision_percent=2, tau_us=100)      # limit 90 mT/m
    for returned in (500.0, 90.0000001, -5.0, 45.0):
        controller.model.choose_next_gradient = lambda *a, r=returned, **k: r
        g = controller.propose_next_gradient()
        assert 0.0 <= g <= max_gradient_for_tau(100)


def test_export_refuses_gradient_above_hardware_limit(tmp_path):
    import pytest
    pytest.importorskip("pypulseq")
    from pns_interface.core.pulseq_export import build_pns_test_sequence, PulseqExportError
    build_pns_test_sequence(90.0, 100, [1, 0, 0])                          # at the limit: fine
    with pytest.raises(PulseqExportError):
        build_pns_test_sequence(95.0, 100, [1, 0, 0])
    with pytest.raises(PulseqExportError):
        build_pns_test_sequence(250.0, 1000, [1, 0, 0])                    # above 200 mT/m
