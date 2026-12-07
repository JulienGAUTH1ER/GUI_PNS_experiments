"""Step 1: the hardware limit (200 mT/m, 900 T/m/s) applies per physical
channel, so the deliverable gradient magnitude depends on the axis."""

import math

import pytest

from pns_interface.core import hardware as hw
from pns_interface.core.acquisition import AcquisitionController
from pns_interface.core.hardware import max_gradient_for_tau

SAT_TAU = 400  # beyond saturation (~222 us)


@pytest.mark.parametrize("axis, expected", [
    ([1, 0, 0], 200.0),
    ([0, 0, 1], 200.0),
    ([1, 1, 0], 200.0 * math.sqrt(2)),     # 282.8
    ([1, 1, 1], 200.0 * math.sqrt(3)),     # 346.4
    ([2, 2, 0], 200.0 * math.sqrt(2)),     # non-unit axis: same direction
    ([-1, 1, 0], 200.0 * math.sqrt(2)),
    ("x", 200.0),
])
def test_max_gradient_depends_on_axis(axis, expected):
    assert max_gradient_for_tau(SAT_TAU, axis) == pytest.approx(expected)


@pytest.mark.parametrize("axis", [None, [0, 0, 0]])
def test_no_or_null_axis_keeps_single_channel_limit(axis):
    assert max_gradient_for_tau(SAT_TAU, axis) == 200.0
    assert max_gradient_for_tau(100, axis) == pytest.approx(90.0)


def test_slew_limit_is_also_per_channel():
    # tau = 100 us: 90 mT/m per channel
    assert max_gradient_for_tau(100, [1, 0, 0]) == pytest.approx(90.0)
    assert max_gradient_for_tau(100, [1, 1, 0]) == pytest.approx(90.0 * math.sqrt(2))
    # the saturation rise time does not depend on the axis
    for axis in ([1, 0, 0], [1, 1, 0], [1, 1, 1]):
        g_sat = max_gradient_for_tau(10_000, axis)
        tau_sat = 1000.0 * 200.0 / 900.0
        assert max_gradient_for_tau(tau_sat, axis) == pytest.approx(g_sat)
        assert max_gradient_for_tau(tau_sat - 10, axis) < g_sat


def test_controller_clamp_uses_axis_limit():
    controller = AcquisitionController()
    controller.start(max_pulses=5, precision_percent=2, tau_us=SAT_TAU, gradient_axis=[1, 1, 0])
    controller.model.choose_next_gradient = lambda *a, **k: 1000.0
    assert controller.propose_next_gradient() == pytest.approx(200.0 * math.sqrt(2))
    controller.start(max_pulses=5, precision_percent=2, tau_us=SAT_TAU, gradient_axis=[1, 0, 0])
    controller.model.choose_next_gradient = lambda *a, **k: 1000.0
    assert controller.propose_next_gradient() == pytest.approx(200.0)


def test_model_receives_axis_and_sweeps_to_axis_limit():
    controller = AcquisitionController()
    controller.start(max_pulses=40, precision_percent=2, tau_us=SAT_TAU, gradient_axis=[1, 1, 1])
    g_lim = max_gradient_for_tau(SAT_TAU, [1, 1, 1])
    gradients = []
    while not controller.reached_max_without_stimulation():
        gradients.append(controller.propose_next_gradient())
        controller.record_response(False, tau_us=SAT_TAU)
        assert len(gradients) < 40
    assert max(gradients) == pytest.approx(g_lim)
    assert g_lim > 300


def _safe_oblique_tau(axis):
    for tau in range(250, 1000, 5):
        if hw.forbidden_band_for_tau(tau, axis) is None:
            return tau
    raise AssertionError("no safe tau found")


def test_oblique_axis_sequence_above_200_is_built_and_validated(tmp_path):
    pytest.importorskip("pypulseq")
    from pns_interface.core.pulseq_export import build_pns_test_sequence, PulseqExportError
    axis = [1, 1, 0]
    tau = _safe_oblique_tau(axis)
    g = max_gradient_for_tau(tau, axis)
    assert g > 280
    build_pns_test_sequence(g, tau, axis)                    # per channel = 200: fine
    with pytest.raises(PulseqExportError):
        build_pns_test_sequence(g + 1, tau, axis)
    with pytest.raises(PulseqExportError):
        build_pns_test_sequence(201, tau, [1, 0, 0])

    controller = AcquisitionController()
    controller.start(max_pulses=5, precision_percent=2, tau_us=tau, gradient_axis=axis,
                     pulseq_folder=str(tmp_path))
    controller.model.choose_next_gradient = lambda *a, **k: 1000.0
    assert controller.propose_next_gradient() == pytest.approx(g)
    assert controller.last_validation.ok
    assert [f.name for f in tmp_path.glob("*.seq")] == ["pns_pulse.seq"]


def test_forbidden_tau_is_never_relaxed_by_oblique_axis():
    """The forbidden-rise-time test compares the harmonic cap with the
    deliverable gradient; on an oblique axis that gradient is larger, so
    the set of forbidden rise times can only grow."""
    for tau in range(50, 1000, 3):
        if hw.forbidden_band_for_tau(tau, [1, 0, 0]) is None:
            continue
        # a tau forbidden for the fundamental stays forbidden on any axis
        info = hw.forbidden_band_for_tau(tau, [1, 0, 0])
        if info["n"] == 1:
            assert hw.forbidden_band_for_tau(tau, [1, 1, 0]) is not None
