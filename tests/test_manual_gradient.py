"""Step 2: gradient chosen freely by the user, with exactly the same
safeguards as a gradient proposed by the model."""

import pytest

from pns_interface.core import hardware as hw
from pns_interface.core import acquisition as acq_mod
from pns_interface.core.acquisition import AcquisitionController, ManualGradientError
from pns_interface.core.seq_validator import UnsafeSequenceError, SeqValidationReport

AXIS = [1, 0, 0]
SAFE_TAU = 400


def _harmonic_only_tau(axis):
    """A tau whose fundamental is allowed but whose harmonic cap is below
    the hardware limit (so the whole tau is forbidden when blocking is ON)."""
    for tau in range(50, 1500, 10):
        limit, idx, n = hw.harmonic_limit_for_tau(tau, axis)
        if idx is not None and n > 1 and limit < hw.max_gradient_for_tau(tau, axis) \
                and not hw.is_tau_forbidden(tau):
            return tau, limit
    pytest.fail("no suitable tau found")


def _controller(tmp_path, tau=SAFE_TAU, axis=AXIS, block_harmonics=True):
    c = AcquisitionController()
    c.start(max_pulses=5, precision_percent=2, tau_us=tau, gradient_axis=axis,
            pulseq_folder=str(tmp_path), block_harmonics=block_harmonics)
    return c


def test_suggestion_has_no_side_effect(tmp_path):
    c = _controller(tmp_path)
    g = c.suggest_next_gradient()
    assert 0 < g <= c.max_gradient()
    assert c.current_gradient is None
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("value", [0, -5, 200.01, 1000, "abc", None])
def test_out_of_range_gradient_refused_no_file(tmp_path, value):
    c = _controller(tmp_path)
    with pytest.raises(ManualGradientError):
        c.apply_manual_gradient(value)
    assert c.current_gradient is None
    assert list(tmp_path.iterdir()) == []
    with pytest.raises(RuntimeError):
        c.record_response(True, tau_us=SAFE_TAU)        # no pulse ready


def test_range_follows_axis(tmp_path):
    pytest.importorskip("pypulseq")
    # 250 mT/m: refused on X, accepted on an oblique axis (if tau is safe there)
    c = _controller(tmp_path)
    assert "hardware limit" in c.check_manual_gradient(250)
    axis = [1, 1, 0]
    tau = next(t for t in range(250, 1000, 5) if hw.forbidden_band_for_tau(t, axis) is None)
    c = _controller(tmp_path, tau=tau, axis=axis)
    assert c.check_manual_gradient(250) is None
    assert c.apply_manual_gradient(250) == 250
    assert [f.name for f in tmp_path.iterdir()] == ["pns_pulse.seq"]


def test_gradient_at_forbidden_tau_refused(tmp_path):
    c = _controller(tmp_path, tau=200)                   # fundamental in a band
    assert hw.is_tau_forbidden(200)
    with pytest.raises(ManualGradientError, match="forbidden"):
        c.apply_manual_gradient(10)
    assert list(tmp_path.iterdir()) == []


def test_gradient_above_harmonic_ceiling_refused(tmp_path):
    tau, cap = _harmonic_only_tau(tuple(AXIS))
    c = _controller(tmp_path, tau=tau)
    assert c.manual_gradient_limit() == pytest.approx(cap)
    with pytest.raises(ManualGradientError, match="harmonic"):
        c.apply_manual_gradient(min(cap * 1.1, c.max_gradient()))
    assert list(tmp_path.iterdir()) == []
    # the whole rise time stays excluded (project rule), even below the cap
    with pytest.raises(ManualGradientError, match="forbidden"):
        c.apply_manual_gradient(cap * 0.5)
    assert list(tmp_path.iterdir()) == []


def test_refusal_withdraws_previous_pulse_file(tmp_path):
    pytest.importorskip("pypulseq")
    c = _controller(tmp_path)
    assert c.apply_manual_gradient(30) == 30
    c.record_response(False, tau_us=SAFE_TAU)
    assert [f.name for f in tmp_path.iterdir()] == ["pns_pulse.seq"]
    with pytest.raises(ManualGradientError):
        c.apply_manual_gradient(500)
    assert list(tmp_path.iterdir()) == []


def test_rejection_by_validate_seq_file_creates_no_file(tmp_path, monkeypatch):
    pytest.importorskip("pypulseq")

    def reject(path, fundamental_only=False):
        return SeqValidationReport(path=str(path), errors=["forced rejection (test)"])

    monkeypatch.setattr(acq_mod, "validate_seq_file", reject)
    c = _controller(tmp_path)
    with pytest.raises(UnsafeSequenceError):
        c.apply_manual_gradient(30)
    assert list(tmp_path.iterdir()) == []
    assert c.current_gradient is None
    assert c.last_rejection["gradient"] == 30
    # the user may then try another value (here accepted once the check passes)
    monkeypatch.undo()
    assert c.apply_manual_gradient(25) == 25
    assert [f.name for f in tmp_path.iterdir()] == ["pns_pulse.seq"]


def test_valid_manual_gradient_recorded_as_sent(tmp_path):
    pytest.importorskip("pypulseq")
    c = _controller(tmp_path)
    sent = [37.5, 80.0, 52.25]
    for i, g in enumerate(sent):
        assert c.apply_manual_gradient(g) == g
        assert c.last_validation.ok
        c.record_response(i == 1, tau_us=SAFE_TAU)
    assert c.gradient_values == sent
    assert c.acq_gradient_values == sent
    assert c.stimulated == [False, True, False]
    assert len(c.threshold_estimates) == 3          # the model keeps estimating


def test_harmonic_blocking_off_uses_hardware_limit_only(tmp_path):
    tau, cap = _harmonic_only_tau(tuple(AXIS))
    c = _controller(tmp_path, tau=tau, block_harmonics=False)
    assert c.manual_gradient_limit() == pytest.approx(c.max_gradient())
    assert c.check_manual_gradient(min(cap * 1.1, c.max_gradient())) is None


# ----------------------------------------------------------------------
# Ceiling: first stimulation of the acquisition + 20 mT/m
# ----------------------------------------------------------------------
def test_manual_ceiling_above_first_stimulation(tmp_path):
    pytest.importorskip("pypulseq")
    c = _controller(tmp_path)
    assert c.stimulation_ceiling() is None
    assert c.manual_gradient_limit() == pytest.approx(c.max_gradient())   # no stimulation yet
    c.apply_manual_gradient(60)
    c.record_response(False, tau_us=SAFE_TAU)
    assert c.stimulation_ceiling() is None                                 # a "No" sets no ceiling
    c.apply_manual_gradient(80)
    c.record_response(True, tau_us=SAFE_TAU)
    assert c.first_stimulation_gradient() == 80
    assert c.manual_gradient_limit() == pytest.approx(100.0)
    reason = c.check_manual_gradient(100.5)
    assert reason is not None and "first stimulation" in reason
    with pytest.raises(ManualGradientError):
        c.apply_manual_gradient(120)
    assert list(tmp_path.glob("*.seq")) == []                              # refused: no file
    assert c.check_manual_gradient(100) is None
    c.apply_manual_gradient(70)
    c.record_response(True, tau_us=SAFE_TAU)                               # a lower stimulation...
    assert c.manual_gradient_limit() == pytest.approx(100.0)               # ...keeps the FIRST one
    c.start(max_pulses=5, precision_percent=2, tau_us=SAFE_TAU, gradient_axis=AXIS,
            pulseq_folder=str(tmp_path))
    assert c.stimulation_ceiling() is None                                 # new acquisition: reset


# ----------------------------------------------------------------------
# Export failure: no pulse ready, previous file removed
# ----------------------------------------------------------------------
def test_export_failure_withdraws_pulse_and_stale_file(tmp_path, monkeypatch):
    c = _controller(tmp_path)
    stale = tmp_path / "pns_pulse.seq"
    stale.write_text("previous pulse")

    def failing_save(*a, **k):
        raise acq_mod.PulseqExportError("disk full")
    monkeypatch.setattr(acq_mod, "save_pns_sequence", failing_save)
    with pytest.raises(acq_mod.PulseqExportError, match="disk full"):
        c.propose_next_gradient()
    assert c.current_gradient is None
    assert not c.is_active()
    assert not stale.exists()                                              # never played instead
    with pytest.raises(RuntimeError):
        c.record_response(True, tau_us=SAFE_TAU)                           # no response accepted
    with pytest.raises(acq_mod.PulseqExportError):
        c.apply_manual_gradient(50)
    assert c.current_gradient is None
