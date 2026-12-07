"""Tests for the second safeguard (core/seq_validator.py).

.seq files are written by hand (plain text, Pulseq 1.5 layout) so the
tests do not need pypulseq; one test also checks a file produced by the
real exporter when pypulseq is installed.
"""

import pytest

from pns_interface.core import hardware as hw
from pns_interface.core.acquisition import AcquisitionController
from pns_interface.core.seq_validator import (
    GAMMA_HZ_PER_T,
    UnsafeSequenceError,
    spectral_amplitude,
    parse_seq,
    validate_seq_file,
)
import pns_interface.core.acquisition as acquisition_module


def write_seq(path, g_mT, tau_us, flat_us=500, n_lobes=128, axes=(1, 0, 0), extra_def=""):
    """Bipolar trapezoid train, same structure as the app's exporter.
    `axes` = per-channel scale of g_mT (X, Y, Z)."""
    dur = (2 * tau_us + flat_us) // 10
    traps, rows = [], []
    ids = {}
    for ch, scale in enumerate(axes):
        if scale:
            for sign in (1, -1):
                ids[(ch, sign)] = len(traps) + 1
                traps.append(
                    f" {len(traps) + 1} {sign * g_mT * scale * 1e-3 * GAMMA_HZ_PER_T:.6f} "
                    f"{tau_us} {flat_us} {tau_us} 0"
                )
    for i in range(n_lobes):
        sign = 1 if i % 2 == 0 else -1
        g = [ids.get((ch, sign), 0) for ch in range(3)]
        rows.append(f" {i + 1} {dur} 0 {g[0]} {g[1]} {g[2]} 0 0")
    text = (
        "[VERSION]\nmajor 1\nminor 5\nrevision 0\n\n"
        f"[DEFINITIONS]\nBlockDurationRaster 1e-05\n{extra_def}\n"
        "[BLOCKS]\n" + "\n".join(rows) + "\n\n[TRAP]\n" + "\n".join(traps) + "\n"
    )
    path.write_text(text)
    return path


def test_forbidden_table_matches_specification():
    """Regression lock on the table given by the experimenter."""
    assert hw.FORBIDDEN_BANDS == [
        (555, 625, (20, 20, 90)),
        (1030, 1100, (20, 20, 90)),
        (1200, 1250, (90, 40, 90)),
        (1280, 1330, (30, 20, 90)),
        (1375, 1455, (10, 10, 30)),
        (1655, 1725, (20, 20, 90)),
        (1730, 1800, (90, 90, 30)),
        (1800, 1990, (20, 10, 10)),
        (2080, 2205, (20, 20, 30)),
        (2390, 2490, (20, 20, 90)),
    ]


def test_safe_file_is_accepted(tmp_path):
    report = validate_seq_file(write_seq(tmp_path / "a.seq", 20, 120))
    assert report.ok
    assert report.fundamental_hz == pytest.approx(1e6 / (4 * 120 + 2 * 500), rel=1e-6)


def test_fundamental_in_band_is_rejected(tmp_path):
    # tau = 210 us, plateau 500 us -> f0 = 1/2.24 ms = 446 Hz is fine;
    # tau = 200 us -> f0 = 1/1.8 ms = 555.6 Hz -> inside 555-625 Hz.
    report = validate_seq_file(write_seq(tmp_path / "a.seq", 1, 200))
    assert not report.ok
    assert any(v.kind == "fundamental" for v in report.violations)


def test_spectrum_matches_closed_form_harmonics(tmp_path):
    p = write_seq(tmp_path / "a.seq", 50, 120)
    parsed = parse_seq(p)
    f0 = 1e6 / (4 * 120 + 2 * 500)
    for n in (1, 3, 5, 7):
        a = spectral_amplitude(parsed.trapezoids[0], [n * f0], parsed.total_duration_s)[0]
        assert a == pytest.approx(50 * hw.harmonic_amplitude(n, 120), rel=1e-3)


def test_harmonic_limit_is_enforced_per_axis(tmp_path):
    # Find a tau whose limiting constraint is a harmonic (n > 1) on X.
    for tau in range(50, 1500, 10):
        limit, idx, n = hw.harmonic_limit_for_tau(tau, (1, 0, 0))
        if idx is not None and n > 1 and limit < hw.max_gradient_for_tau(tau) \
                and not hw.is_tau_forbidden(tau):
            break
    else:
        pytest.fail("no suitable tau found")

    below = validate_seq_file(write_seq(tmp_path / "lo.seq", 0.9 * limit, tau))
    above = validate_seq_file(write_seq(tmp_path / "hi.seq", 1.1 * limit, tau))
    assert below.ok, below.summary(verbose=True)
    assert not above.ok
    assert above.violations[0].kind == "amplitude"
    assert above.violations[0].channel == "X"


def test_each_channel_uses_its_own_limit(tmp_path):
    # Band 1730-1800: X limit 90, Z limit 30 -> same waveform, only Z may fail.
    # tau with f0*3 or so in that band; search for one where the harmonic lands there.
    for tau in range(50, 800, 5):
        f0 = hw.tau_to_frequency(tau)
        if any(1740 <= n * f0 <= 1790 for n in (3, 5, 7)) and not hw.is_tau_forbidden(tau):
            n = next(n for n in (3, 5, 7) if 1740 <= n * f0 <= 1790)
            g = 40 / hw.harmonic_amplitude(n, tau)      # 40 mT/m in that harmonic
            gx = validate_seq_file(write_seq(tmp_path / "x.seq", g, tau, axes=(1, 0, 0)))
            gz = validate_seq_file(write_seq(tmp_path / "z.seq", g, tau, axes=(0, 0, 1)))
            assert not [v for v in gx.violations if (v.f_lo, v.f_hi) == (1730, 1800)]
            assert [v for v in gz.violations if (v.f_lo, v.f_hi) == (1730, 1800)]
            return
    pytest.fail("no suitable tau found")


def test_agrees_with_first_safeguard(tmp_path):
    """Whenever the parameter-based guard forbids a rise time, the file-based
    guard must reject the file too (it may be slightly stricter near the
    band edges because it sees the spectral leakage of the finite train)."""
    missed, extra = [], 0
    for tau in range(40, 1500, 20):
        for axis in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
            g = hw.max_gradient_for_tau(tau)
            first = hw.forbidden_band_for_tau(tau, axis) is not None
            second = not validate_seq_file(
                write_seq(tmp_path / "s.seq", g, tau, axes=axis)).ok
            if first and not second:
                missed.append((tau, axis))
            extra += second and not first
    assert not missed, f"second guard accepted what the first one forbids: {missed}"


def test_unsupported_content_is_rejected(tmp_path):
    p = write_seq(tmp_path / "a.seq", 20, 120)
    p.write_text(p.read_text().replace("[TRAP]", "[GRADIENTS]\n 99 1 2 3 0\n\n[TRAP]"))
    # unknown id -> still fine here (not referenced); now reference it:
    text = p.read_text().replace(" 1 74 0 1 0 0 0 0", " 1 74 0 99 0 0 0 0")
    p.write_text(text)
    assert not validate_seq_file(p).ok

    assert not validate_seq_file(tmp_path / "missing.seq").ok
    empty = tmp_path / "e.seq"
    empty.write_text("garbage")
    assert not validate_seq_file(empty).ok


def test_real_exporter_output(tmp_path):
    pytest.importorskip("pypulseq")
    from pns_interface.core.pulseq_export import save_pns_sequence
    p = save_pns_sequence(tmp_path, 1, 20.0, 120, [1, 0, 0])
    assert p.name == "pns_pulse.seq"
    assert validate_seq_file(p).ok
    # same tau but huge gradient on a harmonic-limited tau -> compare with write_seq
    parsed = parse_seq(p)
    assert parsed.trapezoids[0][0][1] == pytest.approx(20.0, rel=1e-4)


def test_controller_withdraws_rejected_pulse(tmp_path, monkeypatch):
    pytest.importorskip("pypulseq")
    controller = AcquisitionController()
    controller.start(max_pulses=5, precision_percent=2, tau_us=200,
                     gradient_axis=[1, 0, 0], pulseq_folder=str(tmp_path))
    # tau = 200 us puts the fundamental in 555-625 Hz -> must be refused.
    with pytest.raises(UnsafeSequenceError):
        controller.propose_next_gradient()
    assert controller.current_gradient is None
    assert not controller.last_validation.ok
    # the rejected file must not stay in the folder where it could be played
    assert controller.current_pulse_seq_path is None
    assert list(tmp_path.glob("*.seq")) == []

    # and the same controller proposes normally for a safe tau
    controller.start(max_pulses=5, precision_percent=2, tau_us=120,
                     gradient_axis=[1, 0, 0], pulseq_folder=str(tmp_path))
    assert controller.propose_next_gradient() is not None
    assert controller.last_validation.ok
    assert [f.name for f in tmp_path.glob("*.seq")] == ["pns_pulse.seq"]


def _harmonic_only_tau(axis=(1, 0, 0)):
    """A rise time whose ONLY problem is a harmonic (fundamental is fine)."""
    for tau in range(30, 1500, 10):   # on the 10 us raster, as the GUI enforces
        if hw.forbidden_band_for_tau(tau, axis) is not None \
                and hw.forbidden_band_for_tau(tau, axis, block_harmonics=False) is None:
            return tau
    pytest.fail("no harmonic-only forbidden tau found")


def test_harmonic_blocking_off_keeps_fundamental_restriction():
    axis = (1, 0, 0)
    tau = _harmonic_only_tau(axis)
    assert hw.forbidden_band_for_tau(tau, axis)["n"] > 1
    assert hw.forbidden_band_for_tau(tau, axis, block_harmonics=False) is None

    # tau = 200 us: fundamental (555.6 Hz) in 555-625 Hz -> forbidden either way
    for blocking in (True, False):
        info = hw.forbidden_band_for_tau(200, axis, block_harmonics=blocking)
        assert info is not None and info["n"] == 1


def test_forbidden_tau_zones_fundamental_only():
    full = hw.forbidden_tau_zones(2000, (1, 0, 0))
    fundamental = hw.forbidden_tau_zones(2000, (1, 0, 0), block_harmonics=False)
    assert fundamental and all(z["n"] == 1 for z in fundamental)
    assert any(z["n"] > 1 for z in full)
    # every fundamental zone is still part of the full set
    for z in fundamental:
        assert any(f["tau_lo"] <= z["tau_lo"] and z["tau_hi"] <= f["tau_hi"] for f in full)


def test_validator_fundamental_only_ignores_harmonics(tmp_path):
    tau = _harmonic_only_tau()
    g = hw.max_gradient_for_tau(tau)
    p = write_seq(tmp_path / "h.seq", g, tau)
    assert not validate_seq_file(p).ok
    assert validate_seq_file(p, fundamental_only=True).ok


def test_validator_fundamental_only_still_rejects_fundamental(tmp_path):
    p = write_seq(tmp_path / "f.seq", 1, 200)
    report = validate_seq_file(p, fundamental_only=True)
    assert not report.ok
    assert any(v.kind == "fundamental" for v in report.violations)


def test_controller_blocking_flag_defaults_to_on():
    controller = AcquisitionController()
    assert controller.block_harmonics is True
    controller.start(max_pulses=3, precision_percent=2)         # not given -> unchanged
    assert controller.block_harmonics is True
    controller.start(max_pulses=3, precision_percent=2, block_harmonics=False)
    assert controller.block_harmonics is False
    controller.start(max_pulses=3, precision_percent=2)         # not given -> unchanged
    assert controller.block_harmonics is False


# blocking ON: one full check; OFF: fundamental-only check (blocking) then full check (warnings)
@pytest.mark.parametrize("blocking, expected_calls", [(True, [False]), (False, [True, False])])
def test_controller_passes_mode_to_validator(tmp_path, monkeypatch, blocking, expected_calls):
    """Runs without pypulseq: export and validator are replaced by stubs."""
    seen = []

    class _Report:
        ok = True

    def fake_save(folder, validator=None, **kw):
        validator(tmp_path / "pns_pulse.seq")        # the export hands the file to the safeguard
        return tmp_path / "pns_pulse.seq"
    monkeypatch.setattr(acquisition_module, "save_pns_sequence", fake_save)
    monkeypatch.setattr(acquisition_module, "validate_seq_file",
                        lambda path, fundamental_only=False: seen.append(fundamental_only) or _Report())

    controller = AcquisitionController()
    controller.start(max_pulses=3, precision_percent=2, tau_us=120,
                     gradient_axis=[1, 0, 0], pulseq_folder=str(tmp_path),
                     block_harmonics=blocking)
    assert controller.propose_next_gradient() is not None
    assert seen == expected_calls


def test_controller_off_still_rejects_fundamental_but_accepts_harmonic(tmp_path):
    pytest.importorskip("pypulseq")
    axis = [1, 0, 0]
    controller = AcquisitionController()

    # fundamental in a band -> withdrawn even with blocking OFF
    controller.start(max_pulses=5, precision_percent=2, tau_us=200, gradient_axis=axis,
                     pulseq_folder=str(tmp_path), block_harmonics=False)
    with pytest.raises(UnsafeSequenceError):
        controller.propose_next_gradient()
    assert list(tmp_path.glob("*.seq")) == []

    # only a harmonic is problematic: rejected when ON, delivered when OFF
    tau = _harmonic_only_tau(tuple(axis))
    controller.start(max_pulses=5, precision_percent=2, tau_us=tau, gradient_axis=axis,
                     pulseq_folder=str(tmp_path), block_harmonics=False)
    controller.model.choose_next_gradient = lambda *a, **k: hw.max_gradient_for_tau(tau)
    assert controller.propose_next_gradient() is not None
    assert [f.name for f in tmp_path.glob("*.seq")] == ["pns_pulse.seq"]
    # ...and the forbidden harmonic is reported as a warning, not an error
    assert controller.last_harmonic_warnings

    controller.start(max_pulses=5, precision_percent=2, tau_us=tau, gradient_axis=axis,
                     pulseq_folder=str(tmp_path), block_harmonics=True)
    controller.model.choose_next_gradient = lambda *a, **k: hw.max_gradient_for_tau(tau)
    with pytest.raises(UnsafeSequenceError):
        controller.propose_next_gradient()


def test_rejected_pulse_never_creates_a_seq_file(tmp_path):
    """Fundamental OR harmonic rejection: nothing, not even a temporary file,
    appears in the Pulseq folder, and the reason is kept for the GUI."""
    pytest.importorskip("pypulseq")
    axis = [1, 0, 0]
    controller = AcquisitionController()
    assert controller.block_harmonics is True

    for tau in (200, _harmonic_only_tau(tuple(axis))):   # fundamental, then harmonic
        controller.start(max_pulses=5, precision_percent=2, tau_us=tau, gradient_axis=axis,
                         pulseq_folder=str(tmp_path))
        controller.model.choose_next_gradient = lambda *a, tau=tau, **k: hw.max_gradient_for_tau(tau)
        with pytest.raises(UnsafeSequenceError):
            controller.propose_next_gradient()
        assert list(tmp_path.iterdir()) == []
        rejection = controller.last_rejection
        assert rejection["tau_us"] == tau and not rejection["report"].ok
        assert controller.current_gradient is None


def test_rejection_removes_the_previous_pulse_file_but_creates_none(tmp_path):
    pytest.importorskip("pypulseq")
    axis = [1, 0, 0]
    controller = AcquisitionController()
    controller.start(max_pulses=5, precision_percent=2, tau_us=400, gradient_axis=axis,
                     pulseq_folder=str(tmp_path))
    controller.model.choose_next_gradient = lambda *a, **k: 10.0
    assert controller.propose_next_gradient() == 10.0
    assert [f.name for f in tmp_path.iterdir()] == ["pns_pulse.seq"]
    assert controller.last_rejection is None

    controller.tau_us = 200                                   # now a forbidden fundamental
    with pytest.raises(UnsafeSequenceError):
        controller.propose_next_gradient()
    assert list(tmp_path.iterdir()) == []                     # stale file withdrawn too


def test_save_pns_sequence_validator_blocks_any_write(tmp_path):
    pytest.importorskip("pypulseq")
    from pns_interface.core.pulseq_export import save_pns_sequence

    def refuse(path):
        assert path.exists()          # it is handed the real file, in a scratch dir
        raise UnsafeSequenceError(validate_seq_file(path))

    with pytest.raises(UnsafeSequenceError):
        save_pns_sequence(tmp_path, 1, 1, 200, [1, 0, 0], validator=refuse)
    assert list(tmp_path.iterdir()) == []
