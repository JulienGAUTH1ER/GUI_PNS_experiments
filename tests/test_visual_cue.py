"""Visual cue: output trigger + programmable silent delay before the test
waveform. The second safeguard must still measure the same spectrum."""

import re

import pytest

pytest.importorskip("pypulseq")

from pns_interface.core import hardware as hw  # noqa: E402
from pns_interface.core.acquisition import AcquisitionController  # noqa: E402
from pns_interface.core.pulseq_export import (  # noqa: E402
    PulseqExportError, build_pns_test_sequence,
)
from pns_interface.core.seq_validator import (  # noqa: E402
    SeqParseError, UnsafeSequenceError, parse_seq, validate_seq_file,
)

TAU, AXIS = 400, [1, 0, 0]


def _write(tmp_path, name, gradient=50.0, tau=TAU, axis=AXIS, **kwargs):
    path = tmp_path / name
    build_pns_test_sequence(gradient, tau, axis, **kwargs).write(str(path))
    return path


def test_sequence_starts_with_trigger_then_delay(tmp_path):
    path = _write(tmp_path, "cue.seq", cue_delay_s=1.0)
    parsed = parse_seq(path)
    assert parsed.n_triggers == 1
    assert parsed.lead_in_s == pytest.approx(1.0)
    first_gradient = min(t for t, *_ in parsed.trapezoids[0])
    assert first_gradient == pytest.approx(1.0)               # waveform 1 s after the trigger
    text = path.read_text()
    assert "extension TRIGGERS" in text
    assert re.search(r"CueDelay_s\s+1", text)


def test_no_cue_no_trigger(tmp_path):
    parsed = parse_seq(_write(tmp_path, "plain.seq"))
    assert parsed.n_triggers == 0 and parsed.lead_in_s == 0


@pytest.mark.parametrize("delay", [0.5, 1.0, 2.5])
def test_programmable_delay(tmp_path, delay):
    parsed = parse_seq(_write(tmp_path, "d.seq", cue_delay_s=delay))
    assert parsed.lead_in_s == pytest.approx(delay)


@pytest.mark.parametrize("delay", [0.0, 0.05, 11.0, -1.0])
def test_delay_out_of_range_refused(delay):
    with pytest.raises(PulseqExportError):
        build_pns_test_sequence(50.0, TAU, AXIS, cue_delay_s=delay)


def test_unknown_trigger_channel_refused():
    with pytest.raises(PulseqExportError):
        build_pns_test_sequence(50.0, TAU, AXIS, cue_delay_s=1.0, cue_trigger_channel="bogus")


def test_lead_in_does_not_dilute_the_spectrum(tmp_path):
    """Key safety property: the measured band amplitudes are the same with
    and without the silent lead-in (normalised by the train duration)."""
    plain = validate_seq_file(_write(tmp_path, "a.seq", gradient=150.0))
    cued = validate_seq_file(_write(tmp_path, "b.seq", gradient=150.0, cue_delay_s=2.0))
    assert plain.ok == cued.ok
    assert cued.fundamental_hz == pytest.approx(plain.fundamental_hz)
    for a, b in zip(plain.checks, cued.checks):
        assert b.peak_amp_mT_per_m == pytest.approx(a.peak_amp_mT_per_m, rel=1e-6)


def test_unsafe_pulse_still_rejected_with_cue(tmp_path):
    # tau = 200 us: fundamental in a forbidden band
    assert hw.is_tau_forbidden(200)
    report = validate_seq_file(_write(tmp_path, "bad.seq", gradient=50.0, tau=200, cue_delay_s=1.0))
    assert not report.ok


def _edit(path, old, new):
    text = path.read_text()
    assert old in text
    path.write_text(text.replace(old, new, 1))


def test_input_trigger_rejected(tmp_path):
    path = _write(tmp_path, "in.seq", cue_delay_s=1.0)
    _edit(path, "extension TRIGGERS 1\n1 1 ", "extension TRIGGERS 1\n1 2 ")   # type 2 = input
    assert not validate_seq_file(path).ok


def test_other_extension_rejected(tmp_path):
    path = _write(tmp_path, "lbl.seq", cue_delay_s=1.0)
    _edit(path, "extension TRIGGERS 1", "extension LABELSET 1")
    assert not validate_seq_file(path).ok


def test_trigger_in_gradient_block_rejected(tmp_path):
    path = _write(tmp_path, "g.seq", cue_delay_s=1.0)
    text = path.read_text()
    # move the extension reference from the lead-in block to the first gradient block
    lines = text.splitlines()
    i = lines.index("[BLOCKS]")
    b1, b2 = lines[i + 1].split(), lines[i + 2].split()
    b1[7], b2[7] = "0", "1"
    lines[i + 1], lines[i + 2] = " ".join(b1), " ".join(b2)
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(SeqParseError, match="gradient block"):
        parse_seq(path)
    assert not validate_seq_file(path).ok


def test_controller_passes_cue_and_rejection_still_creates_no_file(tmp_path):
    c = AcquisitionController()
    c.start(max_pulses=3, precision_percent=2, tau_us=TAU, gradient_axis=AXIS,
            pulseq_folder=str(tmp_path), cue_delay_s=1.5)
    c.model.choose_next_gradient = lambda *a, **k: 40.0
    c.propose_next_gradient()
    parsed = parse_seq(tmp_path / "pns_pulse.seq")
    assert parsed.n_triggers == 1 and parsed.lead_in_s == pytest.approx(1.5)
    assert c.last_validation.ok

    c.start(max_pulses=3, precision_percent=2, tau_us=200, gradient_axis=AXIS,
            pulseq_folder=str(tmp_path))                   # cue setting kept
    assert c.cue_delay_s == 1.5
    c.model.choose_next_gradient = lambda *a, **k: 40.0
    with pytest.raises(UnsafeSequenceError):
        c.propose_next_gradient()
    assert list(tmp_path.iterdir()) == []

    c.start(max_pulses=3, precision_percent=2, tau_us=TAU, gradient_axis=AXIS,
            pulseq_folder=str(tmp_path), cue_delay_s=None)
    c.model.choose_next_gradient = lambda *a, **k: 40.0
    c.propose_next_gradient()
    assert parse_seq(tmp_path / "pns_pulse.seq").n_triggers == 0
