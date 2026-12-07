import pytest

from pns_interface.core.hardware import FORBIDDEN_BANDS
from pns_interface.core.spectrum import spectrum_from_params, spectrum_from_seq
from pns_interface.core.pulseq_export import save_pns_sequence

pytest.importorskip("pypulseq")


def test_params_only_active_channel_has_lines():
    r = spectrum_from_params(300, 100, [1, 0, 0])
    assert r.channels[0].lines and not r.channels[1].lines and not r.channels[2].lines
    assert r.f0_hz == pytest.approx(1e6 / (4 * 300 + 2 * 500))


def test_params_flags_line_above_band_limit():
    r = spectrum_from_params(135, 200, [1, 0, 0])
    assert not r.ok
    assert all(l.amplitude > l.limit for l in r.channels[0].violations)


def test_params_small_gradient_ok():
    assert spectrum_from_params(135, 1, [1, 0, 0]).ok


def test_seq_spectrum_matches_closed_form(tmp_path):
    path = save_pns_sequence(str(tmp_path), pulse_index=1, gradient_mT_per_m=100,
                             tau_us=300, axis=[1, 0, 0])
    from_seq = spectrum_from_seq(path)
    from_par = spectrum_from_params(300, 100, [1, 0, 0])
    seq = {l.order: l.amplitude for l in from_seq.channels[0].lines}
    par = {l.order: l.amplitude for l in from_par.channels[0].lines}
    for n in (1, 3, 5):
        assert seq[n] == pytest.approx(par[n], rel=1e-3)


def test_seq_unreadable_file_reports_error(tmp_path):
    bad = tmp_path / "x.seq"
    bad.write_text("garbage")
    assert spectrum_from_seq(str(bad)).error


def test_convert_amplitude_units():
    from pns_interface.core.spectrum import convert_amplitude as c
    assert c(20, "amplitude", "linear") == 20
    assert c(20, "power", "linear") == pytest.approx(200.0)
    assert c(10, "amplitude", "dB") == pytest.approx(20.0)
    assert c(10, "power", "dB") == pytest.approx(10 * __import__("math").log10(50))
    assert c(0, "amplitude", "dB") < -100
    with pytest.raises(ValueError):
        c(1, "energy", "linear")


def test_ordering_preserved_between_units():
    from pns_interface.core.spectrum import convert_amplitude as c
    for q in ("amplitude", "power"):
        for s in ("linear", "dB"):
            assert c(30, q, s) > c(20, q, s)


def test_params_waveform_gives_same_verdict_as_the_file(tmp_path):
    """The Spectrum window uses the full validator, also without a file."""
    pytest.importorskip("pypulseq")
    from pns_interface.core.pulseq_export import save_pns_sequence
    from pns_interface.core.spectrum import validate_from_params
    from pns_interface.core.seq_validator import validate_seq_file
    for tau, g in ((220, 100), (100, 50), (400, 60)):
        path = save_pns_sequence(tmp_path, 1, g, tau, [1, 0, 0])
        file_report = validate_seq_file(path)
        param_report = validate_from_params(tau, g, [1, 0, 0])
        assert file_report.ok == param_report.ok
        assert [(v.channel, round(v.freq_hz, 1), round(v.amplitude_mT_per_m, 2))
                for v in file_report.violations] == \
               [(v.channel, round(v.freq_hz, 1), round(v.amplitude_mT_per_m, 2))
                for v in param_report.violations]


def test_lines_alone_can_look_fine_while_the_validator_rejects():
    """tau = 220 us, X, G = 100 mT/m: f0 = 531.9 Hz is outside every band and
    no multiple of f0 is over a limit, but the line's width reaches 28.7 mT/m at
    545 Hz (band 555-625 Hz minus its 10 Hz margin) > 20 mT/m."""
    from pns_interface.core.spectrum import spectrum_from_params, validate_from_params
    assert spectrum_from_params(220, 100, [1, 0, 0]).ok            # lines only: "green"
    report = validate_from_params(220, 100, [1, 0, 0])
    assert not report.ok
    v = report.violations[0]
    assert v.channel == "X" and v.freq_hz == pytest.approx(545.0)
    assert v.amplitude_mT_per_m == pytest.approx(28.70, abs=0.01)
    assert v.limit_mT_per_m == 20
