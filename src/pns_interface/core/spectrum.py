"""Spectral decomposition of the test waveform, for display.

Pure computation (no Tk): used by the "Spectrum" window to draw, for each
physical channel (X, Y, Z), the spectral lines of the gradient waveform
together with the maximum allowed amplitude in each forbidden band
(FORBIDDEN_BANDS in hardware.py).

Two sources, giving the same quantity (amplitude in mT/m of the spectral
line at f, the quantity the limits of the table refer to):

  * spectrum_from_params : closed-form harmonics of the bipolar trapezoid
    train (tau, plateau gradient G, axis).  Always available, instant.
  * spectrum_from_seq    : measured on the .seq file that will actually be
    played (same maths as the second safeguard, seq_validator.py).
"""

from dataclasses import dataclass, field

import math

import numpy as np

from .hardware import (
    N_LOBES,
    FORBIDDEN_BANDS,
    BAND_MARGIN_HZ,
    PLATEAU_DURATION_US,
    harmonic_amplitude,
    tau_to_frequency,
    _axis_weights,
)
from .seq_validator import (
    CHANNELS,
    ParsedSeq,
    parse_seq,
    validate_parsed,
    validate_seq_file,
    SeqParseError,
    spectral_amplitude,
    fundamental_frequency,
)

# Upper edge of the displayed spectrum (just above the last forbidden band).
DISPLAY_F_MAX_HZ = 2600.0
# Lines below this amplitude (mT/m) are not worth drawing.
_MIN_AMPLITUDE = 1e-6


@dataclass
class SpectrumLine:
    order: int
    freq_hz: float
    amplitude: float          # mT/m
    band_idx: int = None      # forbidden band (incl. margin) it falls in, if any
    limit: float = None       # allowed amplitude in that band for this channel
    exceeds: bool = False


@dataclass
class ChannelSpectrum:
    channel: str
    active: bool
    lines: list = field(default_factory=list)

    @property
    def peak(self):
        return max((l.amplitude for l in self.lines), default=0.0)

    @property
    def violations(self):
        return [l for l in self.lines if l.exceeds]


@dataclass
class SpectrumResult:
    source: str                       # "parameters" or "seq file"
    f0_hz: float
    channels: list                    # [ChannelSpectrum] for X, Y, Z
    error: str = None

    @property
    def ok(self):
        return self.error is None and not any(c.violations for c in self.channels)


def _band_of(freq_hz, margin_hz=BAND_MARGIN_HZ):
    for idx, (lo, hi, _limits) in enumerate(FORBIDDEN_BANDS):
        if lo - margin_hz <= freq_hz <= hi + margin_hz:
            return idx
    return None


def _flag(line, channel_index):
    idx = _band_of(line.freq_hz)
    if idx is not None:
        line.band_idx = idx
        line.limit = float(FORBIDDEN_BANDS[idx][2][channel_index])
        line.exceeds = line.amplitude > line.limit
    return line


def spectrum_from_params(tau_us, gradient_mT_per_m, axis=None,
                         plateau_us=PLATEAU_DURATION_US, f_max_hz=DISPLAY_F_MAX_HZ):
    """Harmonics (odd orders) of the bipolar trapezoid train, per channel."""
    weights = _axis_weights(axis)
    f0 = tau_to_frequency(tau_us, plateau_us)
    channels = [ChannelSpectrum(CHANNELS[c], weights[c] > 0) for c in range(3)]
    n = 1
    while n * f0 <= f_max_hz:
        b = harmonic_amplitude(n, tau_us, plateau_us) * gradient_mT_per_m
        if b > _MIN_AMPLITUDE:
            for c, ch in enumerate(channels):
                amp = b * weights[c]
                if amp > _MIN_AMPLITUDE:
                    ch.lines.append(_flag(SpectrumLine(n, n * f0, amp), c))
        n += 2
    return SpectrumResult("parameters", f0, channels)


def spectrum_from_seq(path, f_max_hz=DISPLAY_F_MAX_HZ):
    """Spectral lines measured on a .seq file (multiples of its fundamental)."""
    try:
        parsed = parse_seq(path)
    except SeqParseError as error:
        return SpectrumResult("seq file", None, [], error=str(error))

    channels, f0_ref = [], None
    for c in range(3):
        traps = parsed.trapezoids.get(c) or []
        ch = ChannelSpectrum(CHANNELS[c], bool(traps))
        channels.append(ch)
        if not traps:
            continue
        f0 = fundamental_frequency(traps)
        if f0 is None:
            continue
        f0_ref = f0_ref or f0
        orders = np.arange(1, int(f_max_hz // f0) + 1)
        amps = spectral_amplitude(traps, orders * f0, parsed.total_duration_s)
        for n, amp in zip(orders, amps):
            if amp > _MIN_AMPLITUDE:
                ch.lines.append(_flag(SpectrumLine(int(n), float(n * f0), float(amp)), c))
    if f0_ref is None:
        return SpectrumResult("seq file", None, channels,
                              error="fundamental frequency cannot be determined")
    return SpectrumResult("seq file", f0_ref, channels)


# ----------------------------------------------------------------------
# Verdict: always the full validator (seq_validator), never the lines alone
# ----------------------------------------------------------------------
#
# The lines drawn above are the exact multiples of f0. The validator also
# measures the *skirt* of every line (the finite train has lines ~1.5 % wide)
# over the whole band widened by BAND_MARGIN_HZ, so a pulse whose f0 lies just
# outside a band can still exceed the limit at the band edge. The verdict shown
# to the user must therefore come from the validator, not from the lines.

def waveform_from_params(tau_us, gradient_mT_per_m, axis=None,
                         plateau_us=PLATEAU_DURATION_US, n_lobes=N_LOBES):
    """The waveform pulseq_export writes (bipolar trapezoid train, lobes
    back to back), as a ParsedSeq, without any file."""
    weights = _axis_weights(axis)
    tau, plateau = tau_us * 1e-6, plateau_us * 1e-6
    lobe = 2 * tau + plateau
    trapezoids = {}
    for c in range(3):
        amp = gradient_mT_per_m * weights[c]
        trapezoids[c] = [
            (i * lobe, amp * (1 if i % 2 == 0 else -1), tau, plateau, tau)
            for i in range(n_lobes)
        ] if amp > 0 else []
    return ParsedSeq(trapezoids, n_lobes * lobe, [lobe] * n_lobes)


def validate_from_params(tau_us, gradient_mT_per_m, axis=None, fundamental_only=False):
    """Validator report for a pulse described by its parameters."""
    return validate_parsed(waveform_from_params(tau_us, gradient_mT_per_m, axis),
                           path="(parameters)", fundamental_only=fundamental_only)


def validate_for_display(seq_path, tau_us, gradient_mT_per_m, axis, fundamental_only=False):
    """Full-validator report for the pulse shown in the Spectrum window:
    measured on its .seq file when there is one, else computed from params."""
    if seq_path:
        return validate_seq_file(seq_path, fundamental_only=fundamental_only)
    return validate_from_params(tau_us, gradient_mT_per_m, axis, fundamental_only)


# ----------------------------------------------------------------------
# Display units: amplitude / power, linear / dB
# ----------------------------------------------------------------------
#
# The limits of FORBIDDEN_BANDS are amplitudes (mT/m) of spectral lines.
# Power of a line of amplitude a is a**2 / 2 ((mT/m)^2, mean power of a
# sinusoid).  Limits and lines are converted with the same function, so a
# line exceeds its limit in one representation iff it does in the others.
# dB are referred to 1 mT/m (amplitude: 20 log10 a) or 1 (mT/m)^2
# (power: 10 log10 (a^2/2)).

QUANTITIES = ("amplitude", "power")
SCALES = ("linear", "dB")
DB_FLOOR = -200.0          # value used for a null amplitude in dB


def convert_amplitude(a, quantity="amplitude", scale="linear"):
    """Convert a spectral-line amplitude (mT/m) to the displayed quantity."""
    if quantity not in QUANTITIES or scale not in SCALES:
        raise ValueError(f"unknown quantity/scale: {quantity!r}, {scale!r}")
    if scale == "linear":
        return a if quantity == "amplitude" else a * a / 2.0
    if a <= 0:
        return DB_FLOOR
    if quantity == "amplitude":
        return 20.0 * math.log10(a)
    return 10.0 * math.log10(a * a / 2.0)


def axis_label(quantity="amplitude", scale="linear"):
    if scale == "dB":
        return "dB re 1 mT/m" if quantity == "amplitude" else "dB re 1 (mT/m)^2"
    return "mT/m" if quantity == "amplitude" else "(mT/m)^2"
