"""Second safety net: check a Pulseq (.seq) file against the forbidden
frequency bands.

The first safeguard (hardware.py) works on *parameters* (tau, G, axis) and
uses a closed-form harmonic model.  This one works on the *file that will
actually be played*: it re-reads the .seq, rebuilds the gradient waveform
of every physical channel (X, Y, Z) and measures its spectrum directly.
Nothing from the first safeguard's maths is reused -- only the table of
bands (FORBIDDEN_BANDS) so that there is a single place to edit it.

A file is accepted only if ALL of these hold:

  1. It can be parsed and contains only what this checker understands
     (trapezoid gradients; no RF, no ADC; the only extension allowed is a
     digital OUTPUT trigger, in a block without any gradient placed before
     the test waveform -- the visual-cue lead-in).  Anything else is
     rejected (fail closed): a file that cannot be checked is not a safe
     file.
  2. Fundamental test: the fundamental frequency of the waveform
     (1 / repetition period) is not inside any forbidden band.
  3. Amplitude test: on every channel, the amplitude of the spectral
     content (fundamental AND all harmonics) inside each band, widened by
     `margin_hz` on both sides, does not exceed that band's limit for
     that channel.

Spectral amplitude: for a train of N whole periods, the amplitude of the
line at f is  A(f) = 2 |X(f)| / T,  X = Fourier transform of g(t) and T =
duration of the train (from the start of the first gradient block to the
end of the last one: a silent lead-in before the waveform is NOT counted,
otherwise it would dilute -- underestimate -- the amplitudes).  For a pure harmonic of amplitude b this returns
exactly b, i.e. the same quantity the limits of the table refer to.  X(f)
is computed exactly (no sampling) from the trapezoid corners.

Command line:
    python -m pns_interface.core.seq_validator  file.seq [folder ...] [-v]
(exit status 1 if any file is rejected).
"""

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .hardware import FORBIDDEN_BANDS, BAND_MARGIN_HZ

GAMMA_HZ_PER_T = 42.576e6          # 1H gyromagnetic ratio (Pulseq convention)
CHANNELS = ("X", "Y", "Z")
FREQ_STEP_HZ = 0.25                # spectral grid; lines are ~10 Hz wide
DEFAULT_BLOCK_RASTER_S = 1e-5
MIN_VERSION = (1, 4)


class SeqParseError(Exception):
    """The .seq file is malformed or uses features this checker refuses."""


class UnsafeSequenceError(Exception):
    """Raised by callers that must stop when a sequence is rejected."""

    def __init__(self, report):
        super().__init__(report.summary())
        self.report = report


# ----------------------------------------------------------------------
# Parsing
# ----------------------------------------------------------------------

@dataclass
class ParsedSeq:
    # channel index -> list of (t_start_s, amplitude_mT_per_m, rise_s, flat_s, fall_s)
    trapezoids: dict
    # duration of the gradient train (first gradient block start -> last
    # gradient block end); used to normalise the spectrum
    total_duration_s: float
    block_durations_s: list
    # silent time before the first gradient block (visual-cue lead-in)
    lead_in_s: float = 0.0
    # number of digital output triggers found in the lead-in
    n_triggers: int = 0


def _read_sections(text):
    sections, current = {}, None
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            current = line[1:-1].strip().upper()
            sections[current] = []
        elif current is not None:
            sections[current].append(line)
    return sections


def parse_seq(path):
    """Parse a .seq file into per-channel trapezoids (see ParsedSeq)."""
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError as error:
        raise SeqParseError(f"cannot read file: {error}") from error

    sections = _read_sections(text)

    # --- version -------------------------------------------------------
    version = {}
    for line in sections.get("VERSION", []):
        parts = line.split()
        if len(parts) == 2:
            try:
                version[parts[0]] = int(parts[1])
            except ValueError:
                pass
    if "major" not in version:
        raise SeqParseError("no [VERSION] section")
    if (version["major"], version.get("minor", 0)) < MIN_VERSION:
        raise SeqParseError(
            f"Pulseq version {version['major']}.{version.get('minor', 0)} "
            f"not supported (need >= {MIN_VERSION[0]}.{MIN_VERSION[1]})"
        )

    # --- definitions ---------------------------------------------------
    raster = DEFAULT_BLOCK_RASTER_S
    for line in sections.get("DEFINITIONS", []):
        parts = line.split()
        if parts and parts[0] == "BlockDurationRaster" and len(parts) > 1:
            try:
                raster = float(parts[1])
            except ValueError as error:
                raise SeqParseError("invalid BlockDurationRaster") from error
    if raster <= 0:
        raise SeqParseError("invalid BlockDurationRaster")

    # --- gradient events -------------------------------------------------
    traps = {}
    for line in sections.get("TRAP", []):
        parts = line.split()
        if len(parts) != 6:
            raise SeqParseError(f"bad [TRAP] line: '{line}'")
        try:
            ident = int(parts[0])
            amp, rise, flat, fall, delay = (float(p) for p in parts[1:])
        except ValueError as error:
            raise SeqParseError(f"bad [TRAP] line: '{line}'") from error
        if rise <= 0 or fall <= 0:
            raise SeqParseError(f"trapezoid {ident} has a zero rise/fall time (not supported)")
        if flat < 0 or delay < 0:
            raise SeqParseError(f"trapezoid {ident} has a negative flat time or delay")
        traps[ident] = (amp, rise * 1e-6, flat * 1e-6, fall * 1e-6, delay * 1e-6)

    arbitrary_ids = set()
    for line in sections.get("GRADIENTS", []):
        parts = line.split()
        if parts:
            try:
                arbitrary_ids.add(int(parts[0]))
            except ValueError:
                pass

    # --- extensions: only digital output triggers are understood ----------
    ext_types, ext_lists, trigger_specs = {}, {}, {}
    current_ext = None
    for line in sections.get("EXTENSIONS", []):
        parts = line.split()
        if parts[0].lower() == "extension":
            if len(parts) != 3:
                raise SeqParseError(f"bad [EXTENSIONS] line: '{line}'")
            name = parts[1].upper()
            if name != "TRIGGERS":
                raise SeqParseError(f"extension {name} is not supported")
            try:
                ext_types[name] = int(parts[2])
            except ValueError as error:
                raise SeqParseError(f"bad [EXTENSIONS] line: '{line}'") from error
            current_ext = name
            continue
        try:
            values = [int(float(p)) for p in parts]
        except ValueError as error:
            raise SeqParseError(f"bad [EXTENSIONS] line: '{line}'") from error
        if current_ext is None:
            if len(values) != 4:
                raise SeqParseError(f"bad extension list line: '{line}'")
            ext_lists[values[0]] = tuple(values[1:])          # (type, ref, next)
        else:
            if len(values) != 5:
                raise SeqParseError(f"bad trigger line: '{line}'")
            trigger_specs[values[0]] = tuple(values[1:])      # (type, channel, delay_us, duration_us)

    def _check_triggers(block_num, ext_id, block_dur_s):
        """Follow the extension list of a block: only output triggers that
        fit in the block are accepted. Returns the number of triggers."""
        count, seen = 0, set()
        while ext_id != 0:
            if ext_id in seen:
                raise SeqParseError(f"block {block_num}: circular extension list")
            seen.add(ext_id)
            if ext_id not in ext_lists:
                raise SeqParseError(f"block {block_num} refers to unknown extension {ext_id}")
            ext_type, ref, nxt = ext_lists[ext_id]
            if ext_type != ext_types.get("TRIGGERS"):
                raise SeqParseError(f"block {block_num} uses an unsupported extension")
            if ref not in trigger_specs:
                raise SeqParseError(f"block {block_num} refers to unknown trigger {ref}")
            trig_type, _channel, delay_us, duration_us = trigger_specs[ref]
            if trig_type != 1:
                raise SeqParseError(
                    f"block {block_num}: only digital OUTPUT triggers are supported")
            if delay_us < 0 or duration_us <= 0 or (delay_us + duration_us) * 1e-6 > block_dur_s + 1e-9:
                raise SeqParseError(f"block {block_num}: trigger does not fit in the block")
            count += 1
            ext_id = nxt
        return count

    # --- blocks ----------------------------------------------------------
    block_lines = sections.get("BLOCKS", [])
    if not block_lines:
        raise SeqParseError("no [BLOCKS] section")

    per_channel = {0: [], 1: [], 2: []}
    block_durations, t_ticks = [], 0
    first_grad_tick, last_grad_end_tick, n_triggers = None, None, 0
    for line in block_lines:
        parts = line.split()
        if len(parts) != 8:
            raise SeqParseError(f"bad [BLOCKS] line: '{line}'")
        try:
            _num, dur, rf, gx, gy, gz, adc, ext = (int(p) for p in parts)
        except ValueError as error:
            raise SeqParseError(f"bad [BLOCKS] line: '{line}'") from error
        if dur <= 0:
            raise SeqParseError(f"block {parts[0]} has a non-positive duration")
        if rf != 0 or adc != 0:
            raise SeqParseError(f"block {parts[0]} contains RF or ADC events (not supported)")
        has_gradient = any((gx, gy, gz))
        if ext != 0:
            # Only the visual-cue lead-in may carry an extension: output
            # triggers, no gradient, before the test waveform.
            if has_gradient:
                raise SeqParseError(
                    f"block {parts[0]}: extension in a gradient block (not supported)")
            if first_grad_tick is not None:
                raise SeqParseError(
                    f"block {parts[0]}: trigger after the start of the waveform (not supported)")
            n_triggers += _check_triggers(parts[0], ext, dur * raster)
        if has_gradient:
            if first_grad_tick is None:
                first_grad_tick = t_ticks
            last_grad_end_tick = t_ticks + dur

        t0 = t_ticks * raster
        for channel, ident in enumerate((gx, gy, gz)):
            if ident == 0:
                continue
            if ident in arbitrary_ids:
                raise SeqParseError(
                    f"block {parts[0]} uses an arbitrary gradient (not supported)"
                )
            if ident not in traps:
                raise SeqParseError(f"block {parts[0]} refers to unknown gradient id {ident}")
            amp_hz, rise, flat, fall, delay = traps[ident]
            per_channel[channel].append(
                (t0 + delay, amp_hz / GAMMA_HZ_PER_T * 1e3, rise, flat, fall)
            )
        block_durations.append(dur * raster)
        t_ticks += dur

    if not any(per_channel.values()):
        raise SeqParseError("no gradient waveform found in the file")

    # Spectrum normalisation: duration of the gradient train only (a silent
    # lead-in or tail must not dilute the measured amplitudes).
    train_duration = (last_grad_end_tick - first_grad_tick) * raster
    return ParsedSeq(per_channel, train_duration, block_durations,
                     lead_in_s=first_grad_tick * raster, n_triggers=n_triggers)


# ----------------------------------------------------------------------
# Spectrum
# ----------------------------------------------------------------------

def spectral_amplitude(trapezoids, freqs_hz, total_duration_s):
    """Spectral amplitude A(f) = 2|X(f)|/T (mT/m) of a sum of trapezoids.

    g'' is a sum of Dirac pulses at the four corners of each trapezoid, so
        X(w) = -(1/w^2) * sum[ s_r (e^{-jw ta} - e^{-jw tb})
                             - s_f (e^{-jw tc} - e^{-jw td}) ]
    with s_r = A/rise, s_f = A/fall.  Exact for piecewise-linear signals.
    """
    freqs = np.asarray(freqs_hz, dtype=float)
    if not trapezoids:
        return np.zeros_like(freqs)

    t0, amp, rise, flat, fall = (np.array(col, dtype=float) for col in zip(*trapezoids))
    ta, tb = t0, t0 + rise
    tc = tb + flat
    td = tc + fall
    s_r, s_f = amp / rise, amp / fall

    out = np.empty_like(freqs)
    chunk = 400
    for i in range(0, len(freqs), chunk):
        w = 2 * np.pi * freqs[i:i + chunk, None]
        total = (
            s_r * (np.exp(-1j * w * ta) - np.exp(-1j * w * tb))
            - s_f * (np.exp(-1j * w * tc) - np.exp(-1j * w * td))
        ).sum(axis=1)
        out[i:i + chunk] = np.abs(total) / (w[:, 0] ** 2)
    return 2.0 * out / total_duration_s


def fundamental_frequency(trapezoids):
    """Repetition frequency (Hz) of a train of trapezoids, from the
    spacing of the first two lobes with the same polarity (bipolar train:
    every second lobe; unipolar: every lobe).  None if it cannot be
    determined (fewer than two lobes of the same polarity)."""
    if not trapezoids:
        return None
    first = trapezoids[0]
    for other in trapezoids[1:]:
        if np.sign(other[1]) == np.sign(first[1]):
            period = other[0] - first[0]
            return 1.0 / period if period > 0 else None
    return None


# ----------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------

@dataclass
class BandCheck:
    channel: str
    band_idx: int
    f_lo: float
    f_hi: float
    limit_mT_per_m: float
    peak_freq_hz: float
    peak_amp_mT_per_m: float

    @property
    def ok(self):
        return self.peak_amp_mT_per_m <= self.limit_mT_per_m

    @property
    def ratio(self):
        return self.peak_amp_mT_per_m / self.limit_mT_per_m


@dataclass
class Violation:
    kind: str                 # "fundamental" or "amplitude"
    channel: str
    f_lo: float
    f_hi: float
    freq_hz: float
    amplitude_mT_per_m: float
    limit_mT_per_m: float

    def __str__(self):
        band = f"{self.f_lo:g}-{self.f_hi:g} Hz"
        if self.kind == "fundamental":
            return (f"channel {self.channel}: fundamental {self.freq_hz:.1f} Hz "
                    f"is inside the forbidden band {band}")
        return (f"channel {self.channel}: {self.amplitude_mT_per_m:.2f} mT/m at "
                f"{self.freq_hz:.1f} Hz exceeds the limit {self.limit_mT_per_m:g} mT/m "
                f"of band {band}")


@dataclass
class SeqValidationReport:
    path: str
    errors: list = field(default_factory=list)       # file could not be checked
    violations: list = field(default_factory=list)
    checks: list = field(default_factory=list)       # every (channel, band) tested
    fundamental_hz: float = None
    lobe_duration_s: float = None
    margin_hz: float = BAND_MARGIN_HZ

    @property
    def ok(self):
        return not self.errors and not self.violations

    def summary(self, verbose=False):
        name = Path(self.path).name
        if self.errors:
            return f"{name}: REJECTED (cannot be verified)\n  " + "\n  ".join(self.errors)
        lines = []
        head = "OK" if self.ok else "REJECTED"
        f0 = f"{self.fundamental_hz:.1f} Hz" if self.fundamental_hz else "n/a"
        lines.append(f"{name}: {head} (fundamental {f0})")
        lines.extend(f"  {v}" for v in self.violations)
        if verbose:
            lines.append(f"  {'ch':<3}{'band (Hz)':<14}{'limit':>7}{'peak':>9}{'at (Hz)':>10}{'%':>7}")
            for c in self.checks:
                if c.peak_amp_mT_per_m < 1e-9:
                    continue
                lines.append(
                    f"  {c.channel:<3}{c.f_lo:g}-{c.f_hi:g}".ljust(17)
                    + f"{c.limit_mT_per_m:>7g}{c.peak_amp_mT_per_m:>9.2f}"
                    f"{c.peak_freq_hz:>10.1f}{100 * c.ratio:>6.0f}%"
                )
        return "\n".join(lines)


# ----------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------

def validate_seq_file(path, bands=None, margin_hz=None, freq_step_hz=FREQ_STEP_HZ,
                      fundamental_only=False):
    """Check one .seq file. Never raises for a bad file: problems are
    reported in `errors` (and make `report.ok` False).

    fundamental_only=True ignores the harmonics: only the fundamental
    is tested (it must not be in a forbidden band, nor exceed the band's
    amplitude limit when it falls in the margin around a band).
    """
    margin = BAND_MARGIN_HZ if margin_hz is None else margin_hz
    try:
        parsed = parse_seq(path)
    except SeqParseError as error:
        report = SeqValidationReport(str(path), margin_hz=margin)
        report.errors.append(str(error))
        return report
    return validate_parsed(parsed, str(path), bands=bands, margin_hz=margin_hz,
                           freq_step_hz=freq_step_hz, fundamental_only=fundamental_only)


def validate_parsed(parsed, path="", bands=None, margin_hz=None, freq_step_hz=FREQ_STEP_HZ,
                    fundamental_only=False):
    """Same checks as validate_seq_file, on an already parsed waveform
    (ParsedSeq). Lets the Spectrum window give the very same verdict for a
    pulse that has no file yet (or whose file was never created because it
    was rejected)."""
    bands = FORBIDDEN_BANDS if bands is None else bands
    margin_hz = BAND_MARGIN_HZ if margin_hz is None else margin_hz
    report = SeqValidationReport(str(path), margin_hz=margin_hz)

    for channel, trapezoids in parsed.trapezoids.items():
        if not trapezoids:
            continue
        name = CHANNELS[channel]

        # --- 2. fundamental test (no tolerance on the band edges) ------
        f0 = fundamental_frequency(trapezoids)
        if f0 is not None:
            if report.fundamental_hz is None:
                report.fundamental_hz = f0
                _, _, rise, flat, fall = trapezoids[0]
                report.lobe_duration_s = rise + flat + fall
            for lo, hi, limits in bands:
                if lo <= f0 <= hi:
                    report.violations.append(Violation(
                        "fundamental", name, lo, hi, f0,
                        float(spectral_amplitude(trapezoids, [f0], parsed.total_duration_s)[0]),
                        limits[channel]))

        # --- 3. amplitude test: fundamental + every harmonic -----------
        for idx, (lo, hi, limits) in enumerate(bands):
            if fundamental_only:
                # only the fundamental line, and only if it reaches this band
                if f0 is None or not (lo - margin_hz <= f0 <= hi + margin_hz):
                    continue
                freqs = np.array([f0])
            else:
                f_start = max(lo - margin_hz, freq_step_hz)
                freqs = np.arange(f_start, hi + margin_hz + freq_step_hz / 2, freq_step_hz)
            amps = spectral_amplitude(trapezoids, freqs, parsed.total_duration_s)
            k = int(np.argmax(amps))
            check = BandCheck(name, idx, lo, hi, float(limits[channel]),
                              float(freqs[k]), float(amps[k]))
            report.checks.append(check)
            if not check.ok:
                report.violations.append(Violation(
                    "amplitude", name, lo, hi, check.peak_freq_hz,
                    check.peak_amp_mT_per_m, check.limit_mT_per_m))
    return report


# ----------------------------------------------------------------------
# Command line
# ----------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Check .seq files against the forbidden frequency bands.")
    parser.add_argument("paths", nargs="+", help=".seq files and/or folders")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="show the peak amplitude in every band")
    args = parser.parse_args(argv)

    files = []
    for p in map(Path, args.paths):
        files.extend(sorted(p.rglob("*.seq")) if p.is_dir() else [p])
    if not files:
        print("No .seq file found.")
        return 1

    n_bad = 0
    for f in files:
        report = validate_seq_file(f)
        print(report.summary(verbose=args.verbose))
        n_bad += not report.ok
    print(f"\n{len(files) - n_bad}/{len(files)} file(s) accepted.")
    return 1 if n_bad else 0


if __name__ == "__main__":
    sys.exit(main())
