"""Generates and saves Pulseq (.seq) files for each PNS test pulse.

Each test point chosen by the adaptive model (a gradient amplitude and
a rise time / tau) is turned into a small Pulseq sequence: a train of
trapezoidal gradients on a single axis, matching the parameters that
were actually proposed to the experimenter.

This version is tuned to reproduce the same waveform shape as the
reference MATLAB script (generate_pulseq_file.m):
  - bipolar train: polarity alternates every lobe
  - independent flat_time (not tied to the rise/fall time)
  - lobes played back-to-back (no inter-pulse delay by default)

pypulseq is imported lazily so that the rest of the application keeps
working (import, tests, GUI) even if pypulseq is not installed --
only the export feature itself will be unavailable in that case.
"""

import math
import os
import shutil
import tempfile
from pathlib import Path

from .hardware import MAX_GRADIENT_MT_PER_M, MAX_SLEW_T_PER_M_PER_S, PLATEAU_DURATION_US, N_LOBES

# Visual cue (anti-startle): a digital output trigger at the very start of the
# sequence, followed by a programmable silent delay before the test waveform.
# The scanner sends the trigger to the trigger box -> PsychoPy turns the cue
# green; the gradients start `cue_delay_s` later.
DEFAULT_CUE_DELAY_S = 1.0
MIN_CUE_DELAY_S = 0.1
MAX_CUE_DELAY_S = 10.0
DEFAULT_CUE_TRIGGER_CHANNEL = "ext1"        # Pulseq output channel: ext1, osc0 or osc1
CUE_TRIGGER_CHANNELS = ("ext1", "osc0", "osc1")
CUE_TRIGGER_DURATION_S = 100e-6

class PulseqExportError(Exception):
    """Raised when a .seq file could not be built or written."""


_AXIS_ALIASES = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}
_CHANNELS = ("x", "y", "z")


def _resolve_axis_weights(axis):
    """Turn `axis` into a {channel: weight} mapping for each non-zero
    component, where channel is "x", "y" or "z" and the weights form a
    unit vector (so the overall gradient magnitude still equals
    gradient_mT_per_m, however it's split across channels).

    Accepts either:
      - a single channel name: "x", "y" or "z" (case-insensitive), or
      - a 3-element [Gx, Gy, Gz] vector, e.g. [1, 0, 0] or [0, 1, 1].
        Only the direction matters -- [0, 1, 1] and [0, 2, 2] give the
        same 50/50 split between Y and Z.
    """
    if isinstance(axis, str):
        key = axis.strip().lower()
        if key not in _AXIS_ALIASES:
            raise PulseqExportError(
                f"Unknown axis '{axis}'; expected 'x', 'y', 'z', or a "
                "3-element [Gx, Gy, Gz] vector"
            )
        axis = _AXIS_ALIASES[key]

    try:
        components = list(axis)
    except TypeError as error:
        raise PulseqExportError(
            f"axis must be 'x'/'y'/'z' or a 3-element [Gx, Gy, Gz] vector, got {axis!r}"
        ) from error

    if len(components) != 3:
        raise PulseqExportError(
            f"axis vector must have exactly 3 components [Gx, Gy, Gz], got {axis!r}"
        )

    magnitude = math.sqrt(sum(component ** 2 for component in components))
    if magnitude == 0:
        raise PulseqExportError("axis vector must not be all zeros")

    return {
        channel: component / magnitude
        for channel, component in zip(_CHANNELS, components)
        if component != 0
    }


def _make_grad_set(pp, weights, amplitude_hz_per_m, rise_time_s, flat_time_s, system, sign=1):
    """Build one set of trapezoid gradient events (one per active channel)
    for a given polarity (sign = +1 or -1)."""
    return [
        pp.make_trapezoid(
            channel=channel,
            amplitude=sign * amplitude_hz_per_m * weight,
            rise_time=rise_time_s,
            fall_time=rise_time_s,
            flat_time=flat_time_s,
            system=system,
        )
        for channel, weight in weights.items()
    ]


def build_pns_test_sequence(
    gradient_mT_per_m,
    tau_us,
    axis,
    n_repeats=N_LOBES,
    flat_time_us=PLATEAU_DURATION_US,
    bipolar=True,
    inter_pulse_delay_s=0.0,
    max_grad_mT_per_m=MAX_GRADIENT_MT_PER_M,
    max_slew_T_per_m_per_s=MAX_SLEW_T_PER_M_PER_S,
    cue_delay_s=None,
    cue_trigger_channel=DEFAULT_CUE_TRIGGER_CHANNEL,
):
    """Build a Pulseq Sequence for one PNS test point.

    cue_delay_s       : None (default) = no visual cue. Otherwise the
                         sequence starts with a digital output trigger on
                         `cue_trigger_channel` (for the PsychoPy cue), then
                         `cue_delay_s` seconds without any gradient, then
                         the test waveform.

    gradient_mT_per_m : plateau amplitude of the trapezoid (mT/m), i.e.
                         the magnitude of the resulting gradient vector
    tau_us            : rise time == fall time of the trapezoid (us)
    axis              : "x", "y", "z", or a 3-element [Gx, Gy, Gz]
                         vector, e.g. [1, 0, 0] or [0, 1, 1]. When more
                         than one component is non-zero, the gradient is
                         played simultaneously on those channels, scaled
                         so the combined vector has magnitude
                         gradient_mT_per_m in that direction.
    n_repeats         : how many trapezoid lobes are played
    flat_time_us      : duration of the flat top (us).
    bipolar           : if True (default), polarity alternates every
                         lobe (+, -, +, -, ...), matching the reference
                         MATLAB script. If False, every lobe has the
                         same polarity.
    inter_pulse_delay_s : delay between lobes, in seconds. Defaults to
                         0 (lobes played back-to-back), matching the
                         MATLAB script. Set > 0 to insert a gap.

    Returns a pypulseq.Sequence object (not yet written to disk).
    """
    try:
        import pypulseq as pp
        from pypulseq.convert import convert
    except ImportError as error:
        raise PulseqExportError(
            "pypulseq is not installed. Add 'pypulseq' to requirements.txt "
            "and install it (pip install pypulseq)."
        ) from error

    if gradient_mT_per_m <= 0:
        raise PulseqExportError("gradient_mT_per_m must be positive")
    if tau_us <= 0:
        raise PulseqExportError("tau_us must be positive")
    if flat_time_us is not None and flat_time_us < 0:
        raise PulseqExportError("flat_time_us must be non-negative")
    if cue_delay_s is not None:
        if not MIN_CUE_DELAY_S <= cue_delay_s <= MAX_CUE_DELAY_S:
            raise PulseqExportError(
                f"cue delay must be between {MIN_CUE_DELAY_S:g} and "
                f"{MAX_CUE_DELAY_S:g} s, got {cue_delay_s!r}")
        if cue_trigger_channel not in CUE_TRIGGER_CHANNELS:
            raise PulseqExportError(
                f"cue trigger channel must be one of {CUE_TRIGGER_CHANNELS}, "
                f"got {cue_trigger_channel!r}")

    weights = _resolve_axis_weights(axis)

    # Hardware limit at this rise time (amplitude cap and slew-rate cap),
    # applied to EACH physical channel: channel c plays G * w_c, so the
    # largest vector magnitude is the channel limit / max(w_c).
    channel_limit = min(max_grad_mT_per_m, max_slew_T_per_m_per_s * 1e3 * tau_us * 1e-6)
    hardware_limit = channel_limit / max(abs(w) for w in weights.values())
    if gradient_mT_per_m > hardware_limit + 1e-6:
        raise PulseqExportError(
            f"gradient {gradient_mT_per_m:g} mT/m exceeds the hardware limit "
            f"({hardware_limit:g} mT/m at tau = {tau_us:g} us on this axis, "
            f"i.e. {channel_limit:g} mT/m per channel)"
        )

    system = pp.Opts(
        max_grad=max_grad_mT_per_m,
        grad_unit="mT/m",
        max_slew=max_slew_T_per_m_per_s,
        slew_unit="T/m/s",
        rf_ringdown_time=0,
        rf_dead_time=0,
    )
    seq = pp.Sequence(system=system)

    rise_time_s = tau_us * 1e-6
    flat_time_s = (tau_us if flat_time_us is None else flat_time_us) * 1e-6
    amplitude_hz_per_m = convert(from_value=gradient_mT_per_m, from_unit="mT/m")

    grads_pos = _make_grad_set(
        pp, weights, amplitude_hz_per_m, rise_time_s, flat_time_s, system, sign=1
    )
    grads_neg = (
        _make_grad_set(pp, weights, amplitude_hz_per_m, rise_time_s, flat_time_s, system, sign=-1)
        if bipolar
        else None
    )

    if cue_delay_s is not None:
        # Lead-in: trigger for the visual cue + silent delay (no gradient).
        trigger = pp.make_digital_output_pulse(
            channel=cue_trigger_channel, duration=CUE_TRIGGER_DURATION_S, system=system)
        seq.add_block(trigger, pp.make_delay(cue_delay_s))

    for i in range(n_repeats):
        # Gradients on different channels within the same add_block()
        # call are played simultaneously, so a multi-axis direction
        # like [0, 1, 1] becomes one combined diagonal gradient.
        blocks = grads_neg if (bipolar and i % 2 == 1) else grads_pos
        seq.add_block(*blocks)
        if inter_pulse_delay_s > 0:
            seq.add_block(pp.make_delay(inter_pulse_delay_s))

    seq.set_definition("Name", "pns_threshold_test")
    seq.set_definition("Gradient_mT_per_m", gradient_mT_per_m)
    seq.set_definition("Tau_us", tau_us)
    seq.set_definition("FlatTime_us", tau_us if flat_time_us is None else flat_time_us)
    seq.set_definition("Bipolar", bipolar)
    seq.set_definition("Axis", axis if isinstance(axis, str) else list(axis))
    if cue_delay_s is not None:
        seq.set_definition("CueDelay_s", cue_delay_s)
        seq.set_definition("CueTriggerChannel", cue_trigger_channel)

    return seq


def plot_pns_sequence(
    seq,
    gradient_mT_per_m=None,
    tau_us=None,
    flat_time_us=PLATEAU_DURATION_US,
    max_grad_mT_per_m=None,
    max_slew_T_per_m_per_s=None,
):
    """Plot the gradient waveform and slew rate of a built sequence,
    reproducing the two-panel figure from the reference MATLAB script
    (gradient in mT/m on top, slew rate in T/m/s below, with a dashed
    vertical line at every block boundary and a title summarizing the
    test-point parameters).

    Returns the matplotlib Figure.
    """
    try:
        import numpy as np
        import matplotlib.pyplot as plt
        from pypulseq.convert import convert
    except ImportError as error:
        raise PulseqExportError(
            "matplotlib and numpy are required for plot_pns_sequence "
            "(pip install matplotlib numpy)."
        ) from error

    wave_data, *_ = seq.waveforms_and_times()

    channel_labels = ("Gx", "Gy", "Gz")
    colors = ("tab:blue", "tab:orange", "tab:green")

    fig, (ax_grad, ax_slew) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)

    block_boundary_times_ms = set()

    for ch_idx, wf in enumerate(wave_data):
        if wf is None or wf.size == 0:
            continue

        times_s = wf[0]
        grad_hz_per_m = wf[1]
        grad_mT_per_m = convert(from_value=grad_hz_per_m, from_unit="Hz/m", to_unit="mT/m")

        ax_grad.plot(
            times_s * 1e3, grad_mT_per_m, label=channel_labels[ch_idx],
            color=colors[ch_idx], linewidth=2,
        )

        dt_s = 1e-6
        t_interp = np.arange(times_s[0], times_s[-1], dt_s)
        g_interp = np.interp(t_interp, times_s, grad_mT_per_m)
        slew_T_per_m_per_s = np.diff(g_interp) / 1000.0 / np.diff(t_interp)

        ax_slew.plot(
            t_interp[1:] * 1e3, slew_T_per_m_per_s, label=channel_labels[ch_idx],
            color=colors[ch_idx], linewidth=2,
        )

        block_boundary_times_ms.update((times_s * 1e3).tolist())

    grad_ylim = ax_grad.get_ylim()
    slew_ylim = ax_slew.get_ylim()
    for t_ms in sorted(block_boundary_times_ms):
        ax_grad.plot([t_ms, t_ms], grad_ylim, "--k", linewidth=0.75)
        ax_slew.plot([t_ms, t_ms], slew_ylim, "--k", linewidth=0.75)
    ax_grad.set_ylim(grad_ylim)
    ax_slew.set_ylim(slew_ylim)

    ax_grad.set_ylabel("Gx [mT/m]")
    ax_grad.spines["top"].set_visible(False)
    ax_grad.spines["right"].set_visible(False)
    ax_grad.tick_params(labelsize=12)

    ax_slew.set_ylabel("Sx [T/m/s]")
    ax_slew.set_xlabel("Time [ms]")
    ax_slew.spines["top"].set_visible(False)
    ax_slew.spines["right"].set_visible(False)
    ax_slew.tick_params(labelsize=12)

    title_lines = []
    if gradient_mT_per_m is not None and tau_us is not None:
        title_lines.append(
            f"G={gradient_mT_per_m:.3f} mT/m, Trise={tau_us / 1000:.3f} ms"
            + (f", TFlatTop={flat_time_us / 1000:.3f} ms" if flat_time_us is not None else "")
        )
    if max_grad_mT_per_m is not None and max_slew_T_per_m_per_s is not None:
        title_lines.append(
            f"maxG={max_grad_mT_per_m:.3f} mT/m, maxSR={max_slew_T_per_m_per_s:.3f} T/m/s"
        )
    if title_lines:
        fig.suptitle("\n".join(title_lines))

    fig.tight_layout()
    return fig


#: Name of the one and only .seq file kept in the Pulseq folder. It is
#: overwritten every time a new pulse is proposed, so the scanner side
#: always reads the same path and never has to pick among several files.
PULSEQ_FILE_NAME = "pns_pulse.seq"


def save_pns_sequence(pulseq_folder, pulse_index, gradient_mT_per_m, tau_us, axis,
                      validator=None, **kwargs):
    """Build a sequence for one test point and write it to pulseq_folder
    as the single file `PULSEQ_FILE_NAME`, replacing the previous one.

    Extra keyword arguments (flat_time_us, bipolar, inter_pulse_delay_s,
    n_repeats, ...) are forwarded to build_pns_test_sequence.

    validator : optional callable(path). The sequence is first written to a
        private scratch directory and handed to `validator`; if it raises
        (e.g. UnsafeSequenceError), NOTHING is written to pulseq_folder --
        a rejected sequence never exists as a file where it could be played.

    Once accepted, the file is copied under a temporary name next to its
    destination and moved onto the final name with os.replace(), so a
    reader never sees a half-written file and a failed export leaves the
    previous file untouched. The test-point parameters (pulse index,
    gradient, tau, axis) are stored in the file's [DEFINITIONS] section
    instead of in its name. Returns the Path that was written.
    """
    if not pulseq_folder:
        raise PulseqExportError("No pulseq folder configured")

    folder = Path(pulseq_folder)
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise PulseqExportError(f"Could not create folder {folder}: {error}") from error

    seq = build_pns_test_sequence(gradient_mT_per_m, tau_us, axis=axis, **kwargs)
    seq.set_definition("PulseIndex", pulse_index)

    out_path = folder / PULSEQ_FILE_NAME
    tmp_path = folder / f"{out_path.stem}.tmp.seq"
    try:
        with tempfile.TemporaryDirectory(prefix="pns_seq_") as scratch:
            scratch_path = Path(scratch) / PULSEQ_FILE_NAME
            seq.write(str(scratch_path))
            if validator is not None:
                validator(scratch_path)
            shutil.copyfile(scratch_path, tmp_path)
            os.replace(tmp_path, out_path)
    except OSError as error:
        raise PulseqExportError(f"Could not write {out_path}: {error}") from error
    finally:
        try:
            tmp_path.unlink()
        except OSError:
            pass

    return out_path


def remove_pns_sequence(pulseq_folder):
    """Delete the current .seq file, if any (used when a pulse is
    withdrawn so an unsafe file is never left where it could be played).
    Returns True when no such file is left, False if it could not be removed."""
    if not pulseq_folder:
        return True
    path = Path(pulseq_folder) / PULSEQ_FILE_NAME
    try:
        path.unlink()
    except FileNotFoundError:
        pass
    except OSError:
        return not path.exists()
    return True
