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
from pathlib import Path

from .hardware import MAX_GRADIENT_MT_PER_M, MAX_SLEW_T_PER_M_PER_S, PLATEAU_DURATION_US, N_LOBES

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
):
    """Build a Pulseq Sequence for one PNS test point.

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

    weights = _resolve_axis_weights(axis)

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


def _format_tau_label(tau_us):
    """Filesystem-safe label for a rise time, e.g. 350 -> 'tau350us',
    347.5 -> 'tau347p5us' (decimal point replaced since '.' is awkward
    in filenames, especially before the .seq extension)."""
    value = float(tau_us)
    value_str = str(int(value)) if value.is_integer() else f"{value:g}".replace(".", "p")
    return f"tau{value_str}us"


def _format_axis_label(axis):
    """Filesystem-safe label for an axis, e.g. 'x' -> 'axisX',
    [0, 1, 1] -> 'axisY+Z', [0, -1, 0] -> 'axisY-'."""
    if isinstance(axis, str):
        return f"axis{axis.strip().upper()}"

    try:
        components = list(axis)
    except TypeError:
        return "axisUnknown"

    parts = []
    for name, component in zip(_CHANNELS, components):
        if component > 0:
            parts.append(name.upper())
        elif component < 0:
            parts.append(f"{name.upper()}-")
    return "axis" + "+".join(parts) if parts else "axisNone"


def save_pns_sequence(pulseq_folder, pulse_index, gradient_mT_per_m, tau_us, axis, **kwargs):
    """Build a sequence for one test point and write it to pulseq_folder.

    Extra keyword arguments (flat_time_us, bipolar, inter_pulse_delay_s,
    n_repeats, ...) are forwarded to build_pns_test_sequence.

    File name: pns_pulse_<index>_tau<tau_us>us_axis<axis>.seq, e.g.
    "pns_pulse_003_tau350us_axisX.seq" or
    "pns_pulse_012_tau420us_axisY+Z.seq" for a combined [0, 1, 1] axis.
    Returns the Path that was written.
    """
    if not pulseq_folder:
        raise PulseqExportError("No pulseq folder configured")

    folder = Path(pulseq_folder)
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise PulseqExportError(f"Could not create folder {folder}: {error}") from error

    seq = build_pns_test_sequence(gradient_mT_per_m, tau_us, axis=axis, **kwargs)

    file_name = (
        f"pns_pulse_{pulse_index:03d}_"
        f"{_format_tau_label(tau_us)}_"
        f"{_format_axis_label(axis)}.seq"
    )
    file_machine = 'pns_pulseq_file'
    
    out_path = folder / file_name
    try:
        seq.write(str(out_path))
        seq.write(str(folder.parent / f"{file_machine}.seq"))
    except OSError as error:
        raise PulseqExportError(f"Could not write {out_path}: {error}") from error

    return out_path