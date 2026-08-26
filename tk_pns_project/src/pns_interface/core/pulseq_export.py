"""Generates and saves Pulseq (.seq) files for each PNS test pulse.

Each test point chosen by the adaptive model (a gradient amplitude and
a rise time / tau) is turned into a small Pulseq sequence: a train of
trapezoidal gradients on a single axis, matching the parameters that
were actually proposed to the experimenter.

pypulseq is imported lazily so that the rest of the application keeps
working (import, tests, GUI) even if pypulseq is not installed --
only the export feature itself will be unavailable in that case.
"""

import math
from pathlib import Path

from .hardware import MAX_GRADIENT_MT_PER_M, MAX_SLEW_T_PER_M_PER_S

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


def build_pns_test_sequence(
    gradient_mT_per_m,
    tau_us,
    axis,
    n_repeats=16,
    inter_pulse_delay_s=0.5e-3,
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
    n_repeats         : how many times the trapezoid is repeated
    inter_pulse_delay_s : delay between repeats, in seconds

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
    amplitude_hz_per_m = convert(from_value=gradient_mT_per_m, from_unit="mT/m")

    grads = [
        pp.make_trapezoid(
            channel=channel,
            amplitude=amplitude_hz_per_m * weight,
            rise_time=rise_time_s,
            fall_time=rise_time_s,
            flat_time=rise_time_s,
            system=system,
        )
        for channel, weight in weights.items()
    ]

    for _ in range(n_repeats):
        # Gradients on different channels within the same add_block()
        # call are played simultaneously, so a multi-axis direction
        # like [0, 1, 1] becomes one combined diagonal gradient.
        seq.add_block(*grads)
        if inter_pulse_delay_s > 0:
            seq.add_block(pp.make_delay(inter_pulse_delay_s))

    seq.set_definition("Name", "pns_threshold_test")
    seq.set_definition("Gradient_mT_per_m", gradient_mT_per_m)
    seq.set_definition("Tau_us", tau_us)
    seq.set_definition("Axis", axis if isinstance(axis, str) else list(axis))

    return seq


def save_pns_sequence(pulseq_folder, pulse_index, gradient_mT_per_m, tau_us, axis):
    """Build a sequence for one test point and write it to pulseq_folder.

    File name: pns_pulse_<index>.seq (index zero-padded to 3 digits).
    Returns the Path that was written.
    """
    if not pulseq_folder:
        raise PulseqExportError("No pulseq folder configured")

    folder = Path(pulseq_folder)
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise PulseqExportError(f"Could not create folder {folder}: {error}") from error

    seq = build_pns_test_sequence(gradient_mT_per_m, tau_us, axis=axis)

    out_path = folder / f"pns_pulse_{pulse_index:03d}.seq"
    try:
        seq.write(str(out_path))
    except OSError as error:
        raise PulseqExportError(f"Could not write {out_path}: {error}") from error

    return out_path