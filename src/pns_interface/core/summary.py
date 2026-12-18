"""Builds and saves a plain-text summary of a PNS acquisition."""

from datetime import datetime
from pathlib import Path


def format_shift_mm(shift_mm):
    """Shift as written in file names and summaries: 20.0 -> '20', 2.5 -> '2.5'."""
    return f"{float(shift_mm):g}"


def _format_std(std):
    return f"{std:.2f}" if std is not None else "n/a"


def build_history_section(history_records):
    """Build a section listing historical PNS pulses.

    Data are organized hierarchically by:
        gradient axis -> tau -> individual pulses
    """
    lines = []
    lines.append("")
    lines.append("=== All-time data: all subjects, all axes, all rise times ===")

    if not history_records:
        lines.append("No historical data recorded yet.")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Group records by gradient axis, then by tau
    # ------------------------------------------------------------------

    by_axis = {}

    for record in history_records:
        axis = record["gradient_axis"]
        if isinstance(axis, (list, tuple)):
            axis_key = tuple(axis)
        else:
            axis_key = axis

        by_axis.setdefault(axis_key, {})
        by_axis[axis_key].setdefault(record["tau_us"], [])
        by_axis[axis_key][record["tau_us"]].append(record)

    # ------------------------------------------------------------------
    # Display
    # ------------------------------------------------------------------

    for axis in sorted(by_axis, key=str):

        # Convert tuple/list to readable format
        if isinstance(axis, tuple):
            axis_label = "[" + ", ".join(str(x) for x in axis) + "]"
        else:
            axis_label = str(axis)

        lines.append("")
        lines.append(f"=== Gradient axis: {axis_label} ===")

        by_tau = by_axis[axis]
        
        lines.append("")
        lines.append("Overview by rise time (tau):")
        lines.append(
            f"{'Tau (us)':>10}  "
            f"{'Pulses':>8}  "
            f"{'Stimulated':>11}  "
            f"{'Not stimulated':>15}"
        )

        for tau in sorted(by_tau):
            records = by_tau[tau]

            n_stim = sum(1 for r in records if r["stimulated"])

            lines.append(
                f"{tau:>10.0f}  "
                f"{len(records):>8}  "
                f"{n_stim:>11}  "
                f"{len(records) - n_stim:>15}"
            )

        # --------------------------------------------------------------
        # Full history for this axis, grouped by tau
        # --------------------------------------------------------------

        lines.append("")
        lines.append("Full pulse history:")

        for tau in sorted(by_tau):

            records = sorted(by_tau[tau], key=lambda r: r["timestamp"])

            lines.append("")
            lines.append(f"--- Tau = {tau:.0f} us ---")

            lines.append(
                f"{'Timestamp':>19}  "
                f"{'Subject':>12}  "
                f"{'Gradient (mT/m)':>16}  "
                f"{'Stimulation':>12}"
            )

            for record in records:
                lines.append(
                    f"{record['timestamp']:>19}  "
                    f"{record['subject_id']:>12}  "
                    f"{record['gradient_mT_m']:>16.1f}  "
                    f"{('Yes' if record['stimulated'] else 'No'):>12}"
                )
    return "\n".join(lines)


def build_summary_text(subject_id, tau_us, gradient_axis, max_pulses, precision_percent, controller,
                        history_records=None, shift_mm=None):
    lines = []
    lines.append("=== PNS Experiment Summary ===")
    lines.append(f"Date: {datetime.now():%Y-%m-%d %H:%M:%S}")
    lines.append(f"Subject: {subject_id or 'N/A'}")
    lines.append(f"Gradient axis: {gradient_axis} [X Y Z]")
    lines.append(f"Tau (rise time): {tau_us} us")
    if shift_mm is not None:
        lines.append(f"Shift: {format_shift_mm(shift_mm)} mm")
    lines.append(f"Max pulses: {max_pulses}")
    lines.append(f"Target precision: {precision_percent} %")
    lines.append("")
    lines.append(f"Pulses completed: {controller.current_pulse}")
    # With only "No" (or only "Yes") responses the fit has no maximum: the
    # value it returns is the middle of the tested range, not a threshold.
    undetermined = controller.undetermined_threshold_reason() is not None
    lines.append(f"Final estimated threshold: {controller.threshold_text()}")
    lines.append(
        f"Threshold estimate SD (bootstrap): "
        f"{'n/a' if undetermined else _format_std(controller.current_threshold_std)} mT/m"
    )
    lines.append(f"Final estimated slope: {'n/a' if undetermined else f'{controller.model.slope:.2f}'}")
    lines.append(f"Convergence reached: {'Yes' if controller.converged else 'No'}")
    lines.append("")
    lines.append("Pulse-by-pulse detail (this session):")
    lines.append(
        f"{'#':>3}  {'Gradient (mT/m)':>16}  {'Tau (us)':>10}  "
        f"{'Stimulation':>12}  {'Est. threshold':>14}  {'Threshold SD':>13}"
    )

    rows = zip(
        controller.gradient_values,
        controller.tau_values,
        controller.stimulated,
        controller.threshold_estimates,
        controller.threshold_std_estimates,
    )

    for i, (gradient, tau, stim, threshold, std) in enumerate(rows, start=1):
        # running estimate after pulse i: undetermined until both responses were seen
        known = controller.undetermined_threshold_reason(
            controller.gradient_values[:i], controller.stimulated[:i]) is None
        lines.append(
            f"{i:>3}  {gradient:>16.1f}  {tau:>10.0f}  "
            f"{('Yes' if stim else 'No'):>12}  "
            f"{(f'{threshold:.2f}' if known else 'undetermined'):>14}  "
            f"{(_format_std(std) if known else 'n/a'):>13}"
        )
    if undetermined:
        lines.append("")
        lines.append("Note: the threshold is UNDETERMINED -- only one kind of response was "
                     "recorded, so no threshold can be estimated from this acquisition.")

    if history_records is not None:
        lines.append(build_history_section(history_records))

    return "\n".join(lines)


def save_summary(path, subject_id, tau_us, gradient_axis, max_pulses, precision_percent, controller,
                  history_records=None, shift_mm=None):
    text = build_summary_text(
        subject_id, tau_us, gradient_axis, max_pulses, precision_percent, controller,
        history_records=history_records, shift_mm=shift_mm,
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return text