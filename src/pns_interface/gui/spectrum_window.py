"""Second window: spectral decomposition of the test waveform and the
spectral-power limits (forbidden bands) that must not be exceeded.

One plot per physical channel (X, Y, Z):
  * red blocks   = forbidden bands; the block starts at the maximum allowed
                   amplitude of that band for this channel, so anything
                   reaching into it is a violation (lighter red = the
                   safety margin added around each band);
  * stems        = spectral lines of the waveform (fundamental f0 and its
                   odd harmonics), blue if allowed, red if above the limit;
  * thick black stem + label = the frequency and amplitude that made the full
                   validator (the same check as the .seq safeguard) reject or
                   warn about the pulse. It can sit between two lines: the
                   validator also measures the width of each line over the
                   band widened by its margin.

The data is the current proposed pulse: measured on its .seq file when one
exists, otherwise computed from (tau, G, axis). When a pulse is REJECTED (no
.seq file is created for it) the window keeps showing it, with the reason.  The window follows the main
window (tau, axis, proposed gradient, harmonic blocking) by polling.
"""

import tkinter as tk
from tkinter import ttk
from pathlib import Path

from ..core.hardware import FORBIDDEN_BANDS, BAND_MARGIN_HZ, max_gradient_for_tau
from ..core.seq_validator import CHANNELS
from ..core.spectrum import (
    spectrum_from_params, spectrum_from_seq, DISPLAY_F_MAX_HZ,
    convert_amplitude, axis_label, validate_for_display,
)
from .plots import CanvasPlot

POLL_MS = 250
OK_COLOR = "#1f5fbf"
BAD_COLOR = "#d32f2f"
BAND_COLOR = "#ef9a9a"
MARGIN_COLOR = "#fde3e3"
OK_GREEN = "#2e7d32"
WARN_COLOR = "#b26a00"
MAX_DETAIL_LINES = 4


class SpectrumWindow(tk.Toplevel):

    def __init__(self, main_window):
        super().__init__(main_window)
        self.main = main_window
        self.title("Gradient spectrum vs forbidden bands")
        self.geometry("980x800")
        self.minsize(700, 560)

        self._last_key = None
        self._poll_job = None

        # --- controls ---------------------------------------------------
        bar = ttk.Frame(self)
        bar.pack(fill="x", padx=8, pady=(8, 2))
        self.follow_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(bar, text="Follow proposed pulse", variable=self.follow_var,
                        command=self._refresh).pack(side="left")
        ttk.Label(bar, text="   Manual G (mT/m):").pack(side="left")
        self.manual_g_var = tk.DoubleVar(value=0.0)
        self.manual_spin = ttk.Spinbox(bar, from_=0, to=300, increment=5, width=7,
                                       textvariable=self.manual_g_var, command=self._refresh)
        self.manual_spin.pack(side="left", padx=4)
        self.manual_spin.bind("<Return>", lambda e: self._refresh())
        self.manual_spin.bind("<FocusOut>", lambda e: self._refresh())

        # Display units: amplitude / power, linear / dB.
        self.quantity_var = tk.StringVar(value="amplitude")
        self.scale_var = tk.StringVar(value="linear")
        ttk.Separator(bar, orient="vertical").pack(side="left", fill="y", padx=8)
        for text, value in (("Amplitude", "amplitude"), ("Power", "power")):
            ttk.Radiobutton(bar, text=text, value=value, variable=self.quantity_var,
                            command=self._refresh).pack(side="left", padx=2)
        ttk.Separator(bar, orient="vertical").pack(side="left", fill="y", padx=8)
        for text, value in (("Linear", "linear"), ("dB", "dB")):
            ttk.Radiobutton(bar, text=text, value=value, variable=self.scale_var,
                            command=self._refresh).pack(side="left", padx=2)

        self.info_var = tk.StringVar()
        ttk.Label(self, textvariable=self.info_var, justify="left").pack(fill="x", padx=10, pady=2)
        self.verdict_var = tk.StringVar()
        self.verdict_label = tk.Label(self, textvariable=self.verdict_var, anchor="w",
                                      justify="left", wraplength=940,
                                      font=("TkDefaultFont", 10, "bold"))
        self.verdict_label.pack(fill="x", padx=10, pady=(0, 4))

        # --- one plot per channel ---------------------------------------
        self.plots = []
        for name in ("X", "Y", "Z"):
            plot = CanvasPlot(self, x_label="Frequency (Hz)" if name == "Z" else "",
                              y_label=f"{name} (mT/m)",
                              x_range=(0, DISPLAY_F_MAX_HZ), y_range=(0, 100), height=200)
            plot.pack(fill="both", expand=True, padx=8, pady=2)
            self.plots.append(plot)

        legend = ttk.Label(
            self, justify="left", wraplength=920,
            text=("Red block: forbidden band, starts at the max allowed amplitude "
                  f"(light red: +/-{BAND_MARGIN_HZ:g} Hz margin).   "
                  "Blue stem: spectral line within the limit.   Red stem: line above the limit.   "
                  "Thick black stem + label: frequency and amplitude that triggered the verdict "
                  "(full validator; may sit between two lines).   "
                  "Power = amplitude^2 / 2; limits are converted the same way.  "
                  "The verdict above is always given in mT/m."))
        legend.pack(fill="x", padx=10, pady=(2, 8))

        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self._refresh()
        self._poll()

    # ------------------------------------------------------------------
    def _on_close(self):
        if self._poll_job is not None:
            self.after_cancel(self._poll_job)
            self._poll_job = None
        self.destroy()

    def _poll(self):
        self._refresh()
        self._poll_job = self.after(POLL_MS, self._poll)

    # ------------------------------------------------------------------
    def _read_state(self):
        """(tau, axis, gradient, seq_path, label, rejected) from the main window.
        `rejected` is True when the pulse shown was rejected (no file exists)."""
        main = self.main
        try:
            tau = float(main.tau_var.get())
        except (tk.TclError, ValueError):
            return None
        axis = main._current_axis()
        controller = main.controller
        seq_path = None
        rejected = False
        if self.follow_var.get():
            gradient = controller.current_gradient
            path = controller.current_pulse_seq_path
            rejection = controller.last_rejection
            if gradient is not None and path and Path(path).exists():
                seq_path = str(path)
            if gradient is None and rejection is not None:
                # Keep showing the withdrawn pulse so the reason is visible.
                tau, axis, gradient = rejection["tau_us"], rejection["axis"], rejection["gradient"]
                label = "REJECTED pulse - no .seq file was created"
                rejected = True
            elif gradient is None:
                gradient = max_gradient_for_tau(tau, axis)
                label = "no pulse proposed yet: worst case = max gradient deliverable at this tau"
            else:
                label = "proposed pulse"
        else:
            try:
                gradient = float(self.manual_g_var.get())
            except (tk.TclError, ValueError):
                return None
            label = "manual gradient"
        return tau, axis, gradient, seq_path, label, rejected

    def _refresh(self):
        state = self._read_state()
        if state is None:
            return
        tau, axis, gradient, seq_path, label, rejected = state
        mtime = Path(seq_path).stat().st_mtime if seq_path else None
        key = (tau, tuple(axis) if axis else None, round(gradient, 6), seq_path, mtime,
               rejected, self.main.block_harmonics_var.get(),
               self.quantity_var.get(), self.scale_var.get())
        if key == self._last_key:
            return
        self._last_key = key

        if tau <= 0:
            self.info_var.set("Tau must be > 0.")
            return
        if seq_path:
            result = spectrum_from_seq(seq_path)
            source = f"measured on {Path(seq_path).name}"
        else:
            result = spectrum_from_params(tau, gradient, axis)
            source = "computed from parameters"
        self._draw(result, tau, gradient, label, source,
                   seq_path, axis, rejected)

    # ------------------------------------------------------------------
    @staticmethod
    def _describe_origin(violation, f0_hz):
        """Which harmonic a violation comes from (it can be the edge of a line
        rather than the line itself)."""
        if not f0_hz or violation.freq_hz <= 0:
            return ""
        order = max(1, round(violation.freq_hz / f0_hz))
        line_hz = order * f0_hz
        what = "the fundamental f0" if order == 1 else f"harmonic {order}"
        if abs(violation.freq_hz - line_hz) <= 1.0:
            return f"  <- {what} ({line_hz:.0f} Hz)"
        return (f"  <- edge of {what} ({line_hz:.0f} Hz): the line is ~1.5 % wide "
                "and reaches into the band margin")

    def _verdict(self, report, report_blocking, f0_hz, rejected):
        """(text, colour) from the FULL validator's reports."""
        if report.errors:
            return "Cannot be verified: " + "; ".join(report.errors), BAD_COLOR
        details = [f"   - {v}{self._describe_origin(v, f0_hz)}"
                   for v in report.violations[:MAX_DETAIL_LINES]]
        if len(report.violations) > MAX_DETAIL_LINES:
            details.append(f"   ... and {len(report.violations) - MAX_DETAIL_LINES} more")
        if not report_blocking.ok:
            head = ("REJECTED - pulse not delivered, no .seq file created:" if rejected
                    else "WOULD BE REJECTED (no .seq file would be created):")
            return "\n".join([head] + details), BAD_COLOR
        if not report.ok:
            head = ("WARNING - harmonic blocking is OFF, the pulse is still delivered "
                    "but exceeds a limit:")
            return "\n".join([head] + details), WARN_COLOR
        return "All spectral lines are within the allowed limits.", OK_GREEN

    def _violation_series(self, report, c_idx, conv, y_min):
        """Thick red stem + label at the frequency/amplitude that triggered
        each violation of this channel (read from the full validator)."""
        series, tops = [], []
        for v in report.violations:
            if CHANNELS.index(v.channel) != c_idx:
                continue
            y = max(conv(v.amplitude_mT_per_m), y_min)
            tops.append(y)
            series.append({"kind": "stem", "base": y_min, "color": "#000000", "width": 4,
                           "points": [(v.freq_hz, y)]})
            series.append({"kind": "text", "color": "#000000", "anchor": "s",
                           "text": f"{v.freq_hz:.0f} Hz: {v.amplitude_mT_per_m:.1f} > {v.limit_mT_per_m:g}",
                           "points": [(v.freq_hz, y)]})
        return series, tops

    def _draw(self, result, tau, gradient, label, source, seq_path, axis, rejected):
        if result.error:
            self.info_var.set(f"Spectrum unavailable: {result.error}")
            self.verdict_var.set("")
            for plot in self.plots:
                plot.clear_data()
            return

        enforced = self.main.block_harmonics_var.get()
        self.info_var.set(
            f"tau = {tau:g} us    G = {gradient:.1f} mT/m ({label})    "
            f"f0 = {result.f0_hz:.1f} Hz    [{source}]"
            + ("" if enforced else
               "\nHarmonic blocking is OFF: harmonics are shown (warning only); only the fundamental is enforced."))

        # Verdict = the full validator (same code as the .seq safeguard), not
        # just the exact multiples of f0 drawn below.
        report = validate_for_display(seq_path, tau, gradient, axis)
        report_blocking = (report if enforced else
                           validate_for_display(seq_path, tau, gradient, axis, fundamental_only=True))
        text, colour = self._verdict(report, report_blocking, result.f0_hz, rejected)
        self.verdict_var.set(text)
        self.verdict_label.configure(fg=colour)

        quantity, scale = self.quantity_var.get(), self.scale_var.get()
        conv = lambda v: convert_amplitude(v, quantity, scale)
        unit = axis_label(quantity, scale)
        for c_idx, (plot, ch) in enumerate(zip(self.plots, result.channels)):
            limits = [conv(b[2][c_idx]) for b in FORBIDDEN_BANDS]
            peak = conv(ch.peak) if ch.peak > 0 else None
            if scale == "linear":
                y_min = 0.0
            else:
                y_min = (min(limits) - 40) // 10 * 10
            viol_series, viol_tops = self._violation_series(report, c_idx, conv, y_min)
            if scale == "linear":
                y_max = max(max(limits) * 1.25, (peak or 0) * 1.1,
                            max(viol_tops, default=0) * 1.15, 1e-3)
            else:
                top = max(max(limits), peak if peak is not None else -1e9,
                          max(viol_tops, default=-1e9))
                y_max = top + 6
            fmt = lambda v: f"{v:.3g}" if scale == "linear" else f"{v:.1f}"
            series = []
            for (lo, hi, lims), lim in zip(FORBIDDEN_BANDS, limits):
                m = BAND_MARGIN_HZ
                series.append({"kind": "area", "color": MARGIN_COLOR,
                               "points": [(lo - m, lim), (hi + m, lim), (hi + m, y_max), (lo - m, y_max)]})
                series.append({"kind": "area", "color": BAND_COLOR,
                               "points": [(lo, lim), (hi, lim), (hi, y_max), (lo, y_max)]})
                series.append({"kind": "line", "color": BAD_COLOR,
                               "points": [(lo - m, lim), (hi + m, lim)]})
                series.append({"kind": "text", "color": "#7f0000", "anchor": "s",
                               "text": fmt(lim), "points": [((lo + hi) / 2, lim)]})
            ok_pts = [(l.freq_hz, max(conv(l.amplitude), y_min)) for l in ch.lines if not l.exceeds]
            bad_pts = [(l.freq_hz, max(conv(l.amplitude), y_min)) for l in ch.lines if l.exceeds]
            series.append({"kind": "stem", "base": y_min, "color": OK_COLOR, "points": ok_pts})
            series.append({"kind": "stem", "base": y_min, "color": BAD_COLOR, "points": bad_pts, "width": 3})
            series.extend(viol_series)
            title = f"{ch.channel}" + ("" if ch.active else " (inactive)")
            plot.y_label = f"{title} ({unit})"
            plot.set_data(series, x_range=(0, DISPLAY_F_MAX_HZ), y_range=(y_min, y_max))
