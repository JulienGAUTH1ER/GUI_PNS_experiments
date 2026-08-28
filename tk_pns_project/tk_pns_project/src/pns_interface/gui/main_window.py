"""Main window (Tkinter). Builds the UI and drives the acquisition
controller step by step, based on the experimenter's manual input
instead of an automatic timer.
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path
from datetime import datetime

from ..config.settings import AppSettings
from ..core.acquisition import AcquisitionController
from ..core.model import sigmoid_curve, step_function
from ..core.summary import save_summary
from ..core.history import PulseHistory
from .plots import CanvasPlot, staircase_points

# Scanner hardware limits, used to shade the physically unachievable
# region on the strength-duration curve: below the saturation rise
# time the max deliverable gradient is slew-rate-limited (linear
# ramp); above it, it is capped at max_gradient. Also used to shade
# rise times that fall in an excluded mechanical resonance band and
# to block acquisition start when the current tau is one of them.
from ..core.hardware import (
    MAX_GRADIENT_MT_PER_M,
    MAX_SLEW_RATE_MT_PER_M_PER_MS,
    max_gradient_for_tau,
    is_tau_forbidden,
    forbidden_tau_ranges_with_frequencies,
)

# Rise times must land on a multiple of this value (matches the
# scanner's gradient raster time). Enforced in the UI so users cannot
# type an off-grid tau; the exporter also rounds defensively.
TAU_STEP_US = 10

# Number of consecutive threshold estimates that must stay inside the
# +/-Precision band before the convergence plot flags the run as
# stable. This is purely informational -- it never stops or gates the
# acquisition, the experimenter decides when to stop.
CONVERGENCE_STABLE_PULSES = 8


class MainWindow(tk.Tk):

    def __init__(self):
        super().__init__()

        self.title("MRI PNS Threshold Interface")
        self.geometry("1300x860")
        self.minsize(1050, 760)

        self.settings = AppSettings()
        self.controller = AcquisitionController()
        self._autosave_path = None

        # Tracks whether an acquisition is currently running, so tau
        # validity checks know whether they're allowed to touch the
        # Start button (never re-enable it mid-acquisition), and
        # whether the last-seen tau was in an excluded resonance band
        # (so the warning is logged once per transition, not on every
        # keystroke).
        self._is_running = False
        self._tau_was_forbidden = False

        # Four quadrants: Parameters (top-left), Threshold estimate
        # (top-right), Convergence (bottom-left), Strength-duration
        # (bottom-right). The Log panel is a full-width footer strip
        # below the quadrants, not a fifth quadrant.
        self._build_parameters_panel()
        self._build_threshold_panel()
        self._build_convergence_panel()
        self._build_strength_duration_panel()
        self._build_log_panel()
        self._configure_grid()

        self._refresh_threshold_plot()
        self._refresh_convergence_plot()
        self._refresh_strength_duration_plot()
        self._check_tau_validity()

    # ------------------------------------------------------------------
    # UI builders
    # ------------------------------------------------------------------
        style = ttk.Style(self)
        style.configure("Start.TButton",background="#4CAF50",foreground="black",font=("TkDefaultFont", 10, "bold"),)
        style.configure("Stop.TButton",background="#D32F2F",foreground="black",font=("TkDefaultFont", 10, "bold"),)
    
    def _configure_grid(self):
        # Same 2x2 quadrant grid as before, but the top row (which
        # holds the denser Parameters panel) gets more weight than the
        # bottom row (Convergence is just a plot) -- an even 50/50
        # split was too little room for Parameters and cropped it.
        self.rowconfigure(0, weight=3)
        self.rowconfigure(1, weight=2)
        self.rowconfigure(2, weight=0)
        self.columnconfigure(0, weight=1)
        self.columnconfigure(1, weight=1)

    def _build_parameters_panel(self):
        panel = ttk.LabelFrame(self, text="Parameters")
        panel.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)
        panel.columnconfigure(0, weight=1)

        self._build_acquisition_settings(panel)
        self._build_folder_settings(panel)
        self._build_run_controls(panel)
        self._build_response_controls(panel)

    def _snap_tau_to_step(self, *_args):
        """Keep tau_var on the TAU_STEP_US grid (matches the scanner's
        gradient raster time). Runs on every write to the variable, so
        typed values are snapped to the nearest step as soon as they
        parse, and the up/down arrows (increment=TAU_STEP_US) never
        drift off-grid either. Setting the variable inside its own
        trace re-fires this callback once with the already-snapped
        value, at which point it falls through to the normal
        save/validate path instead of looping.
        """
        try:
            raw_value = self.tau_var.get()
        except tk.TclError:
            # Spinbox can hold a temporarily invalid value while typing
            # (e.g. an empty field or a lone "-"); wait for a valid one.
            return

        snapped_value = round(raw_value / TAU_STEP_US) * TAU_STEP_US
        if snapped_value != raw_value:
            self.tau_var.set(snapped_value)
            return  # the .set() above re-triggers this same callback

        self._save_settings()
        self._check_tau_validity()

    def _build_acquisition_settings(self, parent):
        """Tau / gradient axis / max pulses / precision / subject ID,
        packed two-per-row so the section stays compact.
        """
        section = ttk.Frame(parent)
        section.pack(fill="x", padx=8, pady=(4, 2))
        section.columnconfigure(1, weight=1)
        section.columnconfigure(3, weight=1)

        row = 0
        ttk.Label(section, text="Tau (us)").grid(row=row, column=0, sticky="w")
        initial_tau = float(self.settings.get("tau", 400))
        initial_tau = round(initial_tau / TAU_STEP_US) * TAU_STEP_US
        self.tau_var = tk.DoubleVar(value=initial_tau)
        ttk.Spinbox(
            section, from_=0, to=10000, increment=TAU_STEP_US,
            textvariable=self.tau_var, width=9,
        ).grid(row=row, column=1, sticky="w", padx=(2, 12))
        self.tau_var.trace_add("write", self._snap_tau_to_step)

        ttk.Label(section, text="Max pulses").grid(row=row, column=2, sticky="w")
        self.max_pulses_var = tk.IntVar(value=int(self.settings.get("max_pulses", 40)))
        ttk.Spinbox(section, from_=1, to=1000, textvariable=self.max_pulses_var, width=9).grid(
            row=row, column=3, sticky="w", padx=(2, 0)
        )
        self.max_pulses_var.trace_add("write", lambda *_: self._save_settings())
        row += 1

        ttk.Label(section, text="Precision (%)").grid(row=row, column=0, sticky="w", pady=(2, 0))
        self.precision_var = tk.DoubleVar(value=float(self.settings.get("precision", 2)))
        ttk.Spinbox(
            section, from_=0, to=100, increment=0.05, textvariable=self.precision_var, width=9
        ).grid(row=row, column=1, sticky="w", padx=(2, 12), pady=(2, 0))
        self.precision_var.trace_add("write", lambda *_: self._save_settings())

        ttk.Label(section, text="Subject ID").grid(row=row, column=2, sticky="w", pady=(2, 0))
        self.subject_id_var = tk.StringVar(value=self.settings.get("subject_id", ""))
        ttk.Entry(section, textvariable=self.subject_id_var, width=11).grid(
            row=row, column=3, sticky="w", padx=(2, 0), pady=(2, 0)
        )
        self.subject_id_var.trace_add("write", lambda *_: self._save_settings())
        row += 1

        ttk.Label(section, text="Gradient axis").grid(row=row, column=0, sticky="w", pady=(2, 0))
        axis_frame = ttk.Frame(section)
        axis_frame.grid(row=row, column=1, columnspan=3, sticky="w", pady=(2, 0))
        self.gx_var = tk.StringVar(value=str(self.settings.get("gx", 0)))
        self.gy_var = tk.StringVar(value=str(self.settings.get("gy", 0)))
        self.gz_var = tk.StringVar(value=str(self.settings.get("gz", 0)))
        for label, var in (("Gx", self.gx_var), ("Gy", self.gy_var), ("Gz", self.gz_var)):
            ttk.Label(axis_frame, text=label).pack(side="left", padx=(0, 2))
            ttk.Entry(axis_frame, textvariable=var, width=5).pack(side="left", padx=(0, 8))
            var.trace_add("write", lambda *_: self._on_axis_changed())

    def _build_folder_settings(self, parent):
        section = ttk.Frame(parent)
        section.pack(fill="x", padx=8, pady=2)
        section.columnconfigure(1, weight=1)

        ttk.Label(section, text="Pulseq folder").grid(row=0, column=0, sticky="w")
        self.pulseq_folder_var = tk.StringVar(value=self.settings.get("pulseq_folder", ""))
        ttk.Entry(section, textvariable=self.pulseq_folder_var).grid(
            row=0, column=1, sticky="ew", padx=4
        )
        ttk.Button(section, text="Browse", command=self._select_pulseq_folder).grid(row=0, column=2)

        ttk.Label(section, text="Save folder").grid(row=1, column=0, sticky="w", pady=(2, 0))
        self.save_folder_var = tk.StringVar(value=self.settings.get("save_folder", ""))
        ttk.Entry(section, textvariable=self.save_folder_var).grid(
            row=1, column=1, sticky="ew", padx=4, pady=(2, 0)
        )
        ttk.Button(section, text="Browse", command=self._select_save_folder).grid(
            row=1, column=2, pady=(2, 0)
        )

    def _build_run_controls(self, parent):
        section = ttk.Frame(parent)
        section.pack(fill="x", padx=8, pady=2)
        buttons = ttk.Frame(section)
        buttons.pack(anchor="center")
        self.start_button = ttk.Button(buttons,text="Start",command=self.start_acquisition,style="Start.TButton",)
        self.start_button.pack(side="left", padx=3)
        self.stop_button = ttk.Button(buttons,text="Stop",command=self.stop_acquisition,state="disabled",style="Stop.TButton",)
        self.stop_button.pack(side="left", padx=3)
        
    def _build_response_controls(self, parent):
        ttk.Separator(parent, orient="horizontal").pack(fill="x", padx=8, pady=3)

        section = ttk.Frame(parent)
        section.pack(fill="x", padx=8, pady=(0, 4))

        status_row = ttk.Frame(section)
        status_row.pack(pady=1)

        self.gradient_label_var = tk.StringVar(value="Proposed gradient: -- mT/m")
        ttk.Label(
            status_row, textvariable=self.gradient_label_var, font=("TkDefaultFont", 10, "bold")
        ).pack(side="left")

        self.status_label_var = tk.StringVar(value="Click Start to begin.")
        ttk.Label(status_row, textvariable=self.status_label_var).pack(side="left", padx=(10, 0))

        buttons = ttk.Frame(section)
        buttons.pack(pady=3)

        self.stim_yes_button = ttk.Button(
            buttons, text="Stimulation felt", command=lambda: self._record_response(True),
            state="disabled",
        )
        self.stim_yes_button.grid(row=0, column=0, padx=4)

        self.stim_no_button = ttk.Button(
            buttons, text="No stimulation", command=lambda: self._record_response(False),
            state="disabled",
        )
        self.stim_no_button.grid(row=0, column=1, padx=4)

    def _build_threshold_panel(self):
        self.threshold_frame = ttk.LabelFrame(self, text="Threshold estimate")
        self.threshold_frame.grid(row=0, column=1, sticky="nsew", padx=8, pady=8)
        self.threshold_frame.rowconfigure(0, weight=1)
        self.threshold_frame.columnconfigure(0, weight=1)

        self.threshold_plot = CanvasPlot(
            self.threshold_frame, x_label="Gradient amplitude (mT/m)", y_label="Probability",
            x_range=(0, max_gradient_for_tau(self.tau_var.get())), y_range=(0, 1),
        )
        self.threshold_plot.grid(row=0, column=0, sticky="nsew")

    def _build_convergence_panel(self):
        self.convergence_frame = ttk.LabelFrame(self, text="Convergence")
        self.convergence_frame.grid(row=1, column=0, sticky="nsew", padx=8, pady=8)
        self.convergence_frame.rowconfigure(0, weight=1)
        self.convergence_frame.columnconfigure(0, weight=1)

        self.convergence_plot = CanvasPlot(
            self.convergence_frame, x_label="Pulse number", y_label="Threshold estimate (mT/m)",
            x_range=(0, self.max_pulses_var.get()), y_range=(0, max_gradient_for_tau(self.tau_var.get())),
        )
        self.convergence_plot.grid(row=0, column=0, sticky="nsew")

    def _build_strength_duration_panel(self):
        sd_frame = ttk.LabelFrame(self, text="Strength-duration curve")
        sd_frame.grid(row=1, column=1, sticky="nsew", padx=8, pady=8)
        sd_frame.rowconfigure(0, weight=1)
        sd_frame.columnconfigure(0, weight=1)

        self.strength_duration_plot = CanvasPlot(
            sd_frame, x_label="Rise time tau (us)", y_label="Gradient amplitude (mT/m)",
            x_range=(0, 1000), y_range=(0, MAX_GRADIENT_MT_PER_M),
        )
        self.strength_duration_plot.grid(row=0, column=0, sticky="nsew")

    def _build_log_panel(self):
        """Scrollable log below everything, for auxiliary info (autosave
        paths, write failures, Pulseq export status...) that would
        otherwise just overwrite a single label and be lost.
        """
        panel = ttk.LabelFrame(self, text="Log")
        panel.grid(row=2, column=0, columnspan=2, sticky="nsew", padx=8, pady=(0, 8))

        text_frame = ttk.Frame(panel)
        text_frame.pack(fill="both", expand=True, padx=4, pady=4)

        self.log_text = tk.Text(
            text_frame, height=4, wrap="word", state="disabled",
            font=("TkDefaultFont", 9), relief="flat", background="#f5f5f5",
        )
        self.log_text.pack(side="left", fill="both", expand=True)

        scrollbar = ttk.Scrollbar(text_frame, orient="vertical", command=self.log_text.yview)
        scrollbar.pack(side="right", fill="y")
        self.log_text.configure(yscrollcommand=scrollbar.set)

        self.log_text.tag_configure("error", foreground="#b00020")
        self.log_text.tag_configure("success", foreground="#1a7f37")
        self.log_text.tag_configure("info", foreground="#333333")

    def _log(self, message, level="info"):
        """Append a timestamped line to the log panel. `level` is
        "info", "success" or "error" and controls the text color.
        """
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.log_text.configure(state="normal")
        self.log_text.insert("end", f"[{timestamp}] {message}\n", level)
        self.log_text.configure(state="disabled")
        self.log_text.see("end")

    # ------------------------------------------------------------------
    # Mechanical resonance exclusion (tau validity)
    # ------------------------------------------------------------------

    def _forbidden_frequency_for_tau(self, tau_us):
        """Return the (frequency_hz, tolerance_hz) entry whose excluded
        band contains tau_us, or None if tau_us is not in any band."""
        for (freq_hz, tol_hz), (lo, hi) in forbidden_tau_ranges_with_frequencies():
            if lo <= tau_us <= hi:
                return freq_hz, tol_hz
        return None

    def _check_tau_validity(self):
        """Called on init and whenever tau changes. Logs a warning the
        moment tau enters an excluded resonance band, and keeps the
        Start button disabled while it stays there -- but never
        touches the Start button while an acquisition is running.
        """
        try:
            tau_us = self.tau_var.get()
        except tk.TclError:
            # Spinbox can hold a temporarily invalid value while typing
            return

        forbidden = is_tau_forbidden(tau_us)

        if forbidden and not self._tau_was_forbidden:
            match = self._forbidden_frequency_for_tau(tau_us)
            if match is not None:
                freq_hz, tol_hz = match
                self._log(
                    f"Tau = {tau_us:g} us falls in the excluded mechanical resonance "
                    f"band around {freq_hz:g} Hz (\u00b1{tol_hz:g} Hz). "
                    "Choose a different rise time.",
                    level="error",
                )
            else:
                self._log(
                    f"Tau = {tau_us:g} us falls in an excluded mechanical resonance band.",
                    level="error",
                )

        self._tau_was_forbidden = forbidden

        if not self._is_running:
            self.start_button.configure(state="disabled" if forbidden else "normal")

    # ------------------------------------------------------------------
    # Acquisition flow
    # ------------------------------------------------------------------

    def start_acquisition(self):
        tau_us = self.tau_var.get()
        if is_tau_forbidden(tau_us):
            # Authoritative safety check -- the Start button should
            # already be disabled in this case, but never rely on UI
            # state alone to prevent an unsafe acquisition.
            match = self._forbidden_frequency_for_tau(tau_us)
            if match is not None:
                freq_hz, tol_hz = match
                self._log(
                    f"Cannot start: tau = {tau_us:g} us is within the excluded "
                    f"resonance band around {freq_hz:g} Hz (\u00b1{tol_hz:g} Hz).",
                    level="error",
                )
            else:
                self._log(
                    f"Cannot start: tau = {tau_us:g} us is within an excluded "
                    "resonance band.",
                    level="error",
                )
            return

        gradient_axis = [float(self.gx_var.get()), float(self.gy_var.get()), float(self.gz_var.get())]
        self.controller.start(
            max_pulses=self.max_pulses_var.get(),
            precision_percent=self.precision_var.get(),
            tau_us=self.tau_var.get(),
            gradient_axis=gradient_axis,
            pulseq_folder=self._pulseq_subject_folder(),
        )
        self._log(
            f"Acquisition started -- subject {self.subject_id_var.get() or 'N/A'}, "
            f"tau {self.tau_var.get()} us, axis {gradient_axis}"
        )

        self.threshold_plot.clear_data()
        self.convergence_plot.clear_data()
        self.threshold_frame.configure(text="Threshold estimate")
        self.convergence_frame.configure(text="Convergence")

        self._setup_autosave_path()

        self._is_running = True
        self.stop_button.configure(state="normal")
        self.start_button.configure(state="disabled")

        self._propose_next_pulse()

    def _subject_folder(self):
        base = self.save_folder_var.get() or str(Path.home())
        subject = self.subject_id_var.get() or "subject"
        return Path(base) / f"subject_{subject}"

    def _pulseq_subject_folder(self):
        """Same one-folder-per-patient layout as _subject_folder(), but
        rooted at the Pulseq folder instead of the save folder, so
        .seq files land in pulseq_folder/subject_<id>/ instead of all
        being dumped together regardless of who they belong to.
        Returns None if no Pulseq folder is configured, matching the
        "pulseq export disabled" behaviour used elsewhere.
        """
        base = self.pulseq_folder_var.get()
        if not base:
            return None
        subject = self.subject_id_var.get() or "subject"
        return str(Path(base) / f"subject_{subject}")

    def _setup_autosave_path(self):
        """Pick a file to auto-save the summary to after every pulse, so
        progress is never lost even if the acquisition is interrupted.
        """
        folder = self._subject_folder()
        subject = self.subject_id_var.get() or "subject"
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        tau_us = self.tau_var.get()
        axis = [float(self.gx_var.get()), float(self.gy_var.get()), float(self.gz_var.get())]

        self._autosave_path = Path(folder) / f"subject_{subject}_risetime_{tau_us}_axis_{axis}_{timestamp}.txt"
        self._log(f"Auto-saving to: {self._autosave_path}")

    def _autosave_summary(self):
        if self._autosave_path is None:
            return
        try:
            save_summary(
                self._autosave_path,
                subject_id=self.subject_id_var.get(),
                tau_us=self.tau_var.get(),
                gradient_axis=[float(self.gx_var.get()), float(self.gy_var.get()), float(self.gz_var.get())],
                max_pulses=self.max_pulses_var.get(),
                precision_percent=self.precision_var.get(),
                controller=self.controller,
                history_records=None, #Use 'self._load_history()' if you want the complete recap on each file
            )
        except OSError as error:
            self._log(f"Auto-save failed: {error}", level="error")

    def stop_acquisition(self):
        self._is_running = False
        self.stop_button.configure(state="disabled")
        self.stim_yes_button.configure(state="disabled")
        self.stim_no_button.configure(state="disabled")
        # Re-evaluates tau validity now that we're no longer running,
        # so Start comes back disabled if tau is (still) forbidden.
        self._check_tau_validity()
        threshold = self.controller.model.threshold
        if threshold is not None:
            message = f"Acquisition stopped by user. Estimated threshold: {threshold:.2f} mT/m"
        else:
            message = "Acquisition stopped by user."
        self.status_label_var.set(message)
        self._log(message)

    def _propose_next_pulse(self):
        if self.controller.is_finished():
            self._finish_acquisition()
            return

        gradient = self.controller.propose_next_gradient()
        self.gradient_label_var.set(f"Proposed gradient: {gradient:.1f} mT/m")

        self.status_label_var.set(
            f"Pulse {self.controller.current_pulse + 1} / {self.controller.max_pulses} ")
        if self.controller.current_pulse_seq_path is not None:
            self._log(f"Sequence file: {self.controller.current_pulse_seq_path}")
        elif self.controller.last_pulseq_error is not None:
            self._log(f"Pulseq export failed: {self.controller.last_pulseq_error}", level="error")

        self.stim_yes_button.configure(state="normal")
        self.stim_no_button.configure(state="normal")

    def _record_response(self, stimulated):
        self.controller.record_response(stimulated, tau_us=self.tau_var.get())

        self._append_to_history(
            gradient=self.controller.gradient_values[-1],
            stimulated=self.controller.stimulated[-1],
        )

        self._refresh_threshold_plot()
        self._refresh_convergence_plot()
        self._refresh_strength_duration_plot()
        self._autosave_summary()

        self._propose_next_pulse()

    def _history_path(self):
        folder = self.save_folder_var.get() or str(Path.home())
        return Path(folder) / "pns_history.csv"

    def _append_to_history(self, gradient, stimulated):
        try:
            history = PulseHistory(self._history_path())
            history.append(
                subject_id=self.subject_id_var.get(),
                tau_us=self.tau_var.get(),
                gradient_axis=[float(self.gx_var.get()), float(self.gy_var.get()), float(self.gz_var.get())],
                gradient=gradient,
                stimulated=stimulated,
            )
        except OSError as error:
            self._log(f"History write failed: {error}", level="error")

    def _load_history(self):
        try:
            gradient_axis = [float(self.gx_var.get()), float(self.gy_var.get()), float(self.gz_var.get())]
            return PulseHistory(self._history_path()).load_for_subject_and_axis(
                self.subject_id_var.get(), gradient_axis
            )
        except (OSError, tk.TclError):
            return []

    def _finish_acquisition(self):
        self._is_running = False
        self.stim_yes_button.configure(state="disabled")
        self.stim_no_button.configure(state="disabled")
        self.stop_button.configure(state="disabled")
        # Re-evaluates tau validity now that we're no longer running,
        # so Start comes back disabled if tau is (still) forbidden.
        self._check_tau_validity()
        self.gradient_label_var.set("Proposed gradient: -- mT/m")
        message = (
            f"Maximum number of pulses reached. "
            f"Estimated threshold: {self.controller.model.threshold:.2f} mT/m")
        self.status_label_var.set(message)
        self._log(message)
        
    # ------------------------------------------------------------------
    # Plot refresh
    # ------------------------------------------------------------------

    def _refresh_threshold_plot(self):
        model = self.controller.model
        gradients = self.controller.acq_gradient_values
        stimulated = self.controller.acq_stimulated
        n_points = len(gradients)
        curve = []
        if ( n_points >= 3 and model.threshold is not None and model.slope is not None):
            curve = sigmoid_curve(model.threshold,self.tau_var.get(),model.slope)

        stim_points = [(g, 1.0) for g, s in zip(gradients, stimulated) if s]
        no_stim_points = [(g, 0.0) for g, s in zip(gradients, stimulated) if not s]
        y0, y1 = self.threshold_plot.y_range
        threshold_line = []
        if (n_points >= 3 and model.threshold is not None):
            threshold_line = [(model.threshold, y0), (model.threshold, y1)]
        max_gradient = max_gradient_for_tau(self.tau_var.get())
        x_max = max_gradient * 1.2
        unreachable_zone = [(max_gradient, y0),(x_max, y0),(x_max, y1),(max_gradient, y1),]
        step_x, step_y = step_function(gradients,stimulated,max_gradient)
        step_points = staircase_points(step_x,step_y) if step_x else []
        series = [
            {"points": unreachable_zone,
            "kind": "area",
            "color": "#e5e5e5"},
            {"points": stim_points,
            "kind": "points",
            "color": "red"},
            {"points": no_stim_points,
            "kind": "points",
            "color": "green"},]
        if curve:
            series.append({"points": curve,"kind": "line","color": "blue"})
        if threshold_line:
            series.append({"points": threshold_line,"kind": "line","color": "#ff8c00"})
        if step_points:
            series.append({"points": step_points,"kind": "line","color": "black"})
        self.threshold_plot.set_data(series,x_range=(0, x_max))
        
    def _refresh_convergence_plot(self):
        estimates = self.controller.threshold_estimates
        stds = self.controller.threshold_std_estimates

        points = [(i + 1, value) for i, value in enumerate(estimates)]

        upper_points = [
            (i + 1, value + std)
            for i, (value, std) in enumerate(zip(estimates, stds))
            if std is not None
        ]
        lower_points = [
            (i + 1, value - std)
            for i, (value, std) in enumerate(zip(estimates, stds))
            if std is not None
        ]

        x_max = len(estimates) if estimates else self.max_pulses_var.get()
        y_max = max_gradient_for_tau(self.tau_var.get()) * 1.2

        series = [
            {"points": upper_points, "kind": "line", "color": "#ffb3b3"},
            {"points": lower_points, "kind": "line", "color": "#ffb3b3"},
            {"points": points, "kind": "line", "color": "red"},
        ]

        if estimates:
            precision_percent = self.precision_var.get()
            precision_fraction = precision_percent / 100.0
            last_estimate = estimates[-1]
            precision_high = last_estimate * (1 + precision_fraction)
            precision_low = last_estimate * (1 - precision_fraction)

            y_max = last_estimate * 1.3

            series.append({
                "points": [
                    (0, precision_low), (x_max, precision_low),
                    (x_max, precision_high), (0, precision_high),
                ],
                "kind": "area",
                "color": "#f4c489",
                "stipple": "gray12",
            })
            series.append({
                "points": [(0, precision_high), (x_max, precision_high)],
                "kind": "line",
                "color": "#f4c489",
            })
            series.append({
                "points": [(0, precision_low), (x_max, precision_low)],
                "kind": "line",
                "color": "#f4c489",
            })
            series.append({
                "points": [(x_max, precision_high)],
                "kind": "text",
                "text": f"\u00b1{precision_percent:.1f}%",
                "color": "#f4c489",
                "anchor": "se",
            })

            # La bande de précision peut dépasser le y_max actuel : on l'étend si besoin
            y_max = max(y_max, precision_high * 1.05)

            # Stability flag: last N estimates all within the current
            # +/-Precision band. Purely informational -- never stops
            # or gates the acquisition.
            if len(estimates) > 10 and len(estimates) >= CONVERGENCE_STABLE_PULSES:
                recent = estimates[-CONVERGENCE_STABLE_PULSES:]
                is_stable = all(precision_low <= v <= precision_high for v in recent)
                if is_stable:
                    series.append({
                        "points": [(x_max / 2, y_max * 0.92)],
                        "kind": "text",
                        "text": (
                            f"Converged \u2014 stable within \u00b1{precision_percent:.1f}% "
                            f"over last {CONVERGENCE_STABLE_PULSES} pulses"
                        ),
                        "color": "#1a7f37",
                        "anchor": "n",
                    })
        self.convergence_plot.set_data(series, x_range=(0, x_max), y_range=(0, y_max))
        if estimates:
            self.threshold_frame.configure(
                text=f"Threshold estimate \u2014 {estimates[-1]:.2f} mT/m (n={len(estimates)})"
            )
            current_std = self.controller.current_threshold_std
            if current_std is not None:
                self.convergence_frame.configure(
                    text=f"Convergence \u2014 SD: \u00b1{current_std:.2f} mT/m"
                )
            else:
                self.convergence_frame.configure(
                    text=f"Convergence \u2014 SD: needs more pulses (n={len(estimates)})"
                )
        else:
            self.threshold_frame.configure(text="Threshold estimate")
            self.convergence_frame.configure(text="Convergence")
        
    def _saturation_zone_points(self, x_max_us, y_max):
        """Region below the slew-rate / gradient limit."""
        rise_time_sat_us = (MAX_GRADIENT_MT_PER_M/ MAX_SLEW_RATE_MT_PER_M_PER_MS) * 1000
        rise_time_sat_us = min(rise_time_sat_us, x_max_us)
        return [(0, 0),(rise_time_sat_us, MAX_GRADIENT_MT_PER_M),(x_max_us, MAX_GRADIENT_MT_PER_M),(x_max_us, 0),]

    def _forbidden_zones_in_view(self, x_max_us):
        """Excluded mechanical resonance tau bands, clipped to the
        currently visible x range. Returns a list of
        (freq_hz, tau_lo, tau_hi) tuples."""
        zones = []
        for (freq_hz, _tol_hz), (lo, hi) in forbidden_tau_ranges_with_frequencies():
            lo_clamped = max(0.0, lo)
            hi_clamped = min(x_max_us, hi)
            if hi_clamped <= lo_clamped:
                continue
            zones.append((freq_hz, lo_clamped, hi_clamped))
        return zones

    def _refresh_strength_duration_plot(self):
        history = self._load_history()

        stim_points = [(r["tau_us"], r["gradient_mT_m"]) for r in history if r["stimulated"]]
        no_stim_points = [(r["tau_us"], r["gradient_mT_m"]) for r in history if not r["stimulated"]]

        all_taus = [r["tau_us"] for r in history]
        x_max = max(1000, (max(all_taus) if all_taus else 0) + 100)
        y_max = MAX_GRADIENT_MT_PER_M * 1.2

        saturation_zone = self._saturation_zone_points(x_max, y_max)

        series = [
            {"points": saturation_zone, "kind": "area", "color": "#e5e5e5"},
        ]

        for freq_hz, tau_lo, tau_hi in self._forbidden_zones_in_view(x_max):
            series.append({
                "points": [
                    (tau_lo, 0), (tau_hi, 0), (tau_hi, y_max), (tau_lo, y_max),
                ],
                "kind": "area",
                "color": "#e53935",
                "stipple": "gray25",
            })
            series.append({
                "points": [((tau_lo + tau_hi) / 2, y_max * 0.95)],
                "kind": "text",
                "text": f"{freq_hz:g} Hz",
                "color": "#b71c1c",
                "anchor": "n",
            })

        series.append({"points": stim_points, "kind": "points", "color": "red"})
        series.append({"points": no_stim_points, "kind": "points", "color": "green"})

        self.strength_duration_plot.set_data(
            series,
            x_range=(0, x_max),
            y_range=(0, y_max),
        )

    # ------------------------------------------------------------------
    # Folder selection / settings / summary export
    # ------------------------------------------------------------------

    def _select_pulseq_folder(self):
        folder = filedialog.askdirectory(title="Select Pulseq folder")
        if folder:
            self.pulseq_folder_var.set(folder)
            self._save_settings()

    def _select_save_folder(self):
        folder = filedialog.askdirectory(title="Select save folder")
        if folder:
            self.save_folder_var.set(folder)
            self._save_settings()

    def _save_settings(self):
        try:
            self.settings.set("tau", self.tau_var.get())
            self.settings.set("max_pulses", self.max_pulses_var.get())
            self.settings.set("precision", self.precision_var.get())
        except tk.TclError:
            # Spinbox can hold a temporarily invalid value while typing
            pass
        self.settings.set("subject_id", self.subject_id_var.get())
        self.settings.set("gx", self.gx_var.get())
        self.settings.set("gy", self.gy_var.get())
        self.settings.set("gz", self.gz_var.get())
        self.settings.set("pulseq_folder", self.pulseq_folder_var.get())
        self.settings.set("save_folder", self.save_folder_var.get())

    def _on_axis_changed(self):
        """Called whenever Gx/Gy/Gz is edited. The strength-duration plot
        is filtered to the currently selected axis, so switching axis
        effectively resets it to whatever data (if any) exists for the
        new axis -- without waiting for the next pulse to be recorded.
        """
        self._save_settings()
        self._refresh_strength_duration_plot()