"""Main window (Tkinter). Builds the UI and drives the acquisition
controller step by step, based on the experimenter's manual input
instead of an automatic timer.
"""

import math
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path
from datetime import datetime

from ..config.settings import AppSettings
from ..core.acquisition import AcquisitionController, ManualGradientError
from ..core.auto_risetime import (
    AutoRiseTimePlanner, DEFAULT_MAX_RISE_TIMES, fit_line, format_line_equation)
from ..core.seq_validator import UnsafeSequenceError
from ..core.pulseq_export import DEFAULT_CUE_DELAY_S, MIN_CUE_DELAY_S, MAX_CUE_DELAY_S, PulseqExportError
from ..core.model import sigmoid_curve, PNSModel
from ..core.summary import format_shift_mm, save_summary
from ..core.history import PulseHistory
from .plots import CanvasPlot
from .spectrum_window import SpectrumWindow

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
    forbidden_band_for_tau,
    forbidden_tau_ranges_with_frequencies,
    forbidden_tau_zones,
)

# Rise times must land on a multiple of this value (matches the
# scanner's gradient raster time). Enforced in the UI so users cannot
# type an off-grid tau; the exporter also rounds defensively.
TAU_STEP_US = 10

# Spacing (us) of the x-axis ticks on the strength-duration curve.
SD_TICK_STEP_US = 100


class RiseTimePlot(CanvasPlot):
    """CanvasPlot whose x axis (rise time) has a tick every SD_TICK_STEP_US.
    The y axis keeps the automatic "nice" ticks. Falls back to automatic
    ticks if the x range is so wide that it would need more than 30 labels.
    """

    def _nice_ticks(self, vmin, vmax, target_count=5):
        is_x_axis = (vmin, vmax) == tuple(self.x_range)
        if is_x_axis and vmax > vmin and (vmax - vmin) / SD_TICK_STEP_US <= 30:
            first = math.ceil(vmin / SD_TICK_STEP_US - 1e-9)
            last = math.floor(vmax / SD_TICK_STEP_US + 1e-9)
            return [i * SD_TICK_STEP_US for i in range(first, last + 1)]
        return super()._nice_ticks(vmin, vmax, target_count)


# Pause after the last keystroke before a typed manual gradient is applied.
MANUAL_APPLY_DELAY_MS = 800


class MainWindow(tk.Tk):

    def __init__(self):
        super().__init__()

        self.title("MRI PNS Threshold Interface")
        self.geometry("1300x860")
        self.minsize(1050, 640)

        self.settings = AppSettings()
        self.controller = AcquisitionController()
        self._autosave_path = None
        self._acquisition_shift_mm = 0.0
        self._spectrum_window = None

        # Tracks whether an acquisition is currently running, so tau
        # validity checks know whether they're allowed to touch the
        # Start button (never re-enable it mid-acquisition).
        self._is_running = False
        # "Harmonic blocking" On/Off. ON by default: a rise time is excluded
        # when a harmonic would exceed a band limit at the maximum gradient, and
        # the manual gradient is capped at the harmonic ceiling. OFF: such rise
        # times are allowed. In both states every sequence goes through the
        # FULL spectral validation (fundamental + harmonics) before export: a
        # sequence it rejects is never created.
        # Deliberately NOT persisted in the settings file.
        self.block_harmonics_var = tk.BooleanVar(value=True)
        self.warning_var = tk.StringVar(value="")
        self._axis_log_job = None
        self._last_logged_axis = None
        # Automatic rise-time selection (see core/auto_risetime.py). The
        # planner only exists while an automatic session is running.
        self.auto_var = tk.BooleanVar(value=False)
        self._auto_planner = None
        # Manual gradient: each pulse is generated at once with the model's
        # suggestion, shown in the field; a value typed there replaces it
        # automatically (no Enter / Apply). Same safeguards as a proposed
        # gradient. Not available in auto rise-time mode.
        self.manual_var = tk.BooleanVar(value=True)
        self.manual_gradient_var = tk.StringVar(value="")
        self.manual_limit_var = tk.StringVar(value="")
        self.manual_error_var = tk.StringVar(value="")
        self._manual_apply_job = None        # pending automatic apply (after id)
        self._setting_manual_value = False   # True while the program fills the field

        # Four quadrants: Parameters (top-left), Strength-duration
        # (top-right), Convergence (bottom-left), Threshold estimate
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
        self._log_forbidden_ranges()
        self._check_tau_validity(log=True)
        self._update_auto_controls()

    # ------------------------------------------------------------------
    # UI builders
    # ------------------------------------------------------------------
        style = ttk.Style(self)
        style.configure("Start.TButton",background="#4CAF50",foreground="black",font=("TkDefaultFont", 10, "bold"),)
        # Response buttons: large and bold (default colours kept).
        style.configure("Response.TButton", font=("TkDefaultFont", 16, "bold"), padding=(24, 14))
        style.configure("Stop.TButton",background="#D32F2F",foreground="black",font=("TkDefaultFont", 10, "bold"),)
    
    def _configure_grid(self):
        # Same 2x2 quadrant grid as before, but the top row (which
        # holds the denser Parameters panel) gets more weight than the
        # bottom row (Convergence is just a plot) -- an even 50/50
        # split was too little room for Parameters and cropped it.
        # Top row (Parameters + response buttons) never shrinks below its
        # requested height: on small screens (e.g. 1280x720 maximised) only
        # the bottom plots get smaller, so the response buttons stay visible.
        self.rowconfigure(0, weight=0)
        self.rowconfigure(1, weight=1)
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

    def _on_tau_typing(self, *_args):
        """Trace on every write to tau_var (keystrokes, arrows, .set()).

        Deliberately does NOT snap or rewrite the value: snapping on each
        keystroke made it impossible to type a tau (e.g. with "0" in the
        field, typing "4" was immediately rounded back to 0). Snapping
        and logging happen on commit (_commit_tau). Here we only keep the
        Start button in sync, silently.
        """
        self._check_tau_validity()

    def _commit_tau(self, event=None, log=True):
        """Validate the typed tau: snap it to the TAU_STEP_US grid (the
        scanner's gradient raster time), save it and, if it falls in a
        forbidden band, log the forbidden (centre) frequency.

        Called when the user presses Enter, leaves the field, or uses the
        spinbox arrows. On focus-out the log is skipped if nothing changed
        since the last commit, so merely tabbing through does not repeat it.
        """
        try:
            raw_value = self.tau_var.get()
            parsed_ok = True
        except tk.TclError:
            # Empty / unparsable field: restore the last committed value.
            raw_value = self._last_committed_tau
            parsed_ok = False

        is_focus_out = event is not None and event.type == tk.EventType.FocusOut
        changed = raw_value != self._last_committed_tau

        snapped_value = max(0, int(raw_value / TAU_STEP_US + 0.5) * TAU_STEP_US)
        if snapped_value != raw_value or not parsed_ok:
            self.tau_var.set(snapped_value)
        self._last_committed_tau = snapped_value
        self._save_settings()

        self._check_tau_validity(log=log and not (is_focus_out and not changed))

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
        self._last_committed_tau = initial_tau
        self.tau_spinbox = ttk.Spinbox(
            section, from_=0, to=10000, increment=TAU_STEP_US,
            textvariable=self.tau_var, width=9, command=self._commit_tau,
        )
        self.tau_spinbox.grid(row=row, column=1, sticky="w", padx=(2, 12))
        self.tau_spinbox.bind("<Return>", self._commit_tau)
        self.tau_spinbox.bind("<KP_Enter>", self._commit_tau)
        self.tau_spinbox.bind("<FocusOut>", self._commit_tau)
        self.tau_var.trace_add("write", self._on_tau_typing)

        ttk.Label(section, text="Max pulses").grid(row=row, column=2, sticky="w")
        self.max_pulses_var = tk.IntVar(value=int(self.settings.get("max_pulses", 40)))
        self.max_pulses_spinbox = ttk.Spinbox(section, from_=1, to=1000, textvariable=self.max_pulses_var, width=9)
        self.max_pulses_spinbox.grid(row=row, column=3, sticky="w", padx=(2, 0))
        self.max_pulses_var.trace_add("write", lambda *_: self._save_settings())
        row += 1

        ttk.Label(section, text="Precision (%)").grid(row=row, column=0, sticky="w", pady=(2, 0))
        self.precision_var = tk.DoubleVar(value=float(self.settings.get("precision", 2)))
        self.precision_spinbox = ttk.Spinbox(
            section, from_=0, to=100, increment=0.05, textvariable=self.precision_var, width=9)
        self.precision_spinbox.grid(row=row, column=1, sticky="w", padx=(2, 12), pady=(2, 0))
        self.precision_var.trace_add("write", lambda *_: self._save_settings())

        ttk.Label(section, text="Subject ID").grid(row=row, column=2, sticky="w", pady=(2, 0))
        self.subject_id_var = tk.StringVar(value=self.settings.get("subject_id", ""))
        self.subject_entry = ttk.Entry(section, textvariable=self.subject_id_var, width=11)
        self.subject_entry.grid(row=row, column=3, sticky="w", padx=(2, 0), pady=(2, 0))
        self.subject_id_var.trace_add("write", lambda *_: self._save_settings())
        row += 1

        ttk.Label(section, text="Gradient axis").grid(row=row, column=0, sticky="w", pady=(2, 0))
        axis_frame = ttk.Frame(section)
        axis_frame.grid(row=row, column=1, sticky="w", pady=(2, 0))
        self.gx_var = tk.StringVar(value=str(self.settings.get("gx", 0)))
        self.gy_var = tk.StringVar(value=str(self.settings.get("gy", 0)))
        self.gz_var = tk.StringVar(value=str(self.settings.get("gz", 0)))
        self.axis_entries = []
        for label, var in (("Gx", self.gx_var), ("Gy", self.gy_var), ("Gz", self.gz_var)):
            ttk.Label(axis_frame, text=label).pack(side="left", padx=(0, 2))
            entry = ttk.Entry(axis_frame, textvariable=var, width=5)
            entry.pack(side="left", padx=(0, 8))
            self.axis_entries.append(entry)
            var.trace_add("write", lambda *_: self._on_axis_changed())

        # Position shift of the subject (e.g. table moved along z), in mm.
        # Only labels the files: it does not change the sequence.
        ttk.Label(section, text="Shift :").grid(row=row, column=2, sticky="w", pady=(2, 0))
        shift_frame = ttk.Frame(section)
        shift_frame.grid(row=row, column=3, sticky="w", padx=(2, 0), pady=(2, 0))
        self.shift_var = tk.StringVar(value=str(self.settings.get("shift_mm", "0")))
        self.shift_entry = ttk.Entry(shift_frame, textvariable=self.shift_var, width=7)
        self.shift_entry.pack(side="left")
        ttk.Label(shift_frame, text="mm").pack(side="left", padx=(2, 0))
        self.shift_var.trace_add("write", lambda *_: self._on_shift_changed())
        row += 1

        auto_frame = ttk.Frame(section)
        auto_frame.grid(row=row, column=0, columnspan=4, sticky="w", pady=(2, 0))
        self.auto_check = ttk.Checkbutton(
            auto_frame, text="Auto rise time", variable=self.auto_var,
            command=self._on_auto_toggled,
        )
        self.auto_check.pack(side="left", padx=(0, 12))
        ttk.Label(auto_frame, text="Max rise times").pack(side="left", padx=(0, 2))
        self.auto_max_rt_var = tk.IntVar(
            value=int(self.settings.get("auto_max_rise_times", DEFAULT_MAX_RISE_TIMES)))
        self.auto_max_rt_spinbox = ttk.Spinbox(
            auto_frame, from_=2, to=30, textvariable=self.auto_max_rt_var, width=5)
        self.auto_max_rt_spinbox.pack(side="left")
        self.auto_max_rt_var.trace_add("write", lambda *_: self._save_settings())
        ttk.Separator(auto_frame, orient="vertical").pack(side="left", fill="y", padx=8)
        self.manual_check = ttk.Checkbutton(
            auto_frame, text="Manual gradient", variable=self.manual_var,
            command=self._on_manual_toggled,
        )
        self.manual_check.pack(side="left")
        row += 1

        # Visual cue (PsychoPy): output trigger at the start of each .seq,
        # then a programmable delay before the test waveform.
        cue_frame = ttk.Frame(section)
        cue_frame.grid(row=row, column=0, columnspan=4, sticky="w", pady=(2, 0))
        # Ticked at every launch (the delay is remembered between sessions).
        self.cue_var = tk.BooleanVar(value=True)
        self.cue_check = ttk.Checkbutton(
            cue_frame, text="Visual cue trigger", variable=self.cue_var,
            command=self._on_cue_toggled,
        )
        self.cue_check.pack(side="left", padx=(0, 12))
        ttk.Label(cue_frame, text="Delay before pulse (s)").pack(side="left", padx=(0, 2))
        self.cue_delay_var = tk.DoubleVar(
            value=float(self.settings.get("cue_delay_s", DEFAULT_CUE_DELAY_S)))
        self.cue_delay_spinbox = ttk.Spinbox(
            cue_frame, from_=MIN_CUE_DELAY_S, to=MAX_CUE_DELAY_S, increment=0.1,
            textvariable=self.cue_delay_var, width=5, format="%.1f",
        )
        self.cue_delay_spinbox.pack(side="left")
        self.cue_delay_var.trace_add("write", lambda *_: self._save_settings())

    def _build_folder_settings(self, parent):
        section = ttk.Frame(parent)
        section.pack(fill="x", padx=8, pady=2)
        section.columnconfigure(1, weight=1)

        ttk.Label(section, text="Pulseq folder").grid(row=0, column=0, sticky="w")
        self.pulseq_folder_var = tk.StringVar(value=self.settings.get("pulseq_folder", ""))
        self.pulseq_folder_entry = ttk.Entry(section, textvariable=self.pulseq_folder_var)
        self.pulseq_folder_entry.grid(row=0, column=1, sticky="ew", padx=4)
        self.pulseq_browse_button = ttk.Button(section, text="Browse", command=self._select_pulseq_folder)
        self.pulseq_browse_button.grid(row=0, column=2)

        ttk.Label(section, text="Save folder").grid(row=1, column=0, sticky="w", pady=(2, 0))
        self.save_folder_var = tk.StringVar(value=self.settings.get("save_folder", ""))
        self.save_folder_entry = ttk.Entry(section, textvariable=self.save_folder_var)
        self.save_folder_entry.grid(row=1, column=1, sticky="ew", padx=4, pady=(2, 0))
        self.save_browse_button = ttk.Button(section, text="Browse", command=self._select_save_folder)
        self.save_browse_button.grid(row=1, column=2, pady=(2, 0))

    def _build_run_controls(self, parent):
        section = ttk.Frame(parent)
        section.pack(fill="x", padx=8, pady=2)
        buttons = ttk.Frame(section)
        buttons.pack(anchor="center")
        self.start_button = ttk.Button(buttons,text="Start",command=self.start_acquisition,style="Start.TButton",)
        self.start_button.pack(side="left", padx=3)
        self.stop_button = ttk.Button(buttons,text="Stop",command=self.stop_acquisition,state="disabled",style="Stop.TButton",)
        self.stop_button.pack(side="left", padx=3)
        # Auto rise time only: Stop skips to the next rise time, this ends
        # the whole session.
        self.abort_auto_button = ttk.Button(
            buttons, text="End auto", command=self.abort_auto_session, state="disabled")
        self.abort_auto_button.pack(side="left", padx=3)

        # On/Off for harmonic blocking, on the same row as Start / Stop.
        ttk.Separator(buttons, orient="vertical").pack(side="left", fill="y", padx=8)
        ttk.Label(buttons, text="Harmonic blocking").pack(side="left", padx=(0, 4))
        self.harmonic_toggle_button = ttk.Button(
            buttons, width=5, command=self._toggle_harmonic_blocking
        )
        self.harmonic_toggle_button.pack(side="left", padx=3)
        self._update_harmonic_toggle_button()

        # Second window: spectral decomposition vs forbidden bands.
        ttk.Separator(buttons, orient="vertical").pack(side="left", fill="y", padx=8)
        ttk.Button(buttons, text="Spectrum", command=self.open_spectrum_window).pack(side="left", padx=3)

    def open_spectrum_window(self):
        """Open (or bring to front) the spectrum / forbidden-band window."""
        if self._spectrum_window is not None and self._spectrum_window.winfo_exists():
            self._spectrum_window.deiconify()
            self._spectrum_window.lift()
            return
        self._spectrum_window = SpectrumWindow(self)

    def _build_response_controls(self, parent):
        ttk.Separator(parent, orient="horizontal").pack(fill="x", padx=8, pady=0)

        section = ttk.Frame(parent)
        section.pack(fill="x", padx=8, pady=(0, 0))

        status_row = ttk.Frame(section)
        status_row.pack(pady=0)

        self.gradient_label_var = tk.StringVar(value="Proposed gradient: -- mT/m")
        ttk.Label(
            status_row, textvariable=self.gradient_label_var, font=("TkDefaultFont", 10, "bold")
        ).pack(side="left")

        self.status_label_var = tk.StringVar(value="Click Start to begin.")
        ttk.Label(status_row, textvariable=self.status_label_var).pack(side="left", padx=(10, 0))

        # Non-blocking warning (forbidden harmonic): red, empty when nothing to report.
        self.warning_label = tk.Label(
            section, textvariable=self.warning_var, fg="#b00020",
            font=("TkDefaultFont", 10, "bold"), wraplength=520, justify="center",
        )
        self._warning_anchor = ttk.Frame(section, height=1)   # keeps its place in the pack order
        self._warning_anchor.pack()
        self.warning_var.trace_add(
            "write", lambda *_: self._show_if_text(
                self.warning_label, self.warning_var, after=self._warning_anchor))

        # Manual-gradient widgets: shown while "Manual gradient" is checked (default).
        self.manual_frame = ttk.Frame(section)
        manual_row = ttk.Frame(self.manual_frame)
        manual_row.pack(pady=(2, 0))
        ttk.Label(manual_row, text="Gradient (mT/m)").pack(side="left", padx=(0, 4))
        self.manual_entry = ttk.Entry(
            manual_row, textvariable=self.manual_gradient_var, width=9, state="disabled")
        self.manual_entry.pack(side="left")
        # A typed value is applied on its own after a short pause; Enter or
        # leaving the field applies it at once.
        self.manual_gradient_var.trace_add("write", lambda *_: self._on_manual_value_edited())
        self.manual_entry.bind("<Return>", lambda _e: self._flush_manual_edit())
        self.manual_entry.bind("<KP_Enter>", lambda _e: self._flush_manual_edit())
        self.manual_entry.bind("<FocusOut>", lambda _e: self._flush_manual_edit())
        ttk.Label(manual_row, textvariable=self.manual_limit_var).pack(side="left", padx=(8, 0))
        self.manual_error_label = tk.Label(
            self.manual_frame, textvariable=self.manual_error_var, fg="#b00020",
            font=("TkDefaultFont", 10, "bold"), wraplength=520, justify="center",
        )
        self.manual_error_var.trace_add(
            "write", lambda *_: self._show_if_text(self.manual_error_label, self.manual_error_var))

        self._response_section = section

        buttons = ttk.Frame(section)
        self._response_buttons = buttons
        buttons.pack(fill="x", padx=8, pady=(0, 6))
        buttons.columnconfigure(0, weight=1, uniform="response")
        buttons.columnconfigure(1, weight=1, uniform="response")
        buttons.rowconfigure(0, weight=1)

        self.stim_yes_button = ttk.Button(
            buttons, text="Stimulation felt", command=lambda: self._record_response(True),
            state="disabled", style="Response.TButton", width=16,
        )
        self.stim_yes_button.grid(row=0, column=0, padx=6, sticky="nsew")

        self.stim_no_button = ttk.Button(
            buttons, text="No stimulation", command=lambda: self._record_response(False),
            state="disabled", style="Response.TButton", width=16,
        )
        self.stim_no_button.grid(row=0, column=1, padx=6, sticky="nsew")

    def _build_threshold_panel(self):
        self.threshold_frame = ttk.LabelFrame(self, text="Threshold estimate")
        self.threshold_frame.grid(row=1, column=1, sticky="nsew", padx=8, pady=8)
        self.threshold_frame.rowconfigure(0, weight=1)
        self.threshold_frame.columnconfigure(0, weight=1)

        self.threshold_plot = CanvasPlot(
            self.threshold_frame, x_label="Gradient amplitude (mT/m)", y_label="Probability",
            x_range=(0, self._max_gradient()), y_range=(0, 1),
        )
        self.threshold_plot.grid(row=0, column=0, sticky="nsew")

    def _build_convergence_panel(self):
        self.convergence_frame = ttk.LabelFrame(self, text="Convergence")
        self.convergence_frame.grid(row=1, column=0, sticky="nsew", padx=8, pady=8)
        self.convergence_frame.rowconfigure(0, weight=1)
        self.convergence_frame.columnconfigure(0, weight=1)

        self.convergence_plot = CanvasPlot(
            self.convergence_frame, x_label="Pulse number", y_label="Threshold estimate (mT/m)",
            x_range=(0, self.max_pulses_var.get()), y_range=(0, self._max_gradient()),
        )
        self.convergence_plot.grid(row=0, column=0, sticky="nsew")

    def _build_strength_duration_panel(self):
        self.sd_frame = sd_frame = ttk.LabelFrame(self, text="Strength-duration curve")
        sd_frame.grid(row=0, column=1, sticky="nsew", padx=8, pady=8)
        sd_frame.rowconfigure(0, weight=1)
        sd_frame.columnconfigure(0, weight=1)

        self.strength_duration_plot = RiseTimePlot(
            sd_frame, x_label="Rise time tau (us)", y_label="Gradient amplitude (mT/m)",
            x_range=(0, 1000), y_range=(0, self._max_gradient(None)),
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

    def _forbidden_info(self, tau_us):
        """{"band": (f_lo, f_hi), "n": order} if this tau is forbidden
        (fundamental or a harmonic in a forbidden band) for the current
        gradient axis, else None. With harmonic blocking switched off,
        only the fundamental can make a rise time forbidden."""
        return forbidden_band_for_tau(
            tau_us, self._current_axis(), block_harmonics=self.block_harmonics_var.get()
        )

    def _update_harmonic_toggle_button(self):
        on = self.block_harmonics_var.get()
        self.harmonic_toggle_button.configure(text="ON" if on else "OFF")

    def _toggle_harmonic_blocking(self):
        """On/Off button. ON (default): rise times whose harmonics would exceed
        a band limit at the maximum gradient are excluded (Start disabled, red
        zones on the strength-duration plot). OFF: they are allowed. The full
        spectral check of every .seq (fundamental + harmonics) is mandatory in
        both states. Not allowed while an acquisition is running."""
        if self._is_running:
            return
        self.block_harmonics_var.set(not self.block_harmonics_var.get())
        self._update_harmonic_toggle_button()
        if self.block_harmonics_var.get():
            self._log("Harmonic blocking: ON (fundamental + harmonics)", level="success")
        else:
            self._log(
                "Harmonic blocking: OFF -- rise times are no longer excluded for their "
                "harmonics; every sequence is still fully checked (fundamental + harmonics) "
                "and rejected if a harmonic exceeds a limit.",
                level="error",
            )
        self._log_forbidden_ranges()
        self._refresh_strength_duration_plot()
        self._check_tau_validity(log=True)

    @staticmethod
    def _describe_forbidden(info):
        f_lo, f_hi = info["band"]
        what = "fundamental" if info["n"] == 1 else f"harmonic {info['n']}"
        return f"{f_lo:g}-{f_hi:g} Hz ({what})"

    def _log_forbidden_ranges_if_axis_changed(self):
        self._axis_log_job = None
        axis = self._current_axis()
        if axis is not None and tuple(axis) != self._last_logged_axis:
            self._log_forbidden_ranges()

    def _log_forbidden_ranges(self):
        """Write every forbidden rise-time range to the log panel for the
        current gradient axis (fundamental or harmonic in a forbidden
        frequency band). Called at startup and whenever the axis changes.
        """
        axis = self._current_axis()
        if axis is None:
            return
        self._last_logged_axis = tuple(axis)

        if any(axis):
            axis_txt = "[" + ", ".join(f"{c:g}" for c in axis) + "]"
        else:
            axis_txt = "not set (worst case: all channels)"
        blocking = self.block_harmonics_var.get()
        what = "fundamental + harmonics" if blocking else "fundamental only"
        self._log(f"Forbidden rise times, axis {axis_txt} ({what}):", level="info")
        zones = forbidden_tau_zones(10000, axis, block_harmonics=blocking)
        for zone in zones:
            info = {"band": (zone["f_lo"], zone["f_hi"]), "n": zone["n"]}
            self._log(
                f"   tau {zone['tau_lo']:g}-{zone['tau_hi']:g} us : "
                f"{self._describe_forbidden(info)}",
                level="error",
            )
        if not zones:
            self._log("   none", level="info")

    def _check_tau_validity(self, log=False):
        """Keep the Start button in sync with the current tau and axis
        (disabled while tau is forbidden -- but never touched while an
        acquisition is running). With log=True, also write the forbidden
        frequency band to the log panel; done every time a tau is chosen
        (see _commit_tau), not just on transitions.
        """
        try:
            tau_us = self.tau_var.get()
        except tk.TclError:
            # Spinbox can hold a temporarily invalid value while typing
            return

        if self.auto_var.get():
            # The planner only ever picks allowed rise times: the typed tau
            # is not used, so it must not block Start.
            if not self._is_running:
                self.start_button.configure(state="normal")
            return

        info = self._forbidden_info(tau_us)
        forbidden = info is not None

        if forbidden and log:
            self._log(
                f"Forbidden: tau = {tau_us:g} us -> {self._describe_forbidden(info)}. "
                "Choose a different rise time.",
                level="error",
            )

        if not self._is_running:
            self.start_button.configure(state="disabled" if forbidden else "normal")
            self._update_harmonic_warning(tau_us, forbidden, log)

    def _update_harmonic_warning(self, tau_us, fundamental_forbidden, log=False):
        """Before an acquisition with harmonic blocking OFF: warn if this tau
        puts a harmonic in a forbidden band at the maximum gradient (the
        sequences are then checked one by one and rejected above the limit)."""
        harmonic_info = None
        if not fundamental_forbidden and not self.block_harmonics_var.get():
            harmonic_info = forbidden_band_for_tau(
                tau_us, self._current_axis(), block_harmonics=True)
        if harmonic_info is None:
            self.warning_var.set("")
            return
        text = (f"WARNING: tau = {tau_us:g} us -> {self._describe_forbidden(harmonic_info)} "
                "exceeds the allowed limit at the maximum gradient. Each sequence is fully checked: "
                "gradients whose harmonics exceed the limit will be rejected.")
        self.warning_var.set(text)
        if log:
            self._log(text, level="error")

    # ------------------------------------------------------------------
    # Acquisition flow
    # ------------------------------------------------------------------

    def start_acquisition(self):
        if self.auto_var.get():
            self._start_auto_session()
        else:
            self._begin_acquisition()

    def _begin_acquisition(self):
        """Start one acquisition (one rise time) with the current settings.
        Returns False if it could not start (forbidden rise time)."""
        if self._auto_planner is None:
            # Make sure a typed-but-not-yet-committed tau is snapped first.
            self._commit_tau(log=False)
        tau_us = self.tau_var.get()
        info = self._forbidden_info(tau_us)
        if info is not None:
            # Authoritative safety check -- the Start button should
            # already be disabled in this case, but never rely on UI
            # state alone to prevent an unsafe acquisition.
            self._log(
                f"Cannot start: tau = {tau_us:g} us -> {self._describe_forbidden(info)}.",
                level="error",
            )
            return False

        try:
            cue_delay_s = self._cue_delay_s()
        except ValueError as error:
            self._log(f"Cannot start: {error}", level="error")
            return False

        try:
            self._acquisition_shift_mm = self._shift_mm()
        except ValueError as error:
            self._log(f"Cannot start: {error}", level="error")
            return False

        gradient_axis = [float(self.gx_var.get()), float(self.gy_var.get()), float(self.gz_var.get())]
        self.controller.start(
            max_pulses=self.max_pulses_var.get(),
            precision_percent=self.precision_var.get(),
            tau_us=self.tau_var.get(),
            gradient_axis=gradient_axis,
            pulseq_folder=self._pulseq_folder(),
            block_harmonics=self.block_harmonics_var.get(),
            cue_delay_s=cue_delay_s,
        )
        self._log(
            f"Acquisition started -- subject {self.subject_id_var.get() or 'N/A'}, "
            f"tau {self.tau_var.get()} us, axis {gradient_axis}, "
            f"shift {format_shift_mm(self._acquisition_shift_mm)} mm"
            + (f", visual cue {cue_delay_s:g} s before each pulse" if cue_delay_s else "")
        )

        self.threshold_plot.clear_data()
        self.convergence_plot.clear_data()
        self.threshold_frame.configure(text="Threshold estimate")
        self.convergence_frame.configure(text="Convergence")

        self._setup_autosave_path()

        self._is_running = True
        self.harmonic_toggle_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.start_button.configure(state="disabled")
        self._update_auto_controls()

        self._propose_next_pulse()
        return True

    def _shift_mm(self):
        """Shift typed by the user, in mm (empty = 0). Raises ValueError."""
        text = self.shift_var.get().strip().lower().removesuffix("mm").strip().replace(",", ".")
        if not text:
            return 0.0
        try:
            value = float(text)
        except ValueError:
            raise ValueError(f"shift '{self.shift_var.get()}' is not a number (mm)") from None
        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError(f"shift '{self.shift_var.get()}' is not a finite number (mm)")
        return value

    def _plot_shift_mm(self):
        """Shift shown in the strength-duration plot: the one of the running
        acquisition, otherwise the typed one (the last acquisition's while
        the field holds something that is not a number)."""
        if self._is_running or self._auto_planner is not None:
            return self._acquisition_shift_mm
        try:
            return self._shift_mm()
        except ValueError:
            return self._acquisition_shift_mm

    def _subject_folder(self):
        base = self.save_folder_var.get() or str(Path.home())
        subject = self.subject_id_var.get() or "subject"
        return Path(base) / f"subject_{subject}"

    def _pulseq_folder(self):
        """Folder holding the single, always-overwritten .seq file.
        No per-subject sub-folder: the scanner side reads one fixed
        file. Returns None if no Pulseq folder is configured (export
        disabled).
        """
        return self.pulseq_folder_var.get() or None

    def _setup_autosave_path(self):
        """Pick a file to auto-save the summary to after every pulse, so
        progress is never lost even if the acquisition is interrupted.
        """
        folder = self._subject_folder()
        subject = self.subject_id_var.get() or "subject"
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        tau_us = self.tau_var.get()
        axis = [float(self.gx_var.get()), float(self.gy_var.get()), float(self.gz_var.get())]

        shift = format_shift_mm(self._acquisition_shift_mm)
        self._autosave_path = (Path(folder) / f"subject_{subject}_risetime_{tau_us}_axis_{axis}"
                               f"_shift_{shift}mm_{timestamp}.txt")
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
                shift_mm=self._acquisition_shift_mm,
                history_records=None, #Use 'self._load_history()' if you want the complete recap on each file
            )
        except OSError as error:
            self._log(f"Auto-save failed: {error}", level="error")

    def stop_acquisition(self):
        if self._auto_planner is not None:
            # Auto rise time: Stop gives up the current rise time only; the
            # session carries on with the next one (see abort_auto_session
            # to end the whole session).
            self._skip_current_rise_time()
            return
        self._is_running = False
        self._update_auto_controls()
        self.harmonic_toggle_button.configure(state="normal")
        self.stop_button.configure(state="disabled")
        self.stim_yes_button.configure(state="disabled")
        self.stim_no_button.configure(state="disabled")
        # Re-evaluates tau validity now that we're no longer running,
        # so Start comes back disabled if tau is (still) forbidden.
        self._check_tau_validity()
        if self.controller.acq_gradient_values:
            message = f"Acquisition stopped by user. Estimated threshold: {self.controller.threshold_text()}"
        else:
            message = "Acquisition stopped by user."
        self.status_label_var.set(message)
        self._log(message)

    def _propose_next_pulse(self):
        if self.controller.is_finished() or (
            self._auto_planner is not None
            and self.controller.reached_max_without_stimulation()
        ):
            self._finish_acquisition()
            return

        if self._manual_mode():
            self._await_manual_gradient()
            return

        try:
            gradient = self.controller.propose_next_gradient()
        except UnsafeSequenceError as error:
            # Second safeguard rejected the sequence: no .seq file was created.
            # The Spectrum window keeps showing the withdrawn pulse and why.
            self._log(f"SEQUENCE REJECTED (no .seq file created) -- {error}", level="error")
            self.abort_auto_session()
            self.gradient_label_var.set("Proposed gradient: REJECTED (see log)")
            messagebox.showerror(
                "Sequence rejected",
                "The sequence violates the forbidden-frequency limits: it was "
                "NOT delivered and no .seq file was created.\n"
                "Open the Spectrum window to see which frequency caused it.\n\n"
                f"{error}",
            )
            return
        except PulseqExportError as error:
            self._on_export_failed(error)
            return
        self.gradient_label_var.set(f"Proposed gradient: {gradient:.1f} mT/m")
        self._on_pulse_ready()

    def _on_export_failed(self, error):
        """The .seq file of the new gradient could not be written: no pulse
        is ready (the controller also removed the previous file), so no
        response may be recorded. The acquisition is ended, as for a
        rejected sequence; what was measured so far is kept."""
        self.stim_yes_button.configure(state="disabled")
        self.stim_no_button.configure(state="disabled")
        self._log(f"PULSEQ EXPORT FAILED (no pulse ready, acquisition ended) -- {error}", level="error")
        self.abort_auto_session()
        self.gradient_label_var.set("Proposed gradient: EXPORT FAILED (see log)")
        messagebox.showerror(
            "Pulseq export failed",
            "The sequence of the new gradient could not be written, so no "
            "response can be recorded and the acquisition was ended.\n"
            "Check the Pulseq folder, then press Start again.\n\n"
            f"{error}",
        )

    def _on_pulse_ready(self):
        """A safe pulse (fully validated .seq) is ready: report it and enable
        the response buttons."""
        if self.controller.current_gradient is None:
            # Belt and braces: never accept a response without a ready pulse.
            self.stim_yes_button.configure(state="disabled")
            self.stim_no_button.configure(state="disabled")
            return
        self.warning_var.set("")

        status =f"Pulse {self.controller.current_pulse + 1} / {self.controller.max_pulses} "
        if self._auto_planner is not None:
            status = (
                f"Rise time {len(self._auto_planner.results) + 1} "
                f"(tau {self.tau_var.get():g} us) - " + status)
        self.status_label_var.set(status)
        if self.controller.current_pulse_seq_path is not None:
            self._log(f"Sequence file: {self.controller.current_pulse_seq_path}")

        self.stim_yes_button.configure(state="normal")
        self.stim_no_button.configure(state="normal")

    # ------------------------------------------------------------------
    # Visual cue
    # ------------------------------------------------------------------

    def _on_cue_toggled(self):
        self._save_settings()
        self._update_auto_controls()
        if self.cue_var.get():
            self._log("Visual cue: ON -- each .seq starts with an output trigger "
                      "(PsychoPy cue), then the delay, then the test waveform.")
        else:
            self._log("Visual cue: OFF -- no trigger in the sequence.")

    def _cue_delay_s(self):
        """Delay (s) between the cue trigger and the waveform, or None if the
        visual cue is off. Raises ValueError if the value is out of range."""
        if not self.cue_var.get():
            return None
        try:
            delay = float(self.cue_delay_var.get())
        except (tk.TclError, ValueError):
            raise ValueError("invalid visual cue delay") from None
        if not MIN_CUE_DELAY_S <= delay <= MAX_CUE_DELAY_S:
            raise ValueError(
                f"visual cue delay must be between {MIN_CUE_DELAY_S:g} and {MAX_CUE_DELAY_S:g} s")
        return delay

    # ------------------------------------------------------------------
    # Manual gradient
    # ------------------------------------------------------------------

    def _manual_mode(self):
        return bool(self.manual_var.get()) and self._auto_planner is None

    def _on_manual_toggled(self):
        if self.manual_var.get() and self.auto_var.get():
            self.manual_var.set(False)
            self._log("Manual gradient is not available with Auto rise time: "
                      "the gradient is chosen by the model.", level="error")
        elif self.manual_var.get():
            self._log("Manual gradient: ON -- each pulse starts with the model's "
                      "suggestion; type another value to replace it (applied automatically).")
            if self._is_running:
                self._enter_manual_mid_run()
        else:
            self._cancel_manual_apply()
            self._log("Manual gradient: OFF -- the model chooses the gradient.")
            if self._is_running and self.controller.current_gradient is None \
                    and self._auto_planner is None:
                # Was waiting for a manual value: let the model propose instead.
                self.manual_error_var.set("")
                self._propose_next_pulse()
        self._update_manual_controls()

    def _enter_manual_mid_run(self):
        """Manual mode switched on during an acquisition. A pulse already
        proposed (and validated) stays ready; the field is pre-filled with
        it and the user may replace it with another value."""
        current = self.controller.current_gradient
        if current is None:
            self._await_manual_gradient()
            return
        self._set_manual_value(f"{current:.1f}")
        self._show_manual_limit()
        self.manual_error_var.set("")

    def _show_if_text(self, label, var, after=None):
        """Pack `label` only while `var` holds text (no empty line otherwise)."""
        if var.get():
            if not label.winfo_ismapped() and not label.winfo_manager():
                label.pack(pady=0, after=after) if after is not None else label.pack(pady=0)
        else:
            label.pack_forget()

    def _update_manual_visibility(self):
        if self.manual_var.get():
            if not self.manual_frame.winfo_manager():
                self.manual_frame.pack(before=self._response_buttons)
        else:
            self.manual_frame.pack_forget()

    def _update_manual_controls(self):
        self._update_manual_visibility()
        # Manual mode can be switched on/off at any time, also during an
        # acquisition -- but never in auto rise-time mode.
        auto = bool(self.auto_var.get()) or self._auto_planner is not None
        self.manual_check.configure(state="disabled" if auto else "normal")
        # The value can be (re)applied at any time while running, also to
        # replace a pulse that is already ready but not yet answered.
        editable = (self._is_running and self._manual_mode()
                    and not self.controller.is_finished())
        state = "normal" if editable else "disabled"
        self.manual_entry.configure(state=state)
        if not editable:
            self._cancel_manual_apply()
        if not self._is_running:
            self.manual_limit_var.set("")
            self.manual_error_var.set("")

    def _await_manual_gradient(self):
        """Manual mode: the next pulse is generated at once with the model's
        suggestion, shown in the field; the user may type another value,
        which then replaces it (see _on_manual_value_edited)."""
        self.stim_yes_button.configure(state="disabled")
        self.stim_no_button.configure(state="disabled")
        suggestion = self.controller.suggest_next_gradient()
        self._set_manual_value(f"{suggestion:.1f}" if suggestion is not None else "")
        self._show_manual_limit()
        self.manual_error_var.set("")
        self.warning_var.set("")
        self.status_label_var.set(
            f"Pulse {self.controller.current_pulse + 1} / {self.controller.max_pulses} ")
        self._update_manual_controls()
        if suggestion is not None:
            self._apply_manual_gradient()
        # Ready to type: a new value replaces the selected suggestion.
        self.manual_entry.focus_set()
        self.manual_entry.select_range(0, "end")

    def _set_manual_value(self, text):
        """Fill the field from the program (not a user edit)."""
        self._setting_manual_value = True
        try:
            self.manual_gradient_var.set(text)
        finally:
            self._setting_manual_value = False

    def _cancel_manual_apply(self):
        if self._manual_apply_job is not None:
            self.after_cancel(self._manual_apply_job)
            self._manual_apply_job = None

    def _on_manual_value_edited(self):
        """The user is typing a gradient: the pulse that was ready no longer
        matches the field, so it is withdrawn at once (file removed, response
        buttons off); the new value is applied after a short pause."""
        if self._setting_manual_value or not (
                self._is_running and self._manual_mode()) or self.controller.is_finished():
            return
        self._cancel_manual_apply()
        if self.controller.current_gradient is not None:
            self.controller.withdraw_current_pulse()
        self.stim_yes_button.configure(state="disabled")
        self.stim_no_button.configure(state="disabled")
        self.gradient_label_var.set("Gradient being changed...")
        self._manual_apply_job = self.after(MANUAL_APPLY_DELAY_MS, self._flush_manual_edit)

    def _flush_manual_edit(self):
        """Apply a pending typed value now (pause elapsed, Enter, focus out)."""
        if self._manual_apply_job is None and self.controller.current_gradient is not None:
            return   # nothing typed since the last applied value
        self._cancel_manual_apply()
        self._apply_manual_gradient()

    def _show_manual_limit(self):
        limit = self.controller.manual_gradient_limit()
        self.manual_limit_var.set(f"(0 < G \u2264 {limit:.1f} mT/m)")

    def _manual_pulse_withdrawn(self):
        """A manual value was refused: no pulse is ready any more (the
        controller has withdrawn the previous file too)."""
        self.stim_yes_button.configure(state="disabled")
        self.stim_no_button.configure(state="disabled")
        self.gradient_label_var.set("No pulse ready -- enter a valid gradient")

    def _apply_manual_gradient(self):
        self._cancel_manual_apply()
        if not (self._is_running and self._manual_mode()) or self.controller.is_finished():
            return
        text = self.manual_gradient_var.get().strip().replace(",", ".")
        try:
            gradient = float(text)
        except ValueError:
            gradient = text   # refused below; any previous pulse is withdrawn
        try:
            gradient = self.controller.apply_manual_gradient(gradient)
        except ManualGradientError as error:
            message = f"Gradient refused (no .seq file created): {error}."
            self.manual_error_var.set(message)
            self._log(message, level="error")
            self._manual_pulse_withdrawn()
            self._update_manual_controls()
            return
        except UnsafeSequenceError as error:
            self.manual_error_var.set(
                "Sequence rejected by the spectrum check (no .seq file created): "
                "see the log / Spectrum window. Enter another value.")
            self._log(f"SEQUENCE REJECTED (no .seq file created) -- {error}", level="error")
            self._manual_pulse_withdrawn()
            self._update_manual_controls()
            return
        except PulseqExportError as error:
            self.manual_error_var.set(
                "Pulseq export failed: no pulse ready (see the log). Check the Pulseq folder, "
                "then enter the value again.")
            self._log(f"PULSEQ EXPORT FAILED (no pulse ready) -- {error}", level="error")
            self._manual_pulse_withdrawn()
            self._update_manual_controls()
            return
        if gradient is None:
            return
        self.manual_error_var.set("")
        self.gradient_label_var.set(f"Manual gradient: {gradient:.1f} mT/m")
        self._log(f"Manual gradient applied: {gradient:.1f} mT/m")
        self._update_manual_controls()
        self._on_pulse_ready()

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
                shift_mm=self._acquisition_shift_mm,
            )
        except OSError as error:
            self._log(f"History write failed: {error}", level="error")

    def _load_history(self):
        try:
            gradient_axis = [float(self.gx_var.get()), float(self.gy_var.get()), float(self.gz_var.get())]
            # history.append() stores an empty subject ID as "N/A": look it
            # up under the same name, otherwise the plot stays empty.
            return PulseHistory(self._history_path()).load_for_subject_and_axis(
                self.subject_id_var.get() or "N/A", gradient_axis, shift_mm=self._plot_shift_mm()
            )
        except (OSError, tk.TclError):
            return []

    def _finish_acquisition(self):
        self._is_running = False
        self._update_auto_controls()
        self.harmonic_toggle_button.configure(state="normal")
        self.stim_yes_button.configure(state="disabled")
        self.stim_no_button.configure(state="disabled")
        self.stop_button.configure(state="disabled")
        # Re-evaluates tau validity now that we're no longer running,
        # so Start comes back disabled if tau is (still) forbidden.
        self._check_tau_validity()
        self.gradient_label_var.set("Proposed gradient: -- mT/m")
        auto = self._auto_planner is not None
        if auto and self.controller.reached_max_without_stimulation():
            message = (
                f"No stimulation up to the maximum gradient "
                f"({self.controller.max_gradient():.0f} mT/m) at "
                f"tau = {self.tau_var.get():g} us: no threshold on this range.")
        else:
            message = (
                f"Maximum number of pulses reached. "
                f"Estimated threshold: {self.controller.threshold_text()}")
        self.status_label_var.set(message)
        self._log(message)
        if auto:
            self._auto_on_acquisition_done()
        
    # ------------------------------------------------------------------
    # Automatic rise-time selection
    # ------------------------------------------------------------------

    def _on_auto_toggled(self):
        if self.auto_var.get() and self.manual_var.get():
            self.manual_var.set(False)
            self._log("Auto rise time: the gradient is chosen by the model -- "
                      "Manual gradient switched OFF and unavailable in auto mode.")
        self._update_auto_controls()
        self._check_tau_validity(log=not self.auto_var.get())
        if self.auto_var.get():
            self._log(
                "Auto rise time: ON -- rise times are chosen automatically "
                "(150 / 400 us, then search and dichotomy). The Tau field is ignored.")

    def _update_auto_controls(self):
        """Enable / disable the controls that depend on the auto mode."""
        busy = self._is_running or self._auto_planner is not None
        self.auto_check.configure(state="disabled" if busy else "normal")
        self.auto_max_rt_spinbox.configure(
            state="disabled" if busy or not self.auto_var.get() else "normal")
        # Rise time is locked while an acquisition runs (and in auto mode).
        self.tau_spinbox.configure(
            state="disabled" if busy or self.auto_var.get() else "normal")
        self.abort_auto_button.configure(
            state="normal" if self._auto_planner is not None else "disabled")
        # The shift names the summary file: fixed for a whole acquisition.
        self.shift_entry.configure(state="disabled" if busy else "normal")
        # The cue setting is fixed for a whole acquisition.
        self.cue_check.configure(state="disabled" if busy else "normal")
        # Settings read once at Start (or used to name / file the results:
        # subject, axis, folders) are locked from Start to Stop, so the
        # running acquisition, its history and its summary cannot be
        # changed under it. Manual gradient stays available during a run.
        locked = "disabled" if busy else "normal"
        for widget in (self.max_pulses_spinbox, self.precision_spinbox, self.subject_entry,
                       *self.axis_entries, self.pulseq_folder_entry, self.pulseq_browse_button,
                       self.save_folder_entry, self.save_browse_button):
            widget.configure(state=locked)
        self.cue_delay_spinbox.configure(
            state="disabled" if busy or not self.cue_var.get() else "normal")
        self._update_manual_controls()

    def _start_auto_session(self):
        if self._current_axis() is None:
            self._log("Cannot start: invalid gradient axis.", level="error")
            return
        try:
            max_rise_times = self.auto_max_rt_var.get()
        except tk.TclError:
            max_rise_times = DEFAULT_MAX_RISE_TIMES
        self._auto_planner = AutoRiseTimePlanner(
            is_forbidden=lambda tau: self._forbidden_info(tau) is not None,
            max_rise_times=max_rise_times,
        )
        self._log(f"Auto rise time: session started (max {max_rise_times} rise times).")
        self._auto_next_rise_time()

    def _auto_next_rise_time(self):
        """Ask the planner for the next rise time and start its acquisition,
        or close the session if there is nothing left to test."""
        planner = self._auto_planner
        tau = planner.next_tau()
        if tau is None:
            self._end_auto_session()
            return
        self.tau_var.set(float(tau))
        self._last_committed_tau = float(tau)
        self._log(f"Auto rise time: testing tau = {tau:g} us "
                  f"(rise time #{len(planner.results) + 1}).")
        if not self._begin_acquisition():
            self._end_auto_session()

    def _skip_current_rise_time(self):
        """Stop pressed in auto mode: end the acquisition at this rise time
        now, keep what was measured (threshold if at least one stimulation
        was felt, otherwise "no threshold") and go on with the next one."""
        self._is_running = False
        self.stim_yes_button.configure(state="disabled")
        self.stim_no_button.configure(state="disabled")
        self.gradient_label_var.set("Proposed gradient: -- mT/m")
        self._log(
            f"Auto rise time: tau = {self.tau_var.get():g} us stopped by user "
            f"after {self.controller.current_pulse} pulse(s) -> next rise time.")
        self._auto_on_acquisition_done()

    def abort_auto_session(self):
        """End the whole automatic session (and the running acquisition)."""
        planner = self._auto_planner
        if planner is not None:
            self._log("Auto rise time: session ended by user.")
            self._log_auto_summary(planner)
            self._auto_planner = None
        self.stop_acquisition()

    def _auto_on_acquisition_done(self):
        """Called when the acquisition at one rise time is over: report its
        result to the planner and move on."""
        planner = self._auto_planner
        tau = self.tau_var.get()
        if any(self.controller.acq_stimulated):
            threshold = self.controller.model.threshold
            self._log(f"Auto rise time: tau = {tau:g} us -> threshold "
                      f"{threshold:.2f} mT/m.", level="success")
        else:
            threshold = None
            self._log(f"Auto rise time: tau = {tau:g} us -> no threshold "
                      "(no stimulation on the tested range).", level="error")
        planner.record(tau, threshold)
        self._refresh_strength_duration_plot()
        self._auto_next_rise_time()

    def _log_auto_summary(self, planner):
        thresholds = planner.thresholds
        if thresholds:
            self._log("Auto rise time: thresholds " + ", ".join(
                f"{t:g} us: {g:.1f} mT/m" for t, g in thresholds))
        line = planner.line
        if line is not None:
            a, b = line
            text = f"PNS line: {format_line_equation(a, b)}  (tau in us, G in mT/m)"
            if a != 0 and b != 0:
                text += (f" -- rheobase {a:.2f} mT/m, chronaxie {a / b:.0f} us"
                         f" (i.e. G = {a:.2f} + {b:.4f} * tau,"
                         f" slope {b * 1000:.1f} T/m/s)")
            if a <= 0 or b <= 0:
                text += " [non-physiological: negative slope or intercept]"
            self._log("Auto rise time: " + text, level="success")

    def _end_auto_session(self):
        planner = self._auto_planner
        self._auto_planner = None
        if planner is None:
            return
        reasons = {
            "max_rise_times": "maximum number of rise times reached",
            "gaps_too_narrow": "no interval left wide enough to bisect",
            "single_threshold": "only one rise time with a threshold: "
                                "cannot determine the line",
            "no_threshold": "no stimulation obtained at any rise time tested",
        }
        reason = reasons.get(planner.finish_reason, "stopped")
        message = f"Auto rise time finished: {reason}."
        level = "info" if planner.line is not None else "error"
        self._log(message, level=level)
        self._log_auto_summary(planner)
        self.status_label_var.set(message)
        self._refresh_strength_duration_plot()
        self._update_auto_controls()
        self._check_tau_validity()

    # ------------------------------------------------------------------
    # Plot refresh
    # ------------------------------------------------------------------

    def _refresh_threshold_plot(self):
        model = self.controller.model
        gradients = self.controller.acq_gradient_values
        stimulated = self.controller.acq_stimulated
        n_points = len(gradients)
        # Only one kind of response so far: the fitted "threshold" is just the
        # middle of the tested range -- draw neither curve nor threshold line.
        reason = self.controller.undetermined_threshold_reason() if n_points else None
        self.threshold_frame.configure(
            text="Threshold estimate" + (f": UNDETERMINED ({reason})" if reason else ""))
        if reason:
            n_points = 0
        curve = []
        if ( n_points >= 3 and model.threshold is not None and model.slope is not None):
            curve = sigmoid_curve(model.threshold, self.tau_var.get(), model.slope, axis=self._current_axis())

        stim_points = [(g, 1.0) for g, s in zip(gradients, stimulated) if s]
        no_stim_points = [(g, 0.0) for g, s in zip(gradients, stimulated) if not s]
        y0, y1 = self.threshold_plot.y_range
        threshold_line = []
        if (n_points >= 3 and model.threshold is not None):
            threshold_line = [(model.threshold, y0), (model.threshold, y1)]
        max_gradient = self._max_gradient()
        x_max = max_gradient * 1.2
        unreachable_zone = [(max_gradient, y0),(x_max, y0),(x_max, y1),(max_gradient, y1),]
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

        x_max = self.max_pulses_var.get()
        y_max = self._max_gradient() * 1.2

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
        """Region below the slew-rate / gradient limit (for the current axis:
        the per-channel limit divided by the largest axis weight)."""
        g_sat = self._max_gradient(None)
        rise_time_sat_us = (MAX_GRADIENT_MT_PER_M/ MAX_SLEW_RATE_MT_PER_M_PER_MS) * 1000
        if rise_time_sat_us > x_max_us:
            rise_time_sat_us, g_sat = x_max_us, g_sat * x_max_us / rise_time_sat_us
        return [(0, 0),(rise_time_sat_us, g_sat),(x_max_us, g_sat),(x_max_us, 0),]

    def _max_gradient(self, tau_us="current"):
        """Largest gradient magnitude (mT/m) deliverable along the axis
        currently typed in the UI. tau_us="current" uses the tau field;
        tau_us=None gives the saturated value (gradient-amplitude limit)."""
        if tau_us == "current":
            try:
                tau_us = float(self.tau_var.get())
            except (tk.TclError, ValueError):
                tau_us = None
        if tau_us is None:
            tau_us = 1e9  # far beyond saturation: amplitude limit only
        return max_gradient_for_tau(tau_us, self._current_axis())

    def _current_axis(self):
        """Gradient direction [Gx, Gy, Gz] currently typed in the UI, or
        None if the fields hold a temporarily invalid value."""
        try:
            return [float(self.gx_var.get()), float(self.gy_var.get()), float(self.gz_var.get())]
        except (tk.TclError, ValueError):
            return None

    def _forbidden_zones_in_view(self, x_max_us):
        """Regions of the (tau, G) plane where a harmonic of the waveform
        exceeds the allowed amplitude of a forbidden frequency band, for
        the currently selected gradient axis. Returns a list of
        (label, tau_mid, polygon) with a full-height rectangle polygon."""
        y_max = self._max_gradient(None) * 1.2
        zones = []
        for zone in forbidden_tau_zones(
            x_max_us, self._current_axis(), block_harmonics=self.block_harmonics_var.get()
        ):
            # full-height rectangle over the tau range where a harmonic can
            # exceed its allowed amplitude (no visible G ceiling). The 0.5 us
            # padding is half the 1 us tau grid so one-point zones stay visible.
            lo, hi = zone["tau_lo"] - 0.5, zone["tau_hi"] + 0.5
            polygon = [(lo, 0), (hi, 0), (hi, y_max), (lo, y_max)]
            label = f"{zone['n']}f0 in {(zone['f_lo'] + zone['f_hi']) / 2:g} Hz"
            zones.append((label, (zone["tau_lo"] + zone["tau_hi"]) / 2, polygon))
        return zones

    @staticmethod
    def _thresholds_from_history(history):
        """[(tau_us, threshold)] sorted by tau: one maximum-likelihood
        threshold per rise time, from every pulse recorded at that tau.
        Rise times without any stimulation (or with a single pulse) have no
        threshold and are left out."""
        by_tau = {}
        for record in history:
            by_tau.setdefault(record["tau_us"], []).append(record)
        thresholds = []
        for tau in sorted(by_tau):
            records = by_tau[tau]
            if not any(r["stimulated"] for r in records):
                continue
            model = PNSModel()
            if model.fit([r["gradient_mT_m"] for r in records],
                         [r["stimulated"] for r in records]):
                thresholds.append((tau, model.threshold))
        return thresholds

    def _refresh_strength_duration_plot(self):
        history = self._load_history()
        sd_title = f"Strength-duration curve (shift {format_shift_mm(self._plot_shift_mm())} mm)"

        stim_points = [(r["tau_us"], r["gradient_mT_m"]) for r in history if r["stimulated"]]
        no_stim_points = [(r["tau_us"], r["gradient_mT_m"]) for r in history if not r["stimulated"]]

        all_taus = [r["tau_us"] for r in history]
        x_max = max(1000, (max(all_taus) if all_taus else 0) + 100)
        y_max = self._max_gradient(None) * 1.2

        saturation_zone = self._saturation_zone_points(x_max, y_max)

        series = [
            {"points": saturation_zone, "kind": "area", "color": "#e5e5e5"},
        ]

        for i, (label, tau_mid, polygon) in enumerate(self._forbidden_zones_in_view(x_max)):
            label_y = y_max * (0.95 - 0.07 * (i % 4))  # stagger so neighbouring labels don't overlap
            series.append({
                "points": polygon,
                "kind": "area",
                "color": "#e53935",
                "stipple": "gray25",
            })
            series.append({
                "points": [(tau_mid, label_y)],
                "kind": "text",
                "text": label,
                "color": "#b71c1c",
                "anchor": "n",
            })

        series.append({"points": stim_points, "kind": "points", "color": "red"})
        series.append({"points": no_stim_points, "kind": "points", "color": "green"})

        # PNS line: least-squares fit G = a + b * tau through the threshold
        # estimated at each rise time (subject + axis currently selected).
        thresholds = self._thresholds_from_history(history)
        line = fit_line(thresholds)
        if line is not None:
            a, b = line
            # Defined on the whole x axis, clipped to the plot's y range
            # (the canvas does not clip by itself).
            tau_lo, tau_hi = 0.0, float(x_max)
            if b > 0:
                tau_lo = max(tau_lo, -a / b)            # G >= 0
                tau_hi = min(tau_hi, (y_max - a) / b)   # G <= y_max
            elif b < 0:
                tau_lo = max(tau_lo, (y_max - a) / b)
                tau_hi = min(tau_hi, -a / b)
            elif not 0 <= a <= y_max:
                tau_hi = tau_lo
            if tau_hi > tau_lo:
                series.append({
                    "points": [(tau_lo, a + b * tau_lo), (tau_hi, a + b * tau_hi)],
                    "kind": "line", "color": "#1565c0",
                })
            self.sd_frame.configure(
                text=f"{sd_title} \u2014 {format_line_equation(a, b)} "
                     f"(G in mT/m, \u03c4 in \u00b5s; n={len(thresholds)} rise times)"
                     + (" \u26a0 negative slope" if a <= 0 or b <= 0 else ""))
        else:
            self.sd_frame.configure(text=sd_title)
        if thresholds:
            series.append({"points": thresholds, "kind": "points", "color": "#1565c0"})

        self.strength_duration_plot.set_data(
            series,
            x_range=(0, x_max),
            y_range=(0, y_max),
        )

    # ------------------------------------------------------------------
    # Folder selection / settings / summary export
    # ------------------------------------------------------------------

    def _select_pulseq_folder(self):
        folder = filedialog.askdirectory(
            title="Select Pulseq folder", initialdir=self.pulseq_folder_var.get() or None
        )
        if folder:
            self.pulseq_folder_var.set(folder)
            self._save_settings()

    def _select_save_folder(self):
        folder = filedialog.askdirectory(
            title="Select save folder", initialdir=self.save_folder_var.get() or None
        )
        if folder:
            self.save_folder_var.set(folder)
            self._save_settings()

    def _save_settings(self):
        try:
            self.settings.set("tau", self.tau_var.get())
            self.settings.set("max_pulses", self.max_pulses_var.get())
            self.settings.set("precision", self.precision_var.get())
            self.settings.set("auto_max_rise_times", self.auto_max_rt_var.get())
        except tk.TclError:
            # Spinbox can hold a temporarily invalid value while typing
            pass
        self.settings.set("subject_id", self.subject_id_var.get())
        if hasattr(self, "shift_var"):
            self.settings.set("shift_mm", self.shift_var.get())
        self.settings.set("gx", self.gx_var.get())
        self.settings.set("gy", self.gy_var.get())
        self.settings.set("gz", self.gz_var.get())
        self.settings.set("pulseq_folder", self.pulseq_folder_var.get())
        if hasattr(self, "cue_var"):
            try:
                self.settings.set("cue_delay_s", float(self.cue_delay_var.get()))
            except (tk.TclError, ValueError):
                pass   # temporarily invalid while typing
        self.settings.set("save_folder", self.save_folder_var.get())

    def _on_shift_changed(self):
        """The strength-duration plot shows the typed shift only."""
        self._save_settings()
        if hasattr(self, "strength_duration_plot"):
            self._refresh_strength_duration_plot()

    def _on_axis_changed(self):
        """Called whenever Gx/Gy/Gz is edited. The strength-duration plot
        is filtered to the currently selected axis, so switching axis
        effectively resets it to whatever data (if any) exists for the
        new axis -- without waiting for the next pulse to be recorded.
        """
        self._save_settings()
        self._refresh_strength_duration_plot()
        # The deliverable gradient range depends on the axis: keep the
        # threshold / convergence plot ranges in step.
        if hasattr(self, "convergence_plot"):
            self._refresh_threshold_plot()
            self._refresh_convergence_plot()
        self._check_tau_validity()
        # Debounced: the Gx/Gy/Gz fields fire on every keystroke, so wait
        # until the user stops typing before listing the forbidden ranges.
        if self._axis_log_job is not None:
            self.after_cancel(self._axis_log_job)
        self._axis_log_job = self.after(600, self._log_forbidden_ranges_if_axis_changed)