"""GUI scenarios driven on the real Tk main window (skipped if no display)."""

import pytest

tk = pytest.importorskip("tkinter")
pytest.importorskip("pypulseq")

from pns_interface.config.settings import AppSettings  # noqa: E402
from pns_interface.gui import main_window as mw  # noqa: E402

@pytest.fixture
def win(tmp_path, monkeypatch):
    monkeypatch.setattr(mw, "AppSettings", lambda: AppSettings(tmp_path / "settings.json"))
    monkeypatch.setattr(mw.messagebox, "showerror", lambda *a, **k: None)
    # Creating many Tk() instances in one process sometimes fails on Windows
    # ("Can't find a usable init.tcl"): retry before giving up.
    window, error = None, None
    for _ in range(5):
        try:
            window = mw.MainWindow()
            break
        except tk.TclError as exc:
            error = exc
    if window is None:
        pytest.skip(f"no display: {error}")
    window.withdraw()
    pulseq = tmp_path / "pulseq"
    pulseq.mkdir()
    window.pulseq_folder_var.set(str(pulseq))
    window.save_folder_var.set(str(tmp_path / "save"))
    window.gx_var.set("1")
    window.gy_var.set("0")
    window.gz_var.set("0")
    window.tau_var.set(400)
    window.max_pulses_var.set(4)
    window.update_idletasks()
    window.pulseq_dir = pulseq
    yield window
    window.destroy()


def _state(widget):
    return str(widget.cget("state"))


def _model_mode(win):
    """Untick "Manual gradient" (ticked by default): the model proposes."""
    win.manual_var.set(False)
    win._on_manual_toggled()


def _all_widgets(widget):
    yield widget
    for child in widget.winfo_children():
        yield from _all_widgets(child)


# ----------------------------------------------------------------------
# Step 1: plots follow the axis
# ----------------------------------------------------------------------

def test_plot_ranges_follow_axis(win):
    win._refresh_threshold_plot()
    x_x = win.threshold_plot.x_range[1]
    win.gy_var.set("1")                                   # [1, 1, 0]
    assert win.threshold_plot.x_range[1] == pytest.approx(x_x * 2 ** 0.5)
    assert win.convergence_plot.y_range[1] == pytest.approx(200 * 2 ** 0.5 * 1.2)


# ----------------------------------------------------------------------
# Step 2: manual gradient
# ----------------------------------------------------------------------

def test_manual_flow(win):
    win.manual_var.set(True)
    win._on_manual_toggled()
    win.start_acquisition()
    assert win._is_running
    # suggestion shown AND generated at once: no key to press
    assert float(win.manual_gradient_var.get()) == pytest.approx(win.controller.current_gradient)
    assert [f.name for f in win.pulseq_dir.iterdir()] == ["pns_pulse.seq"]
    assert _state(win.stim_yes_button) == "normal"
    assert _state(win.manual_entry) == "normal"
    assert "200.0" in win.manual_limit_var.get()
    assert _state(win.manual_check) == "normal"          # can be toggled while running

    # out of range: red message, no file, buttons still off
    win.manual_gradient_var.set("250")
    win._apply_manual_gradient()
    assert "hardware limit" in win.manual_error_var.get()
    assert list(win.pulseq_dir.iterdir()) == []
    assert _state(win.stim_yes_button) == "disabled"

    # valid value: file created, buttons on, entry locked
    win.manual_gradient_var.set("42,5")                  # comma accepted
    win._apply_manual_gradient()
    assert win.manual_error_var.get() == ""
    assert [f.name for f in win.pulseq_dir.iterdir()] == ["pns_pulse.seq"]
    assert _state(win.stim_yes_button) == "normal"
    assert _state(win.manual_entry) == "normal"            # value can still be changed

    win._record_response(True)
    assert win.controller.gradient_values == [42.5]
    history = win._load_history()
    assert history[-1]["gradient_mT_m"] == pytest.approx(42.5)
    # next pulse: generated at once with the new suggestion
    assert _state(win.stim_yes_button) == "normal"
    assert float(win.manual_gradient_var.get()) == pytest.approx(win.controller.current_gradient)
    assert _state(win.manual_entry) == "normal"

    win.stop_acquisition()
    assert _state(win.manual_entry) == "disabled"
    assert win.manual_error_var.get() == ""


def test_manual_refused_in_forbidden_band(win):
    win.manual_var.set(True)
    win._on_manual_toggled()
    win.start_acquisition()
    # simulate a forbidden rise time reaching the controller (UI blocks it earlier)
    win.controller.tau_us = 200
    win.manual_gradient_var.set("10")
    win._apply_manual_gradient()
    assert "forbidden" in win.manual_error_var.get()
    assert list(win.pulseq_dir.iterdir()) == []
    assert _state(win.stim_yes_button) == "disabled"


def test_manual_disabled_in_auto_mode(win):
    win.manual_var.set(True)
    win._on_manual_toggled()
    win.auto_var.set(True)
    win._on_auto_toggled()
    assert win.manual_var.get() is False
    assert _state(win.manual_check) == "disabled"
    win.auto_var.set(False)
    win._on_auto_toggled()
    assert _state(win.manual_check) == "normal"


def test_model_mode_unchanged(win):
    _model_mode(win)
    win.start_acquisition()
    assert _state(win.stim_yes_button) == "normal"
    assert _state(win.manual_entry) == "disabled"
    assert [f.name for f in win.pulseq_dir.iterdir()] == ["pns_pulse.seq"]


# ----------------------------------------------------------------------
# Step 3: no "send" message, no Apply button, big buttons
# ----------------------------------------------------------------------

def test_manual_gradient_by_default(win):
    assert win.manual_var.get() is True
    win.deiconify()
    win.update()
    assert win.manual_frame.winfo_manager() == "pack"     # shown at launch
    win.start_acquisition()
    # the suggestion is shown and its pulse generated, no key to press
    assert float(win.manual_gradient_var.get()) == pytest.approx(win.controller.current_gradient)
    assert [f.name for f in win.pulseq_dir.iterdir()] == ["pns_pulse.seq"]
    assert _state(win.stim_yes_button) == "normal"


def test_typed_value_applied_without_enter(win):
    import time
    win.start_acquisition()
    win.manual_gradient_var.set("55")                     # as if typed
    # the previous pulse is withdrawn at once: nothing can be played or answered
    assert win.controller.current_gradient is None
    assert list(win.pulseq_dir.iterdir()) == []
    assert _state(win.stim_yes_button) == "disabled"
    deadline = time.monotonic() + 5
    while win._manual_apply_job is not None and time.monotonic() < deadline:
        win.update()
        time.sleep(0.02)
    assert win.controller.current_gradient == 55
    assert [f.name for f in win.pulseq_dir.iterdir()] == ["pns_pulse.seq"]
    assert _state(win.stim_yes_button) == "normal"
    # a refused typed value leaves no pulse at all
    win.manual_gradient_var.set("")
    win._flush_manual_edit()
    assert "number" in win.manual_error_var.get()
    assert list(win.pulseq_dir.iterdir()) == []
    assert _state(win.stim_yes_button) == "disabled"


def test_no_apply_button_nor_pulse_message(win):
    assert not hasattr(win, "send_message_var")
    assert not hasattr(win, "manual_apply_button")
    for widget in _all_widgets(win):
        try:
            text = str(widget.cget("text"))
        except tk.TclError:
            continue
        assert text != "Apply"
        assert "send the gradient pulse" not in text.lower()
    # Enter (main and keypad) applies the value
    assert win.manual_entry.bind("<Return>")
    assert win.manual_entry.bind("<KP_Enter>")


def test_enter_key_applies_manual_gradient(win):
    win.deiconify()
    win.start_acquisition()
    win.update()
    win.manual_gradient_var.set("30")
    win.manual_entry.focus_force()
    win.update()
    win.manual_entry.event_generate("<Return>")
    win.update()
    assert win.controller.current_gradient == 30
    assert [f.name for f in win.pulseq_dir.iterdir()] == ["pns_pulse.seq"]
    assert _state(win.stim_yes_button) == "normal"


def test_response_buttons_are_big(win):
    style = mw.ttk.Style(win)
    for button in (win.stim_yes_button, win.stim_no_button):
        assert str(button.cget("style")) == "Response.TButton"
        assert int(str(button.cget("width"))) >= 16
        assert button.grid_info()["sticky"] == "nesw"
    font = style.lookup("Response.TButton", "font")
    assert "16" in str(font) and "bold" in str(font)
    assert _state(win.stim_yes_button) == "disabled"      # nothing safe ready yet
    win.deiconify()
    win.update()
    assert win.stim_yes_button.winfo_height() > 40


def test_auto_mode_model_chooses(win):
    win.auto_var.set(True)
    win._on_auto_toggled()
    win.start_acquisition()
    assert win._auto_planner is not None
    assert _state(win.manual_check) == "disabled"
    assert _state(win.manual_entry) == "disabled"
    assert _state(win.stim_yes_button) == "normal"        # model proposed a safe pulse
    win._record_response(False)
    win.abort_auto_session()
    assert _state(win.manual_check) == "normal" or win.auto_var.get()


def test_manual_widgets_shown_only_when_checked(win):
    win.deiconify()
    win.update()
    assert win.manual_frame.winfo_manager() == "pack"     # shown by default
    assert win.manual_entry.winfo_ismapped()
    _model_mode(win)
    win.update()
    assert not win.manual_frame.winfo_manager()
    assert not win.manual_entry.winfo_ismapped()
    win.manual_var.set(True)
    win._on_manual_toggled()
    win.update()
    assert win.manual_frame.winfo_manager() == "pack"
    # still placed above the response buttons
    assert win.manual_frame.winfo_rooty() < win.stim_yes_button.winfo_rooty()


def test_response_buttons_visible_on_small_screen(win):
    win.deiconify()
    win.geometry("1280x690+0+0")                          # 1280x720 screen, maximised
    win.manual_var.set(True)
    win._on_manual_toggled()
    win.update()
    bottom = win.stim_yes_button.winfo_rooty() + win.stim_yes_button.winfo_height()
    panel = win.stim_yes_button.master.master.master      # Parameters LabelFrame
    assert bottom <= panel.winfo_rooty() + panel.winfo_height()
    assert win.stim_yes_button.winfo_height() > 40



def test_switch_to_manual_mid_series(win):
    """Start in model mode, then choose the gradient freely within the series."""
    _model_mode(win)
    win.start_acquisition()
    proposed = win.controller.current_gradient
    win._record_response(False)
    win.manual_var.set(True)
    win._on_manual_toggled()
    # the pulse already proposed by the model stays ready, pre-filled
    assert _state(win.stim_yes_button) == "normal"
    assert float(win.manual_gradient_var.get()) == pytest.approx(win.controller.current_gradient, abs=0.05)
    assert _state(win.manual_entry) == "normal"
    # user overrides it with a value of their choice
    win.manual_gradient_var.set("123")
    win._apply_manual_gradient()
    assert win.controller.current_gradient == 123
    win._record_response(True)
    assert win.controller.gradient_values == [proposed, 123]
    # out of range value: refused, no pulse ready, no file
    win.manual_gradient_var.set("500")
    win._apply_manual_gradient()
    assert "hardware limit" in win.manual_error_var.get()
    assert _state(win.stim_yes_button) == "disabled"
    assert list(win.pulseq_dir.iterdir()) == []
    # back to the model: it proposes the next pulse immediately
    win.manual_var.set(False)
    win._on_manual_toggled()
    assert win.controller.current_gradient is not None
    assert _state(win.stim_yes_button) == "normal"
    assert [f.name for f in win.pulseq_dir.iterdir()] == ["pns_pulse.seq"]


def test_visual_cue_on_by_default(tmp_path, win):
    assert win.cue_var.get() is True
    assert _state(win.cue_delay_spinbox) == "normal"
    _model_mode(win)
    win.start_acquisition()
    from pns_interface.core.seq_validator import parse_seq
    parsed = parse_seq(win.pulseq_dir / "pns_pulse.seq")
    assert parsed.n_triggers == 1 and parsed.lead_in_s == pytest.approx(1.0)


def test_visual_cue_option(win):
    from pns_interface.core.seq_validator import parse_seq
    win.cue_var.set(True)
    win.cue_delay_var.set(1.2)
    win._on_cue_toggled()
    _model_mode(win)
    win.start_acquisition()
    assert win.controller.cue_delay_s == pytest.approx(1.2)
    assert _state(win.cue_check) == "disabled"            # fixed during an acquisition
    parsed = parse_seq(win.pulseq_dir / "pns_pulse.seq")
    assert parsed.n_triggers == 1 and parsed.lead_in_s == pytest.approx(1.2)
    win.stop_acquisition()
    assert _state(win.cue_check) == "normal"

    win.cue_delay_var.set(20)                             # out of range: refuses to start
    win.start_acquisition()
    assert not win._is_running
    win.cue_var.set(False)
    win._on_cue_toggled()
    win.start_acquisition()
    assert win.controller.cue_delay_s is None


# ----------------------------------------------------------------------
# Shift (mm): names the summary file, fixed during an acquisition
# ----------------------------------------------------------------------

def test_shift_in_summary_file_name(win):
    import re
    win.subject_id_var.set("pnsb3_004")
    win.tau_var.set(370)
    win.shift_var.set("20")
    _model_mode(win)
    win.start_acquisition()
    assert _state(win.shift_entry) == "disabled"          # fixed during an acquisition
    assert re.fullmatch(
        r"subject_pnsb3_004_risetime_370\.0_axis_\[1\.0, 0\.0, 0\.0\]_shift_20mm_\d{8}_\d{6}\.txt",
        win._autosave_path.name)
    win._autosave_summary()
    assert "Shift: 20 mm" in win._autosave_path.read_text(encoding="utf-8")
    win.stop_acquisition()
    assert _state(win.shift_entry) == "normal"


def test_shift_values(win):
    for typed, expected in (("", 0.0), ("0", 0.0), ("-12.5", -12.5), ("15mm", 15.0), ("7,5", 7.5)):
        win.shift_var.set(typed)
        assert win._shift_mm() == expected


def test_invalid_shift_refuses_to_start(win):
    win.shift_var.set("abc")
    _model_mode(win)
    win.start_acquisition()
    assert win.controller.current_gradient is None
    assert not (win.pulseq_dir / "pns_pulse.seq").exists()


def test_strength_duration_plot_follows_shift(win):
    _model_mode(win)
    win.subject_id_var.set("S1")
    win.shift_var.set("20")
    win.start_acquisition()
    win._record_response(True)
    win.stop_acquisition()
    assert [r["shift_mm"] for r in win._load_history()] == [20.0]
    assert "shift 20 mm" in str(win.sd_frame.cget("text"))
    win.shift_var.set("0")                                # other position: no data
    assert win._load_history() == []
    assert "shift 0 mm" in str(win.sd_frame.cget("text"))
    win.shift_var.set("abc")                              # invalid: last acquisition's shift
    assert win._plot_shift_mm() == 20.0


# ----------------------------------------------------------------------
# Run settings locked from Start to Stop; export failure; ceiling shown
# ----------------------------------------------------------------------
def test_run_settings_locked_during_run(win):
    _model_mode(win)
    locked = [win.max_pulses_spinbox, win.precision_spinbox, win.subject_entry, *win.axis_entries,
              win.pulseq_folder_entry, win.pulseq_browse_button, win.save_folder_entry,
              win.save_browse_button, win.tau_spinbox, win.shift_entry, win.cue_check,
              win.harmonic_toggle_button]
    assert all(_state(w) == "normal" for w in locked)
    win.start_acquisition()
    assert all(_state(w) == "disabled" for w in locked)
    assert _state(win.manual_check) == "normal"            # manual gradient stays available
    win.stop_acquisition()
    assert all(_state(w) == "normal" for w in locked)


def test_export_failure_disables_responses(win, monkeypatch):
    _model_mode(win)
    win.start_acquisition()
    assert _state(win.stim_yes_button) == "normal"
    stale = win.pulseq_dir / "pns_pulse.seq"
    assert stale.exists()

    def failing_save(*a, **k):
        raise mw.PulseqExportError("simulated failure")
    from pns_interface.core import acquisition as acq_mod
    monkeypatch.setattr(acq_mod, "save_pns_sequence", failing_save)
    win._record_response(False)                            # next pulse: export fails
    assert _state(win.stim_yes_button) == "disabled"
    assert _state(win.stim_no_button) == "disabled"
    assert not stale.exists()
    assert win.controller.current_gradient is None
    assert not win._is_running
    assert "EXPORT FAILED" in win.gradient_label_var.get()


def test_manual_limit_follows_first_stimulation(win):
    win.manual_var.set(True)
    win._on_manual_toggled()
    win.start_acquisition()
    win.manual_gradient_var.set("60")
    win._apply_manual_gradient()
    win._record_response(True)
    assert "80.0" in win.manual_limit_var.get()
    win.manual_gradient_var.set("85")
    win._apply_manual_gradient()
    assert "first stimulation" in win.manual_error_var.get()
    assert _state(win.stim_yes_button) == "disabled"
    win.stop_acquisition()
