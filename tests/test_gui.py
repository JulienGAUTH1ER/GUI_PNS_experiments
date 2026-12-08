"""GUI scenarios driven on the real Tk main window (skipped if no display)."""

import pytest

tk = pytest.importorskip("tkinter")
pytest.importorskip("pypulseq")

from pns_interface.config.settings import AppSettings  # noqa: E402
from pns_interface.gui import main_window as mw  # noqa: E402

SEND_MESSAGE = "Please send the gradient pulse"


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


def _send_message(win):
    return win.send_message_var.get() if hasattr(win, "send_message_var") else ""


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
    # pre-filled with the suggestion, nothing generated yet, buttons off
    assert float(win.manual_gradient_var.get()) > 0
    assert list(win.pulseq_dir.iterdir()) == []
    assert _state(win.stim_yes_button) == "disabled"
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
    # next pulse: waiting for a new manual value again
    assert _state(win.stim_yes_button) == "disabled"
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
    win.start_acquisition()
    assert _state(win.stim_yes_button) == "normal"
    assert _state(win.manual_entry) == "disabled"
    assert [f.name for f in win.pulseq_dir.iterdir()] == ["pns_pulse.seq"]


# ----------------------------------------------------------------------
# Step 3: green message + big buttons
# ----------------------------------------------------------------------

def test_send_message_after_each_response(win):
    win.start_acquisition()
    assert _send_message(win) == ""                       # no response yet
    for i, answer in enumerate((False, True, False)):
        win._record_response(answer)
        assert _send_message(win) == SEND_MESSAGE, i
    assert win.send_message_label.cget("fg") == "#1b8a2f"
    win._record_response(False)                           # 4th = max pulses -> finished
    assert not win._is_running
    assert _send_message(win) == ""


def test_send_message_cleared_on_stop(win):
    win.start_acquisition()
    win._record_response(False)
    assert _send_message(win) == SEND_MESSAGE
    win.stop_acquisition()
    assert _send_message(win) == ""


def test_send_message_manual_only_once_pulse_is_safe(win):
    win.manual_var.set(True)
    win._on_manual_toggled()
    win.start_acquisition()
    win.manual_gradient_var.set("30")
    win._apply_manual_gradient()
    assert _send_message(win) == ""                       # first pulse: no response yet
    win._record_response(False)
    assert _send_message(win) == ""                       # waiting for the next value
    win.manual_gradient_var.set("999")
    win._apply_manual_gradient()
    assert _send_message(win) == ""                       # refused: nothing to send
    win.manual_gradient_var.set("35")
    win._apply_manual_gradient()
    assert _send_message(win) == SEND_MESSAGE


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


def test_auto_mode_model_chooses_and_message_shown(win):
    win.auto_var.set(True)
    win._on_auto_toggled()
    win.start_acquisition()
    assert win._auto_planner is not None
    assert _state(win.manual_check) == "disabled"
    assert _state(win.manual_entry) == "disabled"
    assert _state(win.stim_yes_button) == "normal"        # model proposed a safe pulse
    win._record_response(False)
    assert _send_message(win) == SEND_MESSAGE
    win.abort_auto_session()
    assert _send_message(win) == ""
    assert _state(win.manual_check) == "normal" or win.auto_var.get()


def test_manual_widgets_shown_only_when_checked(win):
    win.deiconify()
    win.update()
    assert not win.manual_frame.winfo_manager()           # hidden by default
    assert not win.manual_entry.winfo_ismapped()
    win.manual_var.set(True)
    win._on_manual_toggled()
    win.update()
    assert win.manual_frame.winfo_manager() == "pack"
    assert win.manual_entry.winfo_ismapped()
    win.manual_var.set(False)
    win._on_manual_toggled()
    win.update()
    assert not win.manual_frame.winfo_manager()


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
    assert _send_message(win) == SEND_MESSAGE
    win._record_response(True)
    assert win.controller.gradient_values == [proposed, 123]
    # out of range value: refused, no pulse ready, no file
    win.manual_gradient_var.set("500")
    win._apply_manual_gradient()
    assert "hardware limit" in win.manual_error_var.get()
    assert _state(win.stim_yes_button) == "disabled"
    assert list(win.pulseq_dir.iterdir()) == []
    assert _send_message(win) == ""
    # back to the model: it proposes the next pulse immediately
    win.manual_var.set(False)
    win._on_manual_toggled()
    assert win.controller.current_gradient is not None
    assert _state(win.stim_yes_button) == "normal"
    assert [f.name for f in win.pulseq_dir.iterdir()] == ["pns_pulse.seq"]


def test_visual_cue_option(win):
    from pns_interface.core.seq_validator import parse_seq
    win.cue_var.set(True)
    win.cue_delay_var.set(1.2)
    win._on_cue_toggled()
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
