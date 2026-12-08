"""Visual cue for PNS experiments (anti-startle), to run in PsychoPy.

Chain: the scanner plays the .seq -> its first block sends an output trigger
(enable "Visual cue trigger" in the GUI) -> the trigger box turns it into a
key press -> this script shows a white ring around the fixation cross ->
the test waveform
starts `Delay before pulse` seconds later (set in the GUI, ~1 s).

Run it in PsychoPy Standalone (Coder view, Run button) on the laptop
connected to the trigger box and to the projector, BEFORE the session.

On Windows, keys are read system-wide (GetAsyncKeyState): the trigger is
seen even when the cue window does not have the keyboard focus (e.g. full
screen on the projector). The script also brings the cue window to the
front, so that the trigger key is not typed into another window (such as
the Coder editor). Press Escape to quit.

Test without scanner: press the trigger key yourself.
"""

import csv
import sys
import time
from datetime import datetime
from pathlib import Path

from psychopy import core, visual
from psychopy.hardware import keyboard

# --- settings (adapt to your setup) ---------------------------------------
TRIGGER_KEY = "="          # key sent for each scanner trigger: "=" with the
                           # Martinos "Button Box & Trigger Interface"
                           # ("Trigger Enable" switch ON; "5" is a finger button)
SCREEN = 1                 # 0 = main display, 1 = second display (projector)
FULLSCREEN = True
CIRCLE_RADIUS = 0.12       # ring radius, in screen-height units
RING_WIDTH = 0.012         # ring thickness, in screen-height units
CROSS_SIZE = 0.05          # fixation cross (centre of the ring), screen-height units
CROSS_COLOR = "white"      # fixation cross, always shown
RING_COLOR = "white"       # ring, shown only after a trigger
CUE_HOLD_S = 2.5           # how long the ring stays on after a trigger:
                           # cover the delay (~1 s) + the waveform + margin
BACKGROUND = "black"
LOG_DIR = Path.home() / "pns_cue_logs"   # one CSV of trigger times per run
# ---------------------------------------------------------------------------


class GlobalKeys:
    """Key presses seen system-wide, without window focus (Windows only).
    Polls every ~1 ms; a press is a key going down (or a tap shorter than
    one poll, seen through the "pressed since last call" bit)."""

    def __init__(self, names):
        import ctypes
        self._user32 = ctypes.windll.user32
        ctypes.windll.winmm.timeBeginPeriod(1)        # 1 ms sleep resolution
        self._codes = {name: self._vk_codes(name) for name in names}
        self._was_down = {}
        self.clear()

    @staticmethod
    def _vk_codes(name):
        if name == "escape":
            return [0x1B]
        if len(name) == 1 and name.isdigit():
            return [ord(name), 0x60 + int(name)]      # top row and keypad
        if len(name) == 1:
            if name == "=":
                return [0xBB]                         # "=+" key (US and AZERTY)
            vk = self._user32.VkKeyScanW(ord(name)) & 0xFF   # current layout
            if vk != 0xFF:
                return [vk]
        raise ValueError(f"unsupported key: {name!r}")

    def clear(self):
        """Forget presses made so far (e.g. while the ring is shown)."""
        for codes in self._codes.values():
            for vk in codes:
                state = self._user32.GetAsyncKeyState(vk)
                self._was_down[vk] = bool(state & 0x8000)

    def wait(self):
        """Block until one of the keys is pressed; return its name."""
        while True:
            for name, codes in self._codes.items():
                for vk in codes:
                    state = self._user32.GetAsyncKeyState(vk)
                    down = bool(state & 0x8000)
                    was_down = self._was_down[vk]
                    self._was_down[vk] = down
                    if (down and not was_down) or (state & 0x0001 and not down and not was_down):
                        return name
            time.sleep(0.001)


class FocusKeys:
    """Other systems: PsychoPy keyboard (may need the window focus)."""

    def __init__(self, names, clock):
        self._names = list(names)
        self._kb = keyboard.Keyboard(clock=clock)

    def clear(self):
        self._kb.clearEvents()

    def wait(self):
        keys = self._kb.waitKeys(keyList=self._names, waitRelease=False)
        return keys[0].name


def bring_to_front(win):
    """Give the cue window the keyboard focus (Windows refuses a plain
    request from a background process; a tap on Alt lifts that lock)."""
    try:
        win.winHandle.activate()
        if sys.platform == "win32":
            import ctypes
            user32 = ctypes.windll.user32
            hwnd = win.winHandle._hwnd
            if user32.GetForegroundWindow() != hwnd:
                user32.keybd_event(0x12, 0, 0, 0)       # Alt down
                user32.SetForegroundWindow(hwnd)
                user32.keybd_event(0x12, 0, 2, 0)       # Alt up
            return user32.GetForegroundWindow() == hwnd
    except Exception:
        pass
    return None


def available_screens():
    """Number of displays Windows reports (projector in "Extend" mode = 2)."""
    try:
        import pyglet
        return len(pyglet.canvas.get_display().get_screens())
    except Exception:          # unknown: trust SCREEN
        return None


def main():
    screen = SCREEN
    n_screens = available_screens()
    print(f"Displays found: {n_screens}")
    if n_screens is not None and screen >= n_screens:
        print(f"WARNING: SCREEN = {SCREEN} does not exist; using screen 0. "
              "Projector plugged in? Press Windows + P and choose 'Extend'.")
        screen = 0

    win = visual.Window(fullscr=FULLSCREEN, screen=screen, color=BACKGROUND,
                        units="height", allowGUI=False,
                        checkTiming=False)   # no frame-rate measurement at start-up
    focused = bring_to_front(win)
    # Empty ring with a fixation cross at its centre. The ring is a coloured
    # disc covered by a background-coloured one, so its thickness is in
    # screen-height units (a line width would be in pixels).
    ring = visual.Circle(win, radius=CIRCLE_RADIUS, edges=128,
                         fillColor=RING_COLOR, lineColor=None, units="height")
    hole = visual.Circle(win, radius=CIRCLE_RADIUS - RING_WIDTH, edges=128,
                         fillColor=BACKGROUND, lineColor=None, units="height")
    cross = visual.ShapeStim(win, vertices="cross", size=CROSS_SIZE,
                             fillColor=CROSS_COLOR, lineColor=None, units="height")
    clock = core.Clock()
    names = [TRIGGER_KEY, "escape"]
    keys = GlobalKeys(names) if sys.platform == "win32" else FocusKeys(names, clock)
    if focused is False:
        print("NOTE: the cue window is not in front. Click on it once (move the "
              "mouse onto the projector), otherwise the trigger key is also typed "
              "into the window in front.")
    print(f"Cue window on screen {screen}. Press '{TRIGGER_KEY}' to test, Escape to quit.")

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"cue_{datetime.now():%Y%m%d_%H%M%S}.csv"
    with open(log_path, "w", newline="") as log_file:
        log = csv.writer(log_file)
        log.writerow(["trigger_index", "trigger_time_s", "ring_onset_s"])

        def show(with_ring):
            if with_ring:
                ring.draw()
                hole.draw()
            cross.draw()
            win.flip()

        show(False)                               # rest: fixation cross only
        keys.clear()
        n = 0
        while True:
            if keys.wait() == "escape":
                break
            trigger_time = clock.getTime()
            show(True)                            # ring as soon as possible
            n += 1
            print(f"Trigger {n}: ring shown")
            log.writerow([n, f"{trigger_time:.4f}", f"{clock.getTime():.4f}"])
            log_file.flush()
            core.wait(CUE_HOLD_S)
            keys.clear()                          # ignore triggers during the hold
            show(False)

    print(f"Log: {log_path}")
    win.close()
    core.quit()


if __name__ == "__main__":
    main()
