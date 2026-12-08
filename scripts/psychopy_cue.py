"""Visual cue for PNS experiments (anti-startle), to run in PsychoPy.

Chain: the scanner plays the .seq -> its first block sends an output trigger
(enable "Visual cue trigger" in the GUI) -> the trigger box turns it into a
key press -> this script turns the white circle GREEN -> the test waveform
starts `Delay before pulse` seconds later (set in the GUI, ~1 s).

Run it in PsychoPy Standalone (Coder view, Run button) on the laptop
connected to the trigger box and to the projector, BEFORE the session.
This window must keep the keyboard focus. Press Escape to quit.

Test without scanner: press the trigger key yourself.
"""

import csv
from datetime import datetime
from pathlib import Path

from psychopy import core, event, visual

# --- settings (adapt to your setup) ---------------------------------------
TRIGGER_KEY = "5"          # key sent by the trigger box for each trigger
SCREEN = 1                 # 0 = main display, 1 = second display (projector)
FULLSCREEN = True
CIRCLE_RADIUS = 0.12       # in screen-height units
GREEN_HOLD_S = 2.5         # how long the circle stays green after a trigger:
                           # cover the delay (~1 s) + the waveform + margin
REST_COLOR = "white"
CUE_COLOR = "green"        # avoid red
BACKGROUND = "black"
LOG_DIR = Path.home() / "pns_cue_logs"   # one CSV of trigger times per run
# ---------------------------------------------------------------------------


def main():
    win = visual.Window(fullscr=FULLSCREEN, screen=SCREEN, color=BACKGROUND,
                        units="height", allowGUI=False)
    circle = visual.Circle(win, radius=CIRCLE_RADIUS, edges=128,
                           fillColor=REST_COLOR, lineColor=REST_COLOR)
    clock = core.Clock()

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"cue_{datetime.now():%Y%m%d_%H%M%S}.csv"
    with open(log_path, "w", newline="") as log_file:
        log = csv.writer(log_file)
        log.writerow(["trigger_index", "trigger_time_s", "green_onset_s"])

        def show(color):
            circle.fillColor = color
            circle.lineColor = color
            circle.draw()
            win.flip()

        show(REST_COLOR)
        event.clearEvents()
        n = 0
        while True:
            keys = event.waitKeys(keyList=[TRIGGER_KEY, "escape"], timeStamped=clock)
            if any(key == "escape" for key, _ in keys):
                break
            trigger_time = keys[0][1]
            show(CUE_COLOR)                       # green as soon as possible
            n += 1
            log.writerow([n, f"{trigger_time:.4f}", f"{clock.getTime():.4f}"])
            log_file.flush()
            core.wait(GREEN_HOLD_S)
            event.clearEvents()                   # ignore triggers during the hold
            show(REST_COLOR)

    win.close()
    core.quit()


if __name__ == "__main__":
    main()
