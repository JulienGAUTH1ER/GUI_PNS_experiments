# GUI PNS Experiments

Tkinter interface to measure the **peripheral nerve stimulation (PNS) threshold**
of MRI gradient pulses. For each pulse, the software generates a Pulseq (`.seq`)
trapezoid train, checks it against the scanner's forbidden frequency bands, and
records the subject's response ("Stimulation felt" / "No stimulation"). A
logistic model is fitted to the responses to estimate the threshold, and the
thresholds measured at several rise times give the strength-duration curve
(rheobase / chronaxie).

## Features

- **Adaptive acquisition**: ascending exploration sweep, then convergence
  towards the 50 % stimulation point (maximum-likelihood logistic fit,
  bootstrap uncertainty).
- **Manual gradient** (on by default): each pulse is generated at once with the
  model's suggestion, shown in the gradient field. Typing another value replaces
  it automatically (no key to press): the previous pulse is withdrawn as soon as
  the field changes, and the new one is generated after a short pause. It can be
  switched off (the model then chooses) or on again in the middle of a series,
  and goes through the same safeguards as a model-proposed gradient.
- **Auto rise time**: rise times chosen automatically (150 / 400 us, then
  search and dichotomy) to build the strength-duration curve.
- **Axis-aware hardware limit**: 200 mT/m and 900 T/m/s apply *per physical
  channel*, so the maximum gradient magnitude depends on the axis
  (200 mT/m on X, 282.8 on [1,1,0], 346.4 on [1,1,1]).
- **Visual cue (anti-startle)**: optionally, each `.seq` starts with an output
  trigger followed by a programmable delay (default 1 s) before the test
  waveform. Through the trigger box, PsychoPy shows a white ring around a
  fixation cross just before the stimulation (`scripts/psychopy_cue.py`).
- **Live plots**: strength-duration curve with forbidden zones, logistic fit,
  convergence of the threshold estimate, and a spectrum window.
- **Autosave**: pulse history (`pns_history.csv`, with the shift in mm) and
  acquisition summary. The strength-duration curve shows the current subject,
  axis and shift only.

## Safety

Two independent safeguards protect the subject. No pulse can bypass them.

1. **Parameter check** (`core/hardware.py`): rejects rise times whose
   fundamental falls in a forbidden band, and (with *Harmonic blocking* ON)
   also rise times whose harmonics would exceed a band limit at the maximum
   gradient; it then caps the manual gradient at the harmonic ceiling.
2. **File check** (`core/seq_validator.py`), **mandatory**: re-reads the `.seq`
   that would actually be played and checks its full spectrum (fundamental and
   every harmonic) against the band limits, whatever the *Harmonic blocking*
   state. A rejected sequence never creates a file in the Pulseq folder.

Every gradient (proposed or manual) is also clamped to the hardware limit for
the current rise time and axis. Once a stimulation has been felt, a proposed
gradient may not exceed the first stimulating gradient of the acquisition by
more than 10 mT/m, and a manual gradient by more than 20 mT/m.

If the `.seq` file of a new gradient cannot be written (export failure), no
pulse is ready: the previous file is removed from the Pulseq folder, the
response buttons are disabled and the acquisition is ended (data recorded so
far are kept).

## Installation

Requires Python 3.10+ with Tkinter (on some Linux distributions:
`sudo apt install python3-tk`).

```bash
git clone https://github.com/JulienGAUTH1ER/GUI_PNS_experiments.git
cd GUI_PNS_experiments
pip install -r requirements.txt
```

## Usage

```bash
python run.py
```

1. Set the rise time (tau), gradient axis, maximum number of pulses, precision,
   subject ID and **Shift** (mm, e.g. a shift along z; it only labels the
   files: `subject_<ID>_risetime_<tau>_axis_<[x, y, z]>_shift_<shift>mm_<date>_<time>.txt`).
2. Choose the **Pulseq folder** (where the scanner reads `pns_pulse.seq`) and the
   **Save folder** (history and summaries).
3. Click **Start**. With **Manual gradient** ticked (default), the pulse is
   generated with the model's suggestion, shown in the gradient field. To test
   another value, just type it: it is applied automatically (about 1 s after
   the last keystroke). Untick it to let the model choose every gradient.
4. Play the pulse on the scanner, then answer with **Stimulation felt** /
   **No stimulation**.

From **Start** to **Stop**, the settings of the run are locked (tau, axis, max
pulses, precision, subject ID, shift, folders, visual cue, harmonic blocking).
Only **Manual gradient** can be changed during a run.

When only one kind of response was recorded (e.g. no stimulation at all), the
threshold is **UNDETERMINED**: the summary, status line and threshold plot say
so instead of reporting the middle of the tested range.

### Visual cue with PsychoPy

The scanner plays the sequence, which sends a trigger to the laptop running
PsychoPy via the trigger box, which then updates the projector display.

1. In the GUI, **Visual cue trigger** is ticked by default (untick it for a
   sequence without trigger). Set **Delay before pulse (s)**
   (0.1-10 s, ~1 s recommended). Each `.seq` then starts with a digital output
   trigger (channel `ext1` by default), followed by that delay without any
   gradient, then the test waveform.
2. On the PsychoPy laptop, open `scripts/psychopy_cue.py` in PsychoPy
   (Coder view) and set `TRIGGER_KEY` (key sent by the trigger box) and
   `SCREEN` (projector). Run it before the session: a fixation cross is
   shown. A white ring appears around it when a trigger arrives, i.e. *delay*
   seconds before the stimulation, for `CUE_HOLD_S` seconds. Trigger times are logged in `~/pns_cue_logs/`.
3. Without a scanner, press the trigger key to test the display.

The second safeguard accepts only this lead-in: output triggers, in blocks
without gradient, before the waveform. Its spectrum is normalised by the
duration of the gradient train only, so the silent delay cannot dilute the
measured amplitudes.

By default, the Pulseq folder is
`C:/Program Files/Siemens/Numaris/Mars/MriCustomer/CustomerSeq/pulseq` and the
save folder is `C:/Temp/bastien/` (both created when the first file is written;
Browse changes them for the session). They hold subject data and are never
committed.

Check existing `.seq` files from the command line:

```bash
python -m pns_interface.core.seq_validator path/to/file_or_folder -v   # run from src/
python scripts/plot_sequence.py path/to/pns_pulse.seq
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The GUI tests (`tests/test_gui.py`) open a real Tk window and are skipped when
no display is available.

## Project structure

```
run.py                      launcher
src/pns_interface/
    main.py                 entry point
    config/settings.py      persisted user settings (JSON)
    core/
        acquisition.py      acquisition controller (proposal, manual gradient, safeguards)
        model.py            logistic model and next-gradient choice
        hardware.py         hardware limits, forbidden bands, harmonics (1st safeguard)
        pulseq_export.py    .seq generation with pypulseq
        seq_validator.py    spectral check of the .seq file (2nd safeguard)
        spectrum.py         spectral decomposition helpers
        auto_risetime.py    automatic rise-time planner, rheobase / chronaxie
        history.py          per-subject pulse history (CSV)
        summary.py          acquisition summary export
    gui/
        main_window.py      main window
        plots.py            lightweight Tk canvas plots
        spectrum_window.py  spectrum vs forbidden bands window
tests/                      pytest suite
scripts/plot_sequence.py    plot a .seq file with pypulseq
scripts/psychopy_cue.py     visual cue for the subject (run in PsychoPy)
```

See [CHANGELOG.md](CHANGELOG.md) for the history of changes.
