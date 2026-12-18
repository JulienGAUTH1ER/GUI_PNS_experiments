# Changelog

## Unreleased

### Added
- "Shift :" field (mm, default 0) next to the gradient axis, e.g. for
  measurements with the subject shifted along z. It is written in the summary
  file name (`..._axis_[1.0, 0.0, 0.0]_shift_20mm_<date>_<time>.txt`) and in
  its header, and is fixed during an acquisition. It does not change the
  sequence.
- `pns_history.csv` has a new `shift_mm` column. Existing files are migrated
  when first opened (older rows get `shift_mm = 0`). The strength-duration plot
  shows only the pulses at the current shift, given in its title.
- Visual cue (anti-startle). Optionally, each `.seq` starts with a digital
  output trigger (`ext1`) and a programmable delay (default 1 s, 0.1-10 s)
  before the test waveform. GUI option "Visual cue trigger" with "Delay before
  pulse (s)". New PsychoPy script `scripts/psychopy_cue.py`: a white circle
  turns green on each trigger.
- `seq_validator` accepts this lead-in only: output triggers, in gradient-free
  blocks, before the waveform. Any other extension, input triggers, RF and ADC
  are rejected. The spectrum is now normalised by the duration of the gradient
  train, so a silent lead-in or tail cannot dilute the amplitudes.

### Changed
- Manual gradient capped at the first stimulating gradient of the acquisition
  + 20 mT/m (shown in the limit next to the field; refused above it).
- All run settings (max pulses, precision, subject ID, gradient axis, Pulseq and
  save folders, with tau, shift, cue and harmonic blocking as before) are locked
  from Start to Stop. Manual gradient stays available.
- Full spectral validation (fundamental + harmonics) of every `.seq` is now
  mandatory. With Harmonic blocking OFF, rise times are no longer excluded for
  their harmonics, but a sequence whose harmonics exceed a limit is rejected
  (it used to be exported with a warning).
- An export failure leaves no pulse ready: the previous `.seq` is removed, the
  response buttons are disabled and the acquisition is ended (a response could
  previously be recorded for the new gradient while the old file stayed).
- A threshold estimated from only "No" (or only "Yes") responses is reported as
  UNDETERMINED (summary, status line, threshold plot), not as the middle of the
  tested range.
- Default folders: Pulseq folder
  `C:/Program Files/Siemens/Numaris/Mars/MriCustomer/CustomerSeq/pulseq`, save
  folder `C:/Temp/bastien/` (were `Pulseq_files/` and `Saved_files/` next to the
  repository).
- PsychoPy cue: a fixation cross is shown at rest; an empty white ring
  appears around it on each trigger (replaces the circle turning green).
  The trigger key is "=" (Martinos trigger interface), read system-wide so
  the cue window needs no keyboard focus.
- "Visual cue trigger" is ticked at every launch.
- "Manual gradient" is ticked by default, so the gradient field is shown at
  launch. Each pulse is generated at once with the model's suggestion; a typed
  value replaces it automatically, without Enter. The "Apply" button is
  removed. While a value is being typed, the previous pulse is withdrawn (file
  removed, response buttons disabled).
- The green "Please send the gradient pulse" message is removed.
- After the first felt stimulation, the exploration makes a single 10 mT/m
  step (instead of two). The safety ceiling for model-proposed gradients is now
  the first felt stimulation + 10 mT/m (was + 20).

## 2026-12-07

### Added
- Manual gradient. The operator can type the gradient of each pulse, pre-filled
  with the model's suggestion, and can switch it on or off in the middle of a
  series. Manual gradients go through the same safeguards: range, forbidden
  rise time, harmonic ceiling, then `validate_seq_file`. A refused value creates
  no file. Not available in Auto rise time mode.
- A green "Please send the gradient pulse" message after each response, once the
  next safe pulse is ready.
- Tests for the axis-dependent limit, the manual gradient and real-Tk GUI
  scenarios.

### Changed
- The hardware limit now applies per physical channel:
  `max_gradient_for_tau(tau, axis)` divides the channel limit by the largest
  axis weight. Plots, clamp, model, export and forbidden-rise-time checks follow
  the selected axis.
- Response buttons are larger.
- The Parameters panel keeps its height on small or full screens, so the
  response buttons stay visible.
- The manual-gradient field is shown only when "Manual gradient" is ticked.
- The strength-duration plot is now top-right and the logistic fit
  bottom-right.
- Repository restructured: one copy of the code at the root, README,
  CHANGELOG, requirements and `.gitignore`. Zipped snapshots removed; they
  remain in the git history.

## Earlier versions
- 2026-12-02: chronaxie / rheobase formulation.
- 2026-11-29: corrections proposed by Wissal (v4).
- 2026-11-23: v1.4.
- 2026-08-28: v1.3.
- 2026-08-26: v1.1, v1.0.
- 2026-08-25: MVP of the GUI.
