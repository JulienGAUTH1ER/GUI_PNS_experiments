"""Acquisition controller.

No GUI or timer dependency: the loop is driven step by step by the
experimenter clicking "Stimulation" / "No stimulation" for each
proposed gradient, instead of being simulated automatically.
"""

from .model import PNSModel
from .pulseq_export import save_pns_sequence, remove_pns_sequence, PulseqExportError
from .hardware import max_gradient_for_tau, forbidden_band_for_tau, harmonic_limit_for_tau, FORBIDDEN_BANDS
from .seq_validator import validate_seq_file, UnsafeSequenceError

# A gradient typed by the user may not exceed the FIRST gradient that
# stimulated during the current acquisition by more than this (mT/m).
# (The model's own proposals are capped tighter, see model.CEILING_ABOVE_FIRST_STIM.)
MANUAL_CEILING_ABOVE_FIRST_STIM = 20.0


class ManualGradientError(ValueError):
    """A gradient typed by the user was refused by the first safeguard
    (out of range, forbidden rise time, harmonic ceiling). No sequence was
    generated and no file was created."""


class AcquisitionController:

    def __init__(self, max_pulses=40, precision_percent=2.0, tau_us=400, gradient_axis=[0, 0, 0], pulseq_folder=None,
                 block_harmonics=True, cue_delay_s=None):
        self.model = PNSModel()
        # Visual cue: None = off; otherwise each .seq starts with an output
        # trigger (PsychoPy cue) followed by cue_delay_s s without gradient.
        self.cue_delay_s = cue_delay_s

        self.max_pulses = max_pulses
        self.precision_percent = precision_percent
        self.tau_us = tau_us
        self.gradient_axis = gradient_axis
        self.pulseq_folder = pulseq_folder
        # GUI's On/Off "Harmonic blocking". It only acts on the FIRST
        # safeguard: ON (default) excludes a whole rise time as soon as a
        # harmonic would exceed a band limit at the maximum gradient, and caps
        # the manual gradient at the harmonic ceiling; OFF allows such rise
        # times. In BOTH states every sequence then goes through the FULL
        # spectral validation (fundamental + harmonics, second safeguard),
        # which is mandatory: a sequence it rejects is never exported.
        self.block_harmonics = block_harmonics

        # Path of the .seq file written for the pulse currently proposed
        # (or None if no folder is configured). It is always the same file:
        # each new pulse overwrites the previous.
        self.current_pulse_seq_path = None
        # Reason of the last failed export (the pulse is then NOT ready).
        self.last_pulseq_error = None
        # Report of the second safeguard (seq_validator) for the file above.
        self.last_validation = None
        # Details of the last pulse rejected by the safeguard, so the GUI (and
        # the Spectrum window) can say WHY: {"gradient", "tau_us", "axis",
        # "report"}. None while the current pulse is accepted.
        self.last_rejection = None

        self._reset_state()

    def _reset_state(self):
        self.current_pulse = 0

        # Full history across acquisitions (used for strength-duration plot)
        self.gradient_values = []
        self.tau_values = []
        self.stimulated = []

        # Current acquisition only (used for sigmoid fit / threshold plot)
        self.acq_gradient_values = []
        self.acq_stimulated = []

        self.threshold_estimates = []
        self.threshold_std_estimates = []  # None until enough data to bootstrap

        self.model.reset()

        self.previous_threshold = None
        self.convergence_counter = 0
        self.converged = False

        self.current_gradient = None

    _KEEP = object()

    def start(self, max_pulses, precision_percent, tau_us=None, gradient_axis=None, pulseq_folder=None,
              block_harmonics=None, cue_delay_s=_KEEP):
        self.max_pulses = max_pulses
        self.precision_percent = precision_percent
        if tau_us is not None:
            self.tau_us = tau_us
        if gradient_axis is not None:
            self.gradient_axis = gradient_axis
        self.pulseq_folder = pulseq_folder
        if block_harmonics is not None:
            self.block_harmonics = block_harmonics
        if cue_delay_s is not self._KEEP:
            self.cue_delay_s = cue_delay_s
        self._reset_state()

    def max_gradient(self):
        """Largest gradient magnitude deliverable at the current rise time
        along the current axis (per-channel hardware limit)."""
        return max_gradient_for_tau(self.tau_us, self.gradient_axis)

    def is_active(self):
        return self.current_gradient is not None

    @property
    def current_threshold_std(self):
        """Latest bootstrap standard deviation of the threshold estimate,
        or None if there isn't enough data yet.
        """
        if not self.threshold_std_estimates:
            return None
        return self.threshold_std_estimates[-1]

    def is_finished(self):
        return self.current_pulse >= self.max_pulses

    def reached_max_without_stimulation(self):
        """True once the maximum gradient deliverable at this rise time has
        been tested and no pulse of the acquisition produced a stimulation:
        the threshold is out of reach at this tau, so continuing is useless.
        (The gradient sweep is ascending and ends at the maximum gradient.)
        """
        if not self.acq_gradient_values or any(self.acq_stimulated):
            return False
        g_lim = max_gradient_for_tau(self.tau_us, self.gradient_axis)
        return max(self.acq_gradient_values) >= g_lim - 1e-6

    def suggest_next_gradient(self):
        """Gradient the model would test next (clamped to the hardware limit),
        WITHOUT generating any sequence. Used to pre-fill the manual field."""
        if self.is_finished():
            return None
        gradient = self.model.choose_next_gradient(
            self.gradient_values, self.stimulated, self.current_pulse, self.tau_us,
            axis=self.gradient_axis,
        )
        # Hard guarantee, whatever the model returns: a proposed gradient never
        # exceeds the hardware limit at this rise time (nor goes below 0).
        return max(0.0, min(gradient, self.max_gradient()))

    def propose_next_gradient(self):
        """Compute and store the gradient to test next. Call this once
        per pulse, before asking the experimenter for a response.
        """
        if self.is_finished():
            return None
        return self._deliver(self.suggest_next_gradient())

    def undetermined_threshold_reason(self, gradients=None, stimulated=None):
        """None when the threshold of the acquisition can be estimated (both
        a stimulation and a non-stimulation were observed); otherwise why it
        cannot: with only one kind of response the fitted value is just the
        middle of the tested range, not a measurement. `gradients` /
        `stimulated` default to the whole current acquisition."""
        g = list(self.acq_gradient_values if gradients is None else gradients)
        s = list(self.acq_stimulated if stimulated is None else stimulated)
        if not g:
            return "no pulse recorded"
        if not any(s):
            return f"no stimulation up to {max(g):.1f} mT/m (threshold > {max(g):.1f} mT/m)"
        if all(s):
            return f"stimulation at every pulse from {min(g):.1f} mT/m (threshold < {min(g):.1f} mT/m)"
        return None

    def threshold_text(self):
        """'45.20 mT/m', or 'UNDETERMINED (<reason>)' -- for summaries and messages."""
        reason = self.undetermined_threshold_reason()
        if reason is not None:
            return f"UNDETERMINED ({reason})"
        return f"{self.model.threshold:.2f} mT/m"

    def first_stimulation_gradient(self):
        """Gradient of the first pulse of the current acquisition that
        produced a stimulation, or None if none did yet."""
        for g, s in zip(self.acq_gradient_values, self.acq_stimulated):
            if s:
                return g
        return None

    def stimulation_ceiling(self):
        """First stimulation + MANUAL_CEILING_ABOVE_FIRST_STIM, or None
        before the first stimulation of the acquisition."""
        first = self.first_stimulation_gradient()
        return None if first is None else first + MANUAL_CEILING_ABOVE_FIRST_STIM

    def manual_gradient_limit(self):
        """Largest gradient the user may type at the current tau / axis:
        the hardware limit, the first stimulation + 20 mT/m once a
        stimulation was felt, and, with harmonic blocking ON, the harmonic
        ceiling of the forbidden bands."""
        limit = self.max_gradient()
        ceiling = self.stimulation_ceiling()
        if ceiling is not None:
            limit = min(limit, ceiling)
        if self.block_harmonics:
            limit = min(limit, harmonic_limit_for_tau(self.tau_us, self.gradient_axis)[0])
        return limit

    def check_manual_gradient(self, gradient):
        """First safeguard applied to a user-chosen gradient. Returns None if
        it may be generated, else a human-readable reason."""
        try:
            gradient = float(gradient)
        except (TypeError, ValueError):
            return "the gradient must be a number"
        if not gradient > 0:
            return "the gradient must be > 0 mT/m"
        g_max = self.max_gradient()
        if gradient > g_max + 1e-9:
            return (f"{gradient:g} mT/m exceeds the hardware limit "
                    f"({g_max:.1f} mT/m at tau = {self.tau_us:g} us on axis {list(self.gradient_axis)})")
        ceiling = self.stimulation_ceiling()
        if ceiling is not None and gradient > ceiling + 1e-9:
            return (f"{gradient:g} mT/m is more than {MANUAL_CEILING_ABOVE_FIRST_STIM:g} mT/m above the "
                    f"first stimulation of this acquisition ({self.first_stimulation_gradient():.1f} mT/m): "
                    f"max {ceiling:.1f} mT/m")
        if self.block_harmonics:
            cap, band_idx, n = harmonic_limit_for_tau(self.tau_us, self.gradient_axis)
            if band_idx is not None and gradient > cap + 1e-9:
                lo, hi, _ = FORBIDDEN_BANDS[band_idx]
                return (f"{gradient:g} mT/m exceeds the harmonic ceiling: harmonic "
                        f"{n}f0 falls in the forbidden band {lo}-{hi} Hz "
                        f"(max {cap:.1f} mT/m at tau = {self.tau_us:g} us)")
        info = forbidden_band_for_tau(self.tau_us, self.gradient_axis,
                                      block_harmonics=self.block_harmonics)
        if info is not None:
            lo, hi = info["band"]
            what = "fundamental" if info["n"] == 1 else f"harmonic {info['n']}f0"
            return (f"tau = {self.tau_us:g} us is forbidden: {what} in the band "
                    f"{lo:g}-{hi:g} Hz")
        return None

    def apply_manual_gradient(self, gradient):
        """Generate the pulse for a gradient chosen by the user, with exactly
        the same safeguards as a proposed gradient. Raises ManualGradientError
        (first safeguard) or UnsafeSequenceError (second safeguard); in both
        cases no file is created and no pulse is ready (current_gradient is
        None), so the user may type another value."""
        if self.is_finished():
            return None
        reason = self.check_manual_gradient(gradient)
        if reason is not None:
            # never leave the previous pulse's file to be played instead
            self.withdraw_current_pulse()
            raise ManualGradientError(reason)
        return self._deliver(float(gradient))

    def withdraw_current_pulse(self):
        """No pulse is ready any more: forget it and remove its .seq file
        from the Pulseq folder, so it cannot be played."""
        self.current_gradient = None
        self.current_pulse_seq_path = None
        self.last_rejection = None
        if self.pulseq_folder:
            remove_pns_sequence(self.pulseq_folder)

    def _deliver(self, gradient):
        """Store `gradient` as the current pulse and generate its sequence
        (second safeguard included)."""
        # Belt and braces: whatever the caller, never above the hardware limit.
        self.current_gradient = max(0.0, min(gradient, self.max_gradient()))

        self.current_pulse_seq_path = None
        self.last_pulseq_error = None
        self.last_validation = None
        self.last_rejection = None
        if self.pulseq_folder:
            try:
                # The safeguard runs on the sequence BEFORE it is copied into
                # the Pulseq folder: a rejected pulse never creates a file.
                self.current_pulse_seq_path = save_pns_sequence(
                    self.pulseq_folder,
                    pulse_index=self.current_pulse + 1,
                    gradient_mT_per_m=self.current_gradient,
                    tau_us=self.tau_us,
                    axis=self.gradient_axis,
                    validator=self._check_sequence,
                    cue_delay_s=self.cue_delay_s,
                )
            except PulseqExportError as error:
                # The new sequence could not be written: no pulse is ready.
                # Withdraw the previous pulse's file too, so it cannot be
                # played (and answered) in place of the new gradient.
                self.current_gradient = None
                stale_removed = remove_pns_sequence(self.pulseq_folder)
                self.last_pulseq_error = str(error) + (
                    "" if stale_removed else
                    " -- WARNING: the previous .seq file could not be removed from the Pulseq folder")
                raise PulseqExportError(self.last_pulseq_error) from error
            except UnsafeSequenceError as error:
                self.last_rejection = {
                    "gradient": self.current_gradient,
                    "tau_us": self.tau_us,
                    "axis": list(self.gradient_axis),
                    "report": error.report,
                }
                # No new file was created; also withdraw the previous pulse's
                # file so a stale sequence is not played in its place.
                remove_pns_sequence(self.pulseq_folder)
                self.current_pulse_seq_path = None
                self.current_gradient = None
                raise

        return self.current_gradient

    def _check_sequence(self, path):
        """Second safeguard, mandatory whatever the harmonic-blocking state:
        re-read the sequence that would be played and check its FULL
        spectrum (fundamental and every harmonic) against the forbidden
        bands. Raises UnsafeSequenceError if it must not be delivered."""
        self.last_validation = validate_seq_file(path)
        if not self.last_validation.ok:
            raise UnsafeSequenceError(self.last_validation)

    def record_response(self, stimulated, tau_us):
        if self.current_gradient is None:
            raise RuntimeError("No gradient has been proposed yet")

        self.current_pulse += 1
        gradient = self.current_gradient

        self.gradient_values.append(gradient)
        self.tau_values.append(tau_us)
        self.stimulated.append(stimulated)

        self.acq_gradient_values.append(gradient)
        self.acq_stimulated.append(stimulated)

        g_lim = max_gradient_for_tau(self.tau_us, self.gradient_axis)

        # Estimation (seuil, pente) : maximum de vraisemblance sur les
        # réponses 0/1 -- le même ajustement sert à choisir le prochain
        # gradient et à l'estimation finale.
        self.model.fit(self.acq_gradient_values, self.acq_stimulated)
        self.threshold_estimates.append(self.model.threshold)

        std = self.model.threshold_std(self.acq_gradient_values, self.acq_stimulated, g_lim)
        self.threshold_std_estimates.append(std)

        self._check_convergence()

        self.current_gradient = None
        
    def _check_convergence(self):
        if self.previous_threshold is not None:
            variation = abs(self.model.threshold - self.previous_threshold)
            precision = self.precision_percent / 100
            allowed_change = self.model.threshold * precision

            if variation < allowed_change:
                self.convergence_counter += 1
            else:
                self.convergence_counter = 0

            if self.convergence_counter >= 6:
                self.converged = True

        self.previous_threshold = self.model.threshold