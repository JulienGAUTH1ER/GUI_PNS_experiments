"""Acquisition controller.

No GUI or timer dependency: the loop is driven step by step by the
experimenter clicking "Stimulation" / "No stimulation" for each
proposed gradient, instead of being simulated automatically.
"""

from .model import PNSModel
from .pulseq_export import save_pns_sequence, PulseqExportError
from .hardware import max_gradient_for_tau

class AcquisitionController:

    def __init__(self, max_pulses=40, precision_percent=2.0, tau_us=400, gradient_axis=[0, 0, 0], pulseq_folder=None):
        self.model = PNSModel()

        self.max_pulses = max_pulses
        self.precision_percent = precision_percent
        self.tau_us = tau_us
        self.gradient_axis = gradient_axis
        self.pulseq_folder = pulseq_folder

        # Path of the .seq file written for the pulse currently proposed
        # (or None if no folder is configured / export failed).
        self.current_pulse_seq_path = None
        self.last_pulseq_error = None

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

    def start(self, max_pulses, precision_percent, tau_us=None, gradient_axis=None, pulseq_folder=None):
        self.max_pulses = max_pulses
        self.precision_percent = precision_percent
        if tau_us is not None:
            self.tau_us = tau_us
        if gradient_axis is not None:
            self.gradient_axis = gradient_axis
        self.pulseq_folder = pulseq_folder
        self._reset_state()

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

    def propose_next_gradient(self):
        """Compute and store the gradient to test next. Call this once
        per pulse, before asking the experimenter for a response.
        """
        if self.is_finished():
            return None

        self.current_gradient = self.model.choose_next_gradient(
            self.gradient_values, self.stimulated, self.current_pulse, self.tau_us
        )

        self.current_pulse_seq_path = None
        self.last_pulseq_error = None
        if self.pulseq_folder:
            try:
                self.current_pulse_seq_path = save_pns_sequence(
                    self.pulseq_folder,
                    pulse_index=self.current_pulse + 1,
                    gradient_mT_per_m=self.current_gradient,
                    tau_us=self.tau_us,
                    axis=self.gradient_axis,
                )
            except PulseqExportError as error:
                self.last_pulseq_error = str(error)

        return self.current_gradient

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

        g_lim = max_gradient_for_tau(self.tau_us)

        # Estimation finale : fit sur l'escalier, pas sur le 0/1 brut
        # (celui-ci n'est utilisé qu'en interne par choose_next_gradient
        # pour proposer le prochain point).
        self.model.fit_to_step(self.acq_gradient_values, self.acq_stimulated, g_lim)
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