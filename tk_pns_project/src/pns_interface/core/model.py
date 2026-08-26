"""Pure-Python statistical model for PNS threshold estimation.

No third-party dependency here (only the standard library `math` and
`random` modules), so this module can be tested and reused completely
independently of the GUI toolkit.
"""

import math
import random

from .hardware import max_gradient_for_tau


def sigmoid(x, threshold, slope):
    """Logistic function modelling the probability of stimulation."""
    exponent = -(x - threshold) / slope
    try:
        return 1 / (1 + math.exp(exponent))
    except OverflowError:
        return 0.0 if exponent > 0 else 1.0


def sigmoid_curve(threshold, tau_us, slope, x_min=0, n_points=100):
    """Return n_points (x, y) samples of the sigmoid, for plotting."""
    if n_points < 2:
        n_points = 2
    x_max = max_gradient_for_tau(tau_us)
    step = (x_max - x_min) / (n_points - 1)
    return [
        (x_min + i * step, sigmoid(x_min + i * step, threshold, slope))
        for i in range(n_points)
    ]


def step_function(gradients, stimulated, g_lim):
    if not gradients:
        return [], []
    pairs = sorted(zip(gradients, stimulated), key=lambda p: p[0])
    n = len(pairs)
    x = [g for g, _ in pairs]
    x_tot = sorted([0.0] + x + [g_lim])
    y = []
    count = 0
    for _, s in pairs:
        if s:
            count += 1
        y.append(count / n)
    y = [0.0] + y + [y[-1]]
    return x_tot, y


def _initial_guess(gradients, stimulated):
    """Data-driven starting point for a gradient-descent fit, based on
    where the observed responses switch between 'no stimulation' and
    'stimulation' -- instead of an arbitrary fixed default (45, 5) that
    has nothing to do with the actual subject or gradient axis tested.
    """
    xs = list(gradients)
    ys = list(stimulated)

    x_min, x_max = min(xs), max(xs)
    x_span = max(x_max - x_min, 1.0)

    no_xs = [x for x, y in zip(xs, ys) if not y]
    yes_xs = [x for x, y in zip(xs, ys) if y]

    if not no_xs or not yes_xs:
        threshold_guess = (x_min + x_max) / 2
        slope_guess = max(x_span / 4, 1.0)
        return threshold_guess, slope_guess

    last_no = max(no_xs)
    first_yes = min(yes_xs)
    threshold_guess = (last_no + first_yes) / 2

    slope_guess = max(x_span / 8, 1.0)
    return threshold_guess, slope_guess


class PNSModel:
    """Holds the current sigmoid parameters and the adaptive logic used
    to pick the next stimulus and refit the curve as data comes in.
    """

    def __init__(self, initial_threshold=45, initial_slope=5):
        self.threshold = initial_threshold
        self.slope = initial_slope
        # Track whether fit()/fit_to_step() have already replaced the
        # arbitrary defaults with a data-driven initial guess -- only
        # happens once per acquisition, subsequent fits warm-start
        # normally from the previous result.
        self._fit_initialized = False
        self._step_fit_initialized = False

    def reset(self, threshold=45, slope=5):
        self.threshold = threshold
        self.slope = slope
        self._fit_initialized = False
        self._step_fit_initialized = False

    def predict(self, gradient):
        if self.threshold is None or self.slope is None:
            return None
        return sigmoid(gradient, self.threshold, self.slope)

    def choose_next_gradient(self, gradients, stimulated, n_points_so_far, tau_us):
        max_gradient = max_gradient_for_tau(tau_us)
        step_size = 20.0
        grid_points = []
        x = 20.0
        while x < max_gradient:
            grid_points.append(x)
            x += step_size
        grid_points.append(max_gradient)
        if n_points_so_far < len(grid_points):
            return grid_points[n_points_so_far]
        self.fit(gradients, stimulated)
        best_gradient = 0.0
        best_diff = float("inf")
        n_candidates = 200
        step = max_gradient / (n_candidates - 1)
        for i in range(n_candidates):
            candidate = i * step
            probability = sigmoid(candidate, self.threshold, self.slope)
            diff = abs(probability - 0.5)
            if diff < best_diff:
                best_diff = diff
                best_gradient = candidate
        sigma = 0.01 * max_gradient
        gradient = best_gradient + random.gauss(0, sigma)
        return max(0.0, min(max_gradient, gradient))

    def _gradient_descent(self, xs, ys, iterations, lr):
        """Shared gradient-descent core: fits threshold/slope so that
        sigmoid(x) approaches y for each (x, y) pair. Works whether y is
        binary (raw trial outcomes) or continuous in [0, 1] (step
        function / ECDF values) -- the gradient of the squared error has
        the same form in both cases, only scaled by a constant that the
        learning rate absorbs.
        """
        threshold = self.threshold
        slope = max(self.slope, 0.5)
        n = len(xs)
        lr_threshold = lr
        lr_slope = lr * 0.1
        for _ in range(iterations):
            grad_threshold = 0.0
            grad_slope = 0.0
            for x, y in zip(xs, ys):
                p = sigmoid(x, threshold, slope)
                error = p - y
                grad_threshold += error * (-p * (1 - p) / slope)
                grad_slope += error * (-p * (1 - p) * (x - threshold) / (slope ** 2))
            threshold -= lr_threshold * grad_threshold / n
            slope -= lr_slope * grad_slope / n
            # Bornes physiquement plausibles. Sans plancher > 0 sur
            # slope, sigmoid() peut lever une ZeroDivisionError si la
            # descente pousse slope jusqu'à 0.
            threshold = max(0.0, threshold)
            slope = max(0.5, slope)
        self.threshold = threshold
        self.slope = slope

    def fit(self, gradients, stimulated, iterations=500, lr=0.5):
        """Fit brut 0/1 -- utilisé uniquement pour choisir le prochain
        gradient (choose_next_gradient), pas pour l'estimation finale."""
        if len(gradients) < 2:
            return False
        if not self._fit_initialized:
            self.threshold, self.slope = _initial_guess(gradients, stimulated)
            self._fit_initialized = True
        ys = [1.0 if s else 0.0 for s in stimulated]
        self._gradient_descent(gradients, ys, iterations, lr)
        return True

    def fit_to_step(self, gradients, stimulated, g_lim, iterations=500, lr=0.5):
        """Fit sur la fonction en escalier (ECDF) -- utilisé pour
        l'estimation finale du seuil (record_response) et pour le
        bootstrap (threshold_std).

        Comme pour fit(), le tout premier appel initialise threshold/
        slope à partir de la transition observée dans les données
        plutôt que de partir de la valeur par défaut arbitraire (45, 5)
        -- sinon la pente par défaut est trop raide par rapport à
        l'échelle réelle des gradients testés, et threshold reste
        bloqué près de 45 pendant toute la phase de grille.
        """
        step_x, step_y = step_function(gradients, stimulated, g_lim)
        if not step_x:
            return False

        core_x = step_x[1:-1]
        core_y = step_y[1:-1]

        if not self._step_fit_initialized:
            self.threshold, self.slope = _initial_guess(gradients, stimulated)
            self._step_fit_initialized = True

        self._gradient_descent(core_x, core_y, iterations, lr)
        return True

    def threshold_std(self, gradients, stimulated, g_lim, n_bootstrap=20, iterations=500):
        """Bootstrap sur le fit de l'escalier, cohérent avec le fit
        principal utilisé pour l'estimation finale.

        Chaque réplique repart d'un point de départ propre à son propre
        ré-échantillonnage (via _initial_guess), plutôt que d'un
        warm-start partagé depuis self.threshold/self.slope -- un
        warm-start depuis un fit déjà convergé, combiné à peu
        d'itérations, empêchait chaque réplique de réellement
        re-converger vers l'optimum de ses propres données
        rééchantillonnées, ce qui sous-estimait artificiellement
        l'écart-type.
        """
        if len(gradients) < 8:
            return None

        n = len(gradients)
        estimates = []

        for _ in range(n_bootstrap):
            indices = [random.randrange(n) for _ in range(n)]
            boot_gradients = [gradients[i] for i in indices]
            boot_stimulated = [stimulated[i] for i in indices]

            threshold_guess, slope_guess = _initial_guess(boot_gradients, boot_stimulated)
            boot_model = PNSModel(threshold_guess, slope_guess)
            # Déjà initialisé avec un guess data-driven ci-dessus --
            # on évite que fit_to_step ne recalcule le même guess en
            # interne pour rien.
            boot_model._step_fit_initialized = True

            if boot_model.fit_to_step(boot_gradients, boot_stimulated, g_lim, iterations=iterations):
                estimates.append(boot_model.threshold)

        if len(estimates) < 2:
            return None

        mean = sum(estimates) / len(estimates)
        variance = sum((e - mean) ** 2 for e in estimates) / (len(estimates) - 1)
        return variance ** 0.5