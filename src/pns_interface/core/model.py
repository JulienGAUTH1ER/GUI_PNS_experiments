"""Pure-Python statistical model for PNS threshold estimation.

No third-party dependency here (only the standard library `math` and
`random` modules), so this module can be tested and reused completely
independently of the GUI toolkit.
"""

import math
import random

from .hardware import max_gradient_for_tau

# Bounds on the fitted slope (mT/m). The lower bound also stops the
# estimate from collapsing to a step function when the responses are
# perfectly separated (the likelihood then keeps increasing as slope -> 0).
MIN_SLOPE = 0.5
MAX_SLOPE = 100.0
# Weak ridge penalty on the (normalised) logistic coefficient: keeps the
# fit finite and stable on very small / nearly separated data sets.
_RIDGE = 0.001


# Exploration of the gradient range (ascending sweep). It climbs in steps of
# EXPLORATION_STEP (20 mT/m) until the first stimulation is felt. From then on
# the subject is close to the threshold, so the sweep only continues with at
# most EXPLORATION_MAX_STEPS_AFTER_STIM (= 1) small step of
# EXPLORATION_STEP_AFTER_STIM (10 mT/m): the exploration never goes more than
# 10 mT/m above the first gradient that stimulated.
# The convergence towards the threshold (fit-driven sampling) starts right after.
EXPLORATION_STEP = 20.0
EXPLORATION_STEP_AFTER_STIM = 10.0
EXPLORATION_MAX_STEPS_AFTER_STIM = 1

# Safety ceiling: no proposed gradient may exceed the FIRST gradient at which a
# stimulation was felt by more than this (mT/m), in any phase of the acquisition.
CEILING_ABOVE_FIRST_STIM = 10.0


def safety_ceiling(gradients, stimulated, max_gradient):
    """Highest gradient that may be proposed: first felt stimulation + 10 mT/m
    (capped by the hardware limit). No stimulation felt yet -> only the hardware
    limit applies."""
    for g, s in zip(gradients, stimulated):
        if s:
            return min(max_gradient, g + CEILING_ABOVE_FIRST_STIM)
    return max_gradient


def exploration_finished(stimulated, max_steps=EXPLORATION_MAX_STEPS_AFTER_STIM):
    """True once the ascending sweep is over: a stimulation has been felt AND
    either `max_steps` further (10 mT/m) step(s) were made since, or one of them
    was not stimulated (the threshold is then bracketed). Stateless on
    purpose: the history alone decides, so the exploration can never restart."""
    stimulated = list(stimulated)
    if True not in stimulated:
        return False
    after = stimulated[stimulated.index(True) + 1:]
    return len(after) >= max_steps or (len(after) > 0 and not all(after))


def sigmoid(x, threshold, slope):
    """Logistic function modelling the probability of stimulation."""
    exponent = -(x - threshold) / slope
    try:
        return 1 / (1 + math.exp(exponent))
    except OverflowError:
        return 0.0 if exponent > 0 else 1.0


def sigmoid_curve(threshold, tau_us, slope, x_min=0, n_points=100, axis=None):
    """Return n_points (x, y) samples of the sigmoid, for plotting."""
    if n_points < 2:
        n_points = 2
    x_max = max_gradient_for_tau(tau_us, axis)
    step = (x_max - x_min) / (n_points - 1)
    return [
        (x_min + i * step, sigmoid(x_min + i * step, threshold, slope))
        for i in range(n_points)
    ]


def step_function(gradients, stimulated, g_lim):
    """Normalised empirical CDF of the stimulated responses.

    Points are sorted by gradient and the cumulative number of
    stimulated responses is divided by the TOTAL number of stimulated
    responses, so the staircase always runs from 0 up to exactly 1 (the
    plateau of the sigmoid it is fitted with). Without this
    normalisation the plateau was the fraction of positive responses
    (< 1 whenever some trials were not stimulated).

    Returns (x, y) with a leading point (0, 0) and a trailing point
    (g_lim, 1). If there is no stimulated response yet, the CDF is
    undefined and y stays at 0 (nothing to normalise by).
    """
    if not gradients:
        return [], []
    pairs = sorted(zip(gradients, stimulated), key=lambda p: p[0])
    n_stimulated = sum(1 for _, s in pairs if s)
    x = [g for g, _ in pairs]
    x_tot = sorted([0.0] + x + [g_lim])
    y = []
    count = 0
    for _, s in pairs:
        if s:
            count += 1
        y.append(count / n_stimulated if n_stimulated else 0.0)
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

    The sigmoid is fitted by maximum likelihood on the raw 0/1
    responses (a logistic regression, solved with damped Newton steps).
    The log-likelihood is concave, so the result does not depend on a
    starting point and there is no state to carry between fits: every
    fit uses the whole data set, and the same estimate is used both to
    choose the next gradient and as the final threshold/slope.
    """

    def __init__(self, initial_threshold=45, initial_slope=5):
        self.threshold = initial_threshold
        self.slope = initial_slope

    def reset(self, threshold=45, slope=5):
        self.threshold = threshold
        self.slope = slope

    def predict(self, gradient):
        if self.threshold is None or self.slope is None:
            return None
        return sigmoid(gradient, self.threshold, self.slope)

    def choose_next_gradient(self, gradients, stimulated, n_points_so_far, tau_us, axis=None):
        max_gradient = max_gradient_for_tau(tau_us, axis)
        # Phase 1 -- exploration: ascending sweep of the gradient range.
        if not exploration_finished(stimulated):
            if True in stimulated:
                # A stimulation was felt: only small steps from now on, from
                # the last tested gradient (never more than 10 mT/m above it).
                candidate = min(max_gradient, gradients[-1] + EXPLORATION_STEP_AFTER_STIM)
                if candidate > gradients[-1] + 1e-9:
                    return candidate
                # already at the maximum deliverable gradient: nothing above
            else:
                grid_points = []
                x = EXPLORATION_STEP
                while x < max_gradient:
                    grid_points.append(x)
                    x += EXPLORATION_STEP
                grid_points.append(max_gradient)
                if n_points_so_far < len(grid_points):
                    return grid_points[n_points_so_far]
        # Phase 2 -- convergence towards the threshold.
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
        ceiling = safety_ceiling(gradients, stimulated, max_gradient)
        return max(0.0, min(ceiling, gradient))

    def fit(self, gradients, stimulated, iterations=100, **_ignored):
        """Maximum-likelihood fit of (threshold, slope) on the 0/1 data.

        Returns False (parameters untouched) with fewer than 2 points.
        If every response is identical the likelihood has no maximum;
        the data-driven initial guess is used instead.
        """
        if len(gradients) < 2:
            return False
        xs = [float(g) for g in gradients]
        ys = [1.0 if s else 0.0 for s in stimulated]

        if all(ys) or not any(ys):
            self.threshold, self.slope = _initial_guess(xs, ys)
            return True

        # Work in normalised coordinates z = (x - x0) / sc for conditioning:
        # logit(p) = a + b * z, with slope = sc / b and threshold = x0 - a * slope.
        n = len(xs)
        x0 = sum(xs) / n
        sc = max((sum((x - x0) ** 2 for x in xs) / n) ** 0.5, 1.0)
        zs = [(x - x0) / sc for x in xs]
        b_min, b_max = sc / MAX_SLOPE, sc / MIN_SLOPE

        def objective(a, b):
            total = -0.5 * _RIDGE * b * b
            for z, y in zip(zs, ys):
                t = a + b * z
                # log(1 + exp(t)) computed without overflow
                softplus = t + math.log1p(math.exp(-t)) if t > 0 else math.log1p(math.exp(t))
                total += y * t - softplus
            return total

        # start from the data-driven guess
        th0, sl0 = _initial_guess(xs, ys)
        b = min(max(sc / sl0, b_min), b_max)
        a = (x0 - th0) / sl0 if sl0 else 0.0
        current = objective(a, b)

        for _ in range(iterations):
            g_a = g_b = 0.0
            h_aa = h_ab = 0.0
            h_bb = _RIDGE
            g_b -= _RIDGE * b
            for z, y in zip(zs, ys):
                p = sigmoid(a + b * z, 0.0, 1.0)
                w = p * (1 - p)
                r = y - p
                g_a += r
                g_b += r * z
                h_aa += w
                h_ab += w * z
                h_bb += w * z * z
            h_aa += 1e-9
            det = h_aa * h_bb - h_ab * h_ab
            if det <= 1e-12:
                break
            d_a = (g_a * h_bb - g_b * h_ab) / det
            d_b = (g_b * h_aa - g_a * h_ab) / det

            # damped Newton: halve the step until the likelihood improves
            step = 1.0
            improved = False
            for _ in range(30):
                new_a = a + step * d_a
                new_b = min(max(b + step * d_b, b_min), b_max)
                new_obj = objective(new_a, new_b)
                if new_obj >= current - 1e-12:
                    improved = True
                    break
                step *= 0.5
            if not improved:
                break
            moved = abs(new_a - a) + abs(new_b - b)
            a, b, current = new_a, new_b, new_obj
            if moved < 1e-9:
                break

        slope = sc / b
        self.slope = min(max(slope, MIN_SLOPE), MAX_SLOPE)
        self.threshold = max(0.0, x0 - a * slope)
        return True

    def fit_to_step(self, gradients, stimulated, g_lim=None, iterations=100, lr=None):
        """Kept for backward compatibility: the final estimate is now the
        same maximum-likelihood fit as fit(). `g_lim` and `lr` are
        ignored (the staircase is only used for plotting)."""
        return self.fit(gradients, stimulated, iterations=iterations)

    def threshold_std(self, gradients, stimulated, g_lim=None, n_bootstrap=20, iterations=100):
        """Bootstrap standard deviation of the fitted threshold."""
        if len(gradients) < 8:
            return None

        n = len(gradients)
        estimates = []

        for _ in range(n_bootstrap):
            indices = [random.randrange(n) for _ in range(n)]
            boot_gradients = [gradients[i] for i in indices]
            boot_stimulated = [stimulated[i] for i in indices]

            boot_model = PNSModel()
            if boot_model.fit(boot_gradients, boot_stimulated, iterations=iterations):
                estimates.append(boot_model.threshold)

        if len(estimates) < 2:
            return None

        mean = sum(estimates) / len(estimates)
        variance = sum((e - mean) ** 2 for e in estimates) / (len(estimates) - 1)
        return variance ** 0.5
