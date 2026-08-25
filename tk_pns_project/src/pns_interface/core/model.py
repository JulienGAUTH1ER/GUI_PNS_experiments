"""Pure-Python statistical model for PNS threshold estimation.

No third-party dependency here (only the standard library `math` and
`random` modules), so this module can be tested and reused completely
independently of the GUI toolkit.
"""

import math
import random


def sigmoid(x, threshold, slope):
    """Logistic function modelling the probability of stimulation."""
    exponent = -(x - threshold) / slope
    try:
        return 1 / (1 + math.exp(exponent))
    except OverflowError:
        # exp() overflows for very negative/positive exponents; the
        # limit of the sigmoid there is exactly 0 or 1.
        return 0.0 if exponent > 0 else 1.0


def sigmoid_curve(threshold, slope, x_min=0, x_max=80, n_points=100):
    """Return n_points (x, y) samples of the sigmoid, for plotting."""
    if n_points < 2:
        n_points = 2
    step = (x_max - x_min) / (n_points - 1)
    return [
        (x_min + i * step, sigmoid(x_min + i * step, threshold, slope))
        for i in range(n_points)
    ]


class PNSModel:
    """Holds the current sigmoid parameters and the adaptive logic used
    to pick the next stimulus and refit the curve as data comes in.
    """

    def __init__(self, initial_threshold=45, initial_slope=5):
        self.threshold = initial_threshold
        self.slope = initial_slope

    def reset(self, threshold=45, slope=5):
        self.threshold = threshold
        self.slope = slope

    def predict(self, gradient):
        return sigmoid(gradient, self.threshold, self.slope)

    def choose_next_gradient(self, n_points_so_far):
        """Adaptive staircase: explore randomly at first, then target
        the gradient closest to 50% predicted stimulation probability.
        """
        if n_points_so_far < 3:
            return random.uniform(20, 70)

        best_gradient = 10.0
        best_diff = float("inf")

        # Scan candidates in [10, 80] (equivalent to the old np.linspace
        # with 200 points), no numpy required.
        n_candidates = 200
        step = (80 - 10) / (n_candidates - 1)
        for i in range(n_candidates):
            candidate = 10 + i * step
            probability = sigmoid(candidate, self.threshold, self.slope)
            diff = abs(probability - 0.5)
            if diff < best_diff:
                best_diff = diff
                best_gradient = candidate

        gradient = best_gradient + random.gauss(0, 3)  # exploration noise
        return max(10.0, min(80.0, gradient))

    def fit(self, gradients, stimulated, iterations=500, lr=0.5):
        """Refit threshold/slope from accumulated data using plain
        gradient descent on the logistic log-loss (no scipy).

        Returns True if enough data was available to fit, False otherwise.
        """
        if len(gradients) < 6:
            return False

        threshold = self.threshold
        slope = max(self.slope, 0.5)
        n = len(gradients)

        lr_threshold = lr
        lr_slope = lr * 0.1

        for _ in range(iterations):
            grad_threshold = 0.0
            grad_slope = 0.0

            for x, stim in zip(gradients, stimulated):
                y = 1.0 if stim else 0.0
                p = sigmoid(x, threshold, slope)
                error = p - y

                # d(sigmoid)/d(threshold) = -p*(1-p)/slope
                grad_threshold += error * (-p * (1 - p) / slope)
                # d(sigmoid)/d(slope) = -p*(1-p)*(x-threshold)/slope**2
                grad_slope += error * (-p * (1 - p) * (x - threshold) / (slope ** 2))

            threshold -= lr_threshold * grad_threshold / n
            slope -= lr_slope * grad_slope / n

            # keep parameters inside the same physical bounds as before
            threshold = max(0.0, min(80.0, threshold))
            slope = max(0.5, min(20.0, slope))

        self.threshold = threshold
        self.slope = slope
        return True

    def threshold_std(self, gradients, stimulated, n_bootstrap=20, iterations=120):
        """Estimate the standard deviation of the threshold estimate via
        bootstrap resampling: refit on many resamples of the same data
        and look at how much the resulting threshold varies.

        Returns None if there isn't enough data yet for a meaningful
        estimate (same minimum as fit(), plus a small safety margin).
        """
        if len(gradients) < 8:
            return None

        n = len(gradients)
        estimates = []

        for _ in range(n_bootstrap):
            indices = [random.randrange(n) for _ in range(n)]
            boot_gradients = [gradients[i] for i in indices]
            boot_stimulated = [stimulated[i] for i in indices]

            # Warm-start from the current fit so fewer iterations are
            # needed for each bootstrap refit to converge.
            boot_model = PNSModel(self.threshold, self.slope)
            if boot_model.fit(boot_gradients, boot_stimulated, iterations=iterations):
                estimates.append(boot_model.threshold)

        if len(estimates) < 2:
            return None

        mean = sum(estimates) / len(estimates)
        variance = sum((e - mean) ** 2 for e in estimates) / (len(estimates) - 1)
        return variance ** 0.5
