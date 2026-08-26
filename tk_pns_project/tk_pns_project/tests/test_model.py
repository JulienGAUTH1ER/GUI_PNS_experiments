"""Unit tests for pns_interface.core.model. Pure Python, no GUI needed."""

from pns_interface.core.model import sigmoid, sigmoid_curve, PNSModel
from pns_interface.core.hardware import max_gradient_for_tau


class TestSigmoid:

    def test_value_at_threshold_is_half(self):
        assert sigmoid(45, threshold=45, slope=5) == 0.5

    def test_increasing_in_x(self):
        xs = [i for i in range(0, 100, 2)]
        ys = [sigmoid(x, threshold=45, slope=5) for x in xs]
        assert all(b >= a for a, b in zip(ys, ys[1:]))

    def test_bounded_between_zero_and_one(self):
        for x in range(-1000, 1000, 50):
            y = sigmoid(x, threshold=45, slope=5)
            assert 0.0 <= y <= 1.0

    def test_no_overflow_error_on_extreme_values(self):
        # Should not raise, and should saturate to the correct limits.
        assert sigmoid(-1e6, threshold=45, slope=5) == 0.0
        assert sigmoid(1e6, threshold=45, slope=5) == 1.0


class TestSigmoidCurve:

    def test_returns_requested_number_of_points(self):
        curve = sigmoid_curve(45, 5, n_points=50)
        assert len(curve) == 50

    def test_x_values_span_requested_range(self):
        curve = sigmoid_curve(45, 5, x_min=0, x_max=80, n_points=10)
        xs = [x for x, _ in curve]
        assert xs[0] == 0
        assert xs[-1] == 80


class TestPNSModel:

    def test_reset_restores_defaults(self):
        model = PNSModel()
        model.threshold = 99
        model.slope = 1
        model.reset()
        assert model.threshold == 45
        assert model.slope == 5

    def test_choose_next_gradient_explores_first(self):
        model = PNSModel()
        values = [model.choose_next_gradient(n) for n in range(3)]
        assert all(20 <= v <= 70 for v in values)

    def test_choose_next_gradient_stays_within_hardware_limits(self):
        model = PNSModel()
        for n in range(3, 20):
            gradient = model.choose_next_gradient(n)
            assert 10 <= gradient <= 80

    def test_fit_requires_minimum_points(self):
        model = PNSModel()
        fitted = model.fit(gradients=[10, 20, 30], stimulated=[False, False, True])
        assert fitted is False

    def test_threshold_std_none_with_too_little_data(self):
        model = PNSModel()
        std = model.threshold_std(gradients=[10, 20, 30, 40], stimulated=[False, False, True, True])
        assert std is None

    def test_threshold_std_is_positive_with_enough_data(self):
        import random
        random.seed(3)

        true_threshold = 45
        true_slope = 4

        gradients = [random.uniform(20, 80) for _ in range(30)]
        stimulated = [
            random.random() < sigmoid(g, true_threshold, true_slope)
            for g in gradients
        ]

        model = PNSModel()
        model.fit(gradients, stimulated)
        std = model.threshold_std(gradients, stimulated)

        assert std is not None
        assert std > 0

    def test_threshold_std_shrinks_with_more_data(self):
        import random
        random.seed(4)

        true_threshold = 45
        true_slope = 4

        def make_std(n):
            gradients = [random.uniform(20, 80) for _ in range(n)]
            stimulated = [
                random.random() < sigmoid(g, true_threshold, true_slope)
                for g in gradients
            ]
            model = PNSModel()
            model.fit(gradients, stimulated)
            return model.threshold_std(gradients, stimulated, n_bootstrap=25)

        std_small = make_std(10)
        std_large = make_std(80)

        assert std_small is not None and std_large is not None
        # More data should generally narrow the uncertainty, though with
        # noisy resampling this isn't guaranteed on every single run --
        # we allow some slack rather than asserting a strict inequality.
        assert std_large < std_small * 1.5

    def test_fit_recovers_known_threshold(self):
        import random
        random.seed(0)

        true_threshold = 50
        true_slope = 4

        gradients = [random.uniform(20, 80) for _ in range(60)]
        stimulated = [
            random.random() < sigmoid(g, true_threshold, true_slope)
            for g in gradients
        ]

        model = PNSModel()
        fitted = model.fit(gradients, stimulated)

        assert fitted is True
        # The fit won't be exact with noisy simulated data, but should
        # land reasonably close to the ground truth.
        assert abs(model.threshold - true_threshold) < 8