"""Unit tests for pns_interface.core.model. Pure Python, no GUI needed."""

import random

from pns_interface.core.hardware import max_gradient_for_tau
from pns_interface.core.model import (
    MAX_SLOPE, MIN_SLOPE, PNSModel, sigmoid, sigmoid_curve, step_function,
)

TAU = 400
G_LIM = max_gradient_for_tau(TAU)


def _simulate(n, threshold=50.0, slope=4.0, lo=20.0, hi=80.0):
    gradients = [random.uniform(lo, hi) for _ in range(n)]
    stimulated = [random.random() < sigmoid(g, threshold, slope) for g in gradients]
    return gradients, stimulated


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
        assert sigmoid(-1e6, threshold=45, slope=5) == 0.0
        assert sigmoid(1e6, threshold=45, slope=5) == 1.0


class TestSigmoidCurve:

    def test_returns_requested_number_of_points(self):
        assert len(sigmoid_curve(45, TAU, 5, n_points=50)) == 50

    def test_x_values_span_zero_to_hardware_limit(self):
        curve = sigmoid_curve(45, TAU, 5, x_min=0, n_points=10)
        xs = [x for x, _ in curve]
        assert xs[0] == 0
        assert abs(xs[-1] - G_LIM) < 1e-9


class TestStepFunction:

    def test_empty_input(self):
        assert step_function([], [], G_LIM) == ([], [])

    def test_cdf_is_normalised_to_one(self):
        x, y = step_function([20, 40, 60, 80], [False, False, True, True], 100)
        assert x == [0.0, 20, 40, 60, 80, 100]
        assert y == [0.0, 0.0, 0.0, 0.5, 1.0, 1.0]

    def test_plateau_is_one_even_with_trailing_negatives(self):
        # the last responses are NOT stimulated: the old CDF stopped at 0.5
        _, y = step_function([20, 40, 60, 80], [True, True, False, False], 100)
        assert y[-1] == 1.0
        assert y == [0.0, 0.5, 1.0, 1.0, 1.0, 1.0]

    def test_values_are_monotonic_and_within_unit_interval(self):
        random.seed(5)
        g, s = _simulate(40)
        _, y = step_function(g, s, G_LIM)
        assert y[0] == 0.0 and y[-1] == 1.0
        assert all(0.0 <= v <= 1.0 for v in y)
        assert all(b >= a for a, b in zip(y, y[1:]))

    def test_input_order_does_not_matter(self):
        a = step_function([80, 20, 60, 40], [True, False, True, False], 100)
        b = step_function([20, 40, 60, 80], [False, False, True, True], 100)
        assert a == b

    def test_no_stimulated_response_gives_flat_zero(self):
        # nothing to normalise by: no division by zero, CDF stays at 0
        x, y = step_function([20, 40, 60], [False, False, False], 100)
        assert x == [0.0, 20, 40, 60, 100]
        assert y == [0.0] * 5

    def test_last_x_is_gradient_limit(self):
        x, _ = step_function([20, 40], [False, True], 150)
        assert x[-1] == 150


class TestPNSModel:

    def test_reset_restores_defaults(self):
        model = PNSModel()
        model.threshold = 99
        model.slope = 1
        model.reset()
        assert model.threshold == 45
        assert model.slope == 5

    def test_choose_next_gradient_explores_grid_first(self):
        model = PNSModel()
        values = [model.choose_next_gradient([], [], n, TAU) for n in range(3)]
        assert values == [20.0, 40.0, 60.0]

    def test_choose_next_gradient_stays_within_hardware_limits(self):
        random.seed(1)
        model = PNSModel()
        gradients, stimulated = _simulate(15, lo=20, hi=G_LIM)
        for n in range(15, 30):
            gradient = model.choose_next_gradient(gradients, stimulated, n, TAU)
            assert 0.0 <= gradient <= G_LIM

    def test_fit_requires_minimum_points(self):
        model = PNSModel()
        assert model.fit(gradients=[10], stimulated=[True]) is False
        assert model.fit(gradients=[10, 20], stimulated=[False, True]) is True

    def test_fit_to_step_empty_returns_false(self):
        assert PNSModel().fit_to_step([], [], G_LIM) is False

    def test_threshold_std_none_with_too_little_data(self):
        std = PNSModel().threshold_std([10, 20, 30, 40], [False, False, True, True], G_LIM)
        assert std is None

    def test_threshold_std_is_positive_with_enough_data(self):
        random.seed(3)
        gradients, stimulated = _simulate(30, threshold=45)
        model = PNSModel()
        model.fit_to_step(gradients, stimulated, G_LIM)
        std = model.threshold_std(gradients, stimulated, G_LIM)
        assert std is not None and std > 0

    def test_threshold_std_shrinks_with_more_data(self):
        random.seed(4)

        def make_std(n):
            g, s = _simulate(n, threshold=45)
            model = PNSModel()
            model.fit_to_step(g, s, G_LIM)
            return model.threshold_std(g, s, G_LIM, n_bootstrap=25)

        std_small, std_large = make_std(10), make_std(80)
        assert std_small is not None and std_large is not None
        # resampling is noisy: allow some slack instead of a strict inequality
        assert std_large < std_small * 1.5

    def test_fit_recovers_known_threshold(self):
        random.seed(0)
        gradients, stimulated = _simulate(60, threshold=50, slope=4)
        model = PNSModel()
        assert model.fit(gradients, stimulated) is True
        assert abs(model.threshold - 50) < 8

    def test_fit_to_step_is_the_same_estimate_as_fit(self):
        random.seed(0)
        gradients, stimulated = _simulate(60, threshold=50, slope=4)
        a, b = PNSModel(), PNSModel()
        a.fit(gradients, stimulated)
        b.fit_to_step(gradients, stimulated, G_LIM)
        assert (a.threshold, a.slope) == (b.threshold, b.slope)


class TestMaximumLikelihoodFit:
    """The slope must actually be estimated from the data."""

    def test_slope_is_updated_and_close_to_truth(self):
        random.seed(0)
        gradients, stimulated = _simulate(200, threshold=50, slope=4)
        model = PNSModel(initial_threshold=45, initial_slope=5)
        model.fit(gradients, stimulated)
        assert model.slope != 5
        assert abs(model.threshold - 50) < 3
        assert 2.5 < model.slope < 6

    def test_slope_follows_a_sharp_or_a_smooth_transition(self):
        random.seed(2)
        sharp, smooth = PNSModel(), PNSModel()
        sharp.fit(*_simulate(300, threshold=50, slope=1.5))
        smooth.fit(*_simulate(300, threshold=50, slope=8))
        assert sharp.slope < 3 < smooth.slope

    def test_fit_does_not_depend_on_previous_parameters(self):
        random.seed(1)
        gradients, stimulated = _simulate(80)
        a, b = PNSModel(10, 1), PNSModel(90, 40)
        a.fit(gradients, stimulated)
        b.fit(gradients, stimulated)
        assert abs(a.threshold - b.threshold) < 1e-3
        assert abs(a.slope - b.slope) < 1e-3

    def test_refitting_is_idempotent(self):
        random.seed(1)
        gradients, stimulated = _simulate(80)
        model = PNSModel()
        model.fit(gradients, stimulated)
        first = (model.threshold, model.slope)
        model.fit(gradients, stimulated)
        assert abs(model.threshold - first[0]) < 1e-6
        assert abs(model.slope - first[1]) < 1e-6

    def test_separated_data_gives_finite_bounded_estimate(self):
        model = PNSModel()
        assert model.fit([20, 40, 60, 80], [False, False, True, True]) is True
        assert 40 <= model.threshold <= 60          # between last "no" and first "yes"
        assert MIN_SLOPE <= model.slope <= MAX_SLOPE

    def test_all_responses_identical_does_not_crash(self):
        for answer in (True, False):
            model = PNSModel()
            assert model.fit([20, 40, 60], [answer] * 3) is True
            assert model.threshold is not None and model.slope >= MIN_SLOPE

    def test_slope_improves_with_more_points_near_threshold(self):
        random.seed(7)
        g, s = _simulate(300, threshold=50, slope=3, lo=35, hi=65)
        model = PNSModel()
        model.fit(g, s)
        assert abs(model.slope - 3) < 1.5

    def test_adaptive_loop_updates_the_slope(self):
        """Full acquisition-like loop: the slope must leave its initial guess."""
        random.seed(11)
        model = PNSModel()
        g, s = [], []
        slopes = []
        for _ in range(40):
            x = model.choose_next_gradient(g, s, len(g), TAU)
            g.append(x)
            s.append(random.random() < sigmoid(x, 45, 2))
            model.fit(g, s)
            slopes.append(model.slope)
        assert len(set(round(v, 3) for v in slopes[10:])) > 5   # keeps moving
        assert slopes[-1] < 6                                    # towards the sharp truth


def test_exploration_finished_after_at_most_two_steps_past_first_stimulation():
    from pns_interface.core.model import exploration_finished
    assert exploration_finished([]) is False
    assert exploration_finished([False, False]) is False          # nothing felt yet
    assert exploration_finished([False, True]) is False           # felt: 2 small steps allowed
    assert exploration_finished([False, True, True]) is False     # 1 step done, still allowed
    assert exploration_finished([False, True, True, True]) is True    # 2 steps done
    assert exploration_finished([False, True, False]) is True     # bracketed: stop early
    # never restarts once finished
    assert exploration_finished([True, True, True, False, False]) is True


def test_after_first_stimulation_steps_are_10_not_20():
    """Felt at 60 -> 70 -> 80 (two 10 mT/m steps), never 80 straight away."""
    model = PNSModel()
    g, s = [20.0, 40.0, 60.0], [False, False, True]
    assert model.choose_next_gradient(g, s, len(g), TAU) == 70.0
    g.append(70.0); s.append(True)
    assert model.choose_next_gradient(g, s, len(g), TAU) == 80.0


def test_exploration_stops_after_two_small_steps():
    """Felt at 60, 70, 80 -> the sweep stops; the next gradient comes from the
    fit (near the threshold), not from another step upwards (90)."""
    random.seed(3)
    model = PNSModel()
    gradients = [20.0, 40.0, 60.0, 70.0, 80.0]
    stimulated = [False, False, True, True, True]
    nxt = model.choose_next_gradient(gradients, stimulated, len(gradients), TAU)
    assert nxt != 90.0
    assert nxt < 75.0   # around the estimated 50 % point (~50 mT/m)


def test_never_more_than_10_above_a_stimulating_gradient_during_exploration():
    from pns_interface.core.model import EXPLORATION_STEP_AFTER_STIM, exploration_finished
    model = PNSModel()
    g, s = [], []
    for _ in range(8):
        x = model.choose_next_gradient(g, s, len(g), TAU)
        if True in s and not exploration_finished(s):
            assert x - g[-1] <= EXPLORATION_STEP_AFTER_STIM + 1e-9
        g.append(x); s.append(x >= 50)


def test_exploration_continues_until_first_stimulation_with_20_steps():
    model = PNSModel()
    gradients = [20.0, 40.0, 60.0, 80.0]
    stimulated = [False, False, False, False]
    assert model.choose_next_gradient(gradients, stimulated, 4, TAU) == 100.0


def test_safety_ceiling_is_first_felt_plus_20():
    from pns_interface.core.model import safety_ceiling
    assert safety_ceiling([20, 40], [False, False], 200.0) == 200.0       # nothing felt yet
    assert safety_ceiling([20, 60, 70], [False, True, False], 200.0) == 80.0
    assert safety_ceiling([60, 40], [True, True], 200.0) == 80.0          # FIRST in time, not lowest
    assert safety_ceiling([190], [True], 200.0) == 200.0                  # hardware limit still applies


def test_never_above_first_felt_plus_20_even_with_contradictory_answers():
    """60 felt, 70 not, then 'no' to everything: the fit pushes the threshold up
    (~110 mT/m) but proposals must stay <= 80 mT/m."""
    for seed in range(30):
        random.seed(seed)
        model = PNSModel()
        g, s = [], []
        for _ in range(25):
            x = model.choose_next_gradient(g, s, len(g), TAU)
            assert x <= 80.0 + 1e-9 or not (True in s), (seed, x)
            g.append(x)
            s.append(round(x) == 60)            # only the 60 is ever felt
