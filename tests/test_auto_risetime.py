"""Tests for pns_interface.core.auto_risetime (pure logic, no GUI)."""

from pns_interface.core.auto_risetime import (
    AutoRiseTimePlanner, fit_line, format_line_equation, rheobase_chronaxie)
from pns_interface.core.hardware import max_gradient_for_tau, is_tau_forbidden


def run(planner, threshold_of):
    """Drive the planner with a simulated subject: threshold_of(tau) is the
    true threshold; no stimulation if it exceeds the reachable gradient."""
    tested = []
    while True:
        tau = planner.next_tau()
        if tau is None:
            return tested
        tested.append(tau)
        thr = threshold_of(tau)
        planner.record(tau, thr if thr <= max_gradient_for_tau(tau) else None)
        assert len(tested) < 50, "planner does not terminate"


def line(a=20.0, b=0.1):
    return lambda tau: a + b * tau


def test_starts_with_150_then_400():
    p = AutoRiseTimePlanner()
    assert p.next_tau() == 150
    p.record(150, 35.0)
    assert p.next_tau() == 400


def test_dichotomy_bisects_widest_gap():
    p = AutoRiseTimePlanner(max_rise_times=5)
    tested = run(p, line())
    assert tested[:3] == [150, 400, 280]  # 275 snapped to the 10 us grid
    # then the widest gap each time: [150,280] -> 215 -> 220, then [280,400] -> 340
    assert tested[3:] == [220, 340]
    assert p.finish_reason == "max_rise_times"


def test_line_is_recovered():
    p = AutoRiseTimePlanner()
    run(p, line(20.0, 0.1))
    a, b = p.line
    assert abs(a - 20.0) < 1e-6 and abs(b - 0.1) < 1e-9


def test_stops_when_gaps_too_narrow():
    p = AutoRiseTimePlanner(max_rise_times=50, min_gap_us=60)
    run(p, line())
    assert p.finish_reason == "gaps_too_narrow"


def test_no_stimulation_at_150_searches_upward_by_50():
    # threshold 190 mT/m is out of reach at 150 us (Gmax 135) and 200 us
    # (Gmax 180) but reachable at 250 us (Gmax 200)
    p = AutoRiseTimePlanner(max_rise_times=4)
    thr = lambda tau: 190.0 if tau < 230 else 60.0
    tested = run(p, thr)
    assert tested[:3] == [150, 400, 200]
    assert tested[3] == 250


def test_no_stimulation_at_400_searches_downward_by_50():
    p = AutoRiseTimePlanner(max_rise_times=3)
    thr = lambda tau: 250.0 if tau > 320 else 50.0
    tested = run(p, thr)
    assert tested[:3] == [150, 400, 350]
    assert 300 in tested


def test_search_never_crosses_saturation_downward():
    p = AutoRiseTimePlanner()
    tested = run(p, lambda tau: 1e9)  # never any stimulation
    assert p.finish_reason == "no_threshold"
    assert all(t >= 150 for t in tested)
    assert 150 in tested and 400 in tested
    assert min(t for t in tested if t != 150) >= 200


def test_forbidden_search_candidate_takes_nearest_allowed():
    forbidden = lambda tau: 190 <= tau <= 215
    p = AutoRiseTimePlanner(is_forbidden=forbidden, max_rise_times=4)
    thr = lambda tau: 190.0 if tau < 230 else 60.0
    tested = run(p, thr)
    assert 200 not in tested
    assert tested[2] == 220  # candidate 200 forbidden -> nearest allowed 220


def test_forbidden_start_tau_is_replaced_by_nearest_allowed():
    forbidden = lambda tau: 140 <= tau <= 155
    p = AutoRiseTimePlanner(is_forbidden=forbidden)
    assert p.next_tau() == 160  # 160 is closer to 150 than 130


def test_never_proposes_forbidden_or_repeated_taus():
    zones = [(260, 290), (330, 345)]
    forbidden = lambda tau: any(lo <= tau <= hi for lo, hi in zones)
    p = AutoRiseTimePlanner(is_forbidden=forbidden, max_rise_times=8)
    tested = run(p, line())
    assert not any(forbidden(t) for t in tested)
    assert len(tested) == len(set(tested))


def test_single_threshold_gives_up_with_reason():
    p = AutoRiseTimePlanner()
    tested = run(p, lambda tau: 60.0 if tau >= 400 else 1e9)
    assert p.finish_reason == "single_threshold"
    assert p.line is None


def test_works_with_real_forbidden_zones():
    p = AutoRiseTimePlanner(is_forbidden=is_tau_forbidden, max_rise_times=6)
    tested = run(p, line())
    assert not any(is_tau_forbidden(t) for t in tested)


def test_fit_line():
    assert fit_line([(100, 30.0)]) is None
    a, b = fit_line([(100, 30.0), (300, 50.0)])
    assert abs(a - 20.0) < 1e-9 and abs(b - 0.1) < 1e-12


def test_rheobase_chronaxie():
    # G = 20 + 0.1 * tau  ->  rheobase 20 mT/m, chronaxie 200 us
    r, c = rheobase_chronaxie(20.0, 0.1)
    assert abs(r - 20.0) < 1e-9 and abs(c - 200.0) < 1e-9
    # Weiss form: G = G_rheo * (1 + tau / c); G(c) = 2 * G_rheo
    assert abs(r * (1 + 300 / c) - (20.0 + 0.1 * 300)) < 1e-9
    assert abs(r * (1 + c / c) - 2 * r) < 1e-9
    # negative slope: still an exact rewriting, with a negative chronaxie
    r, c = rheobase_chronaxie(100.0, -0.5)
    assert abs(r - 100.0) < 1e-9 and abs(c + 200.0) < 1e-9
    assert rheobase_chronaxie(20.0, 0.0) is None
    assert rheobase_chronaxie(0.0, 0.1) is None


def test_format_line_equation():
    assert format_line_equation(20.0, 0.1) == "G = 20.0\u00b7(1 + \u03c4/200)"
    assert format_line_equation(100.0, -0.5) == "G = 100.0\u00b7(1 \u2212 \u03c4/200)"
    assert format_line_equation(20.0, 0.0) == "G = 20.0 + 0.000\u00b7\u03c4"
