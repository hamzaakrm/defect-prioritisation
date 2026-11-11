"""Hand-calculated cases for the Recall@budget rule (shared with the Streamlit tool)."""
import numpy as np
import pytest

from src import evaluation as ev

RNG = np.random.default_rng(0)


def test_stop_at_first_module_that_exceeds_budget():
    # LOC 10,20,30,40 (total 100) -> 20% budget = 20 LOC.
    # Order by score: module 0 (10 LOC), then module 3 (40 LOC) would exceed -> stop, even though
    # module 1 (20 LOC) would still fit. Only module 0 inspected.
    loc = np.array([10, 20, 30, 40.])
    y = np.array([1, 1, 0, 1])
    score = np.array([4, 1, 2, 3.])
    r = ev.evaluate_scores(score, loc, y, RNG, draws=1)
    assert r["recall_20LOC"] == pytest.approx(1 / 3)


def test_exact_budget_is_included():
    loc = np.array([10, 10, 30, 50.])
    y = np.array([1, 1, 0, 0])
    r = ev.evaluate_scores(np.array([4, 3, 2, 1.]), loc, y, RNG, draws=1)
    assert r["recall_20LOC"] == 1.0           # 10 + 10 = 20 = budget exactly
    assert r["recall_10LOC"] == 0.5


def test_first_module_bigger_than_budget_inspects_nothing():
    loc = np.array([90, 5, 5.])
    y = np.array([1, 1, 0])
    r = ev.evaluate_scores(ev.heuristic_scores(loc, loc)["Largest first"], loc, y, RNG, draws=1)
    assert r["recall_20LOC"] == 0.0
    r = ev.evaluate_scores(ev.heuristic_scores(loc, loc)["Smallest first"], loc, y, RNG, draws=50)
    assert r["recall_20LOC"] == pytest.approx(0.5)   # both 5-LOC modules fit (10 <= 20)


def test_module_budget_counts_modules_not_lines():
    # 10 modules -> top 2 by count. Largest first inspects the 100- and 50-LOC modules.
    loc = np.array([100, 50, 1, 1, 1, 1, 1, 1, 1, 1.])
    y = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 1])
    r = ev.evaluate_scores(loc, loc, y, RNG, draws=1)
    assert r["recall_20mod"] == 0.5
    assert r["recall_20LOC"] == 0.0          # 20% of 158 LOC = 31.6 < 100: nothing fits


def test_ties_are_averaged_not_file_order():
    # all scores tied: expected recall at 50% LOC with 4 equal modules and 1 defective = 2/4
    loc = np.ones(4) * 10
    y = np.array([1, 0, 0, 0])
    r = ev.recall_at_loc_budget(ev.tie_broken_orders(np.zeros(4), 20000, RNG), loc, y, 0.5)
    assert r == pytest.approx(0.5, abs=0.02)


def test_random_baseline_expected_recall_near_budget():
    rng = np.random.default_rng(1)
    loc = rng.integers(1, 50, 300).astype(float)
    y = (rng.random(300) < 0.2).astype(int)
    r = ev.evaluate_scores(np.zeros(300), loc, y, rng, draws=1000)
    assert r["recall_20LOC"] == pytest.approx(0.2, abs=0.03)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        ev.evaluate_scores(np.ones(3), np.ones(3), np.zeros(3, int), RNG)
    with pytest.raises(ValueError):
        ev.evaluate_scores(np.ones(3), np.array([1, 0, 2.]), np.array([1, 0, 0]), RNG)


def test_gain_curve_monotone_and_complete():
    loc = np.array([5, 10, 15, 20.])
    y = np.array([0, 1, 1, 0])
    c = ev.gain_curve(ev.tie_broken_orders(np.array([1, 2, 3, 4.]), 5, RNG), loc, y)
    assert c[0] == 0 and c[-1] == 1 and np.all(np.diff(c) >= 0)


def test_fold_rule():
    from src import config
    assert config.n_folds_for(46) == 5 and config.n_folds_for(63) == 10 and config.n_folds_for(294) == 10
