import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src import metric_analysis as ma


def test_spearman_matches_scipy():
    rng = np.random.default_rng(0)
    X = rng.poisson(5, size=(200, 3)).astype(float)
    y = (X[:, 0] + rng.normal(0, 2, 200) > 5).astype(int)
    ours = ma.spearman_with_label(X, y)
    ref = [spearmanr(X[:, j], y).statistic for j in range(3)]
    assert np.allclose(ours, ref)


def test_partial_removes_confounder():
    # metric and label both depend only on z: raw rho is large, partial rho is near 0
    rng = np.random.default_rng(1)
    z = rng.exponential(10, 5000)
    x = z * rng.uniform(0.9, 1.1, 5000)
    y = (z + rng.normal(0, 3, 5000) > 10).astype(int)
    assert ma.spearman_with_label(x[:, None], y)[0] > 0.5
    assert abs(ma.partial_spearman(x[:, None], y, z)[0]) < 0.05


def test_partial_keeps_independent_signal():
    rng = np.random.default_rng(2)
    z = rng.normal(size=3000)
    x = rng.normal(size=3000)
    y = (x + rng.normal(0, 0.5, 3000) > 0).astype(int)
    assert ma.partial_spearman(x[:, None], y, z)[0] > 0.5


def test_cliffs_delta_hand_cases():
    y = np.array([1, 1, 0, 0])
    assert ma.cliffs_delta(np.array([3, 4, 1, 2]), y) == 1.0
    assert ma.cliffs_delta(np.array([1, 2, 3, 4]), y) == -1.0
    # pairs (pos,neg): (2,2)=tie, (2,1)=+, (3,2)=+, (3,1)=+ -> 3/4
    assert ma.cliffs_delta(np.array([2, 3, 2, 1]), y) == 0.75
    assert ma.cliffs_label(0.1) == "negligible" and ma.cliffs_label(-0.5) == "large"


def test_bootstrap_keeps_class_counts_and_ci_brackets_estimate():
    rng = np.random.default_rng(3)
    y = np.array([1] * 30 + [0] * 170)
    idx = ma.stratified_bootstrap_indices(y, 50, seed=0)
    assert (y[idx].sum(axis=1) == 30).all()
    X = (rng.normal(size=(200, 2)) + y[:, None]).astype(float)
    lo, hi = ma.bootstrap_ci(ma.spearman_with_label, X, y, n_boot=500)
    est = ma.spearman_with_label(X, y)
    assert ((lo <= est) & (est <= hi)).all()


def test_association_table_on_toy_data():
    df = pd.DataFrame({"module_id": range(40),
                       "LOC_TOTAL": np.arange(1, 41, dtype=float),
                       "CYCLOMATIC_COMPLEXITY": np.arange(40) % 7 + 1.0,
                       "defective": [0] * 30 + [1] * 10})
    t = ma.association_table(df, "TOY", n_boot=100)
    loc = t.set_index("metric").loc["LOC_TOTAL"]
    assert loc.rho > 0.5 and np.isnan(loc.partial_rho_LOC) and loc.cliffs_delta == 1.0
