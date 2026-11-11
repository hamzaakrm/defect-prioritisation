"""Theme A (Objective O2): associations between static code metrics and recorded defects.

All statistics are rank-based, because the MDP metrics are heavily right-skewed and full of ties.
Uncertainty is shown with stratified bootstrap percentile intervals; no significance tests are used
(proposal Section 4.6). Results are per dataset, never pooled.

Run from the repository root:  python -m src.metric_analysis
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from . import config

N_BOOT = 2000
CI_LEVEL = 0.95


# ---------------------------------------------------------------- core statistics
def _rank_cols(a: np.ndarray) -> np.ndarray:
    """Average ranks down each column (ties get the mean rank, as in Spearman's rho)."""
    return rankdata(a, axis=0)


def _pearson_cols(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pearson correlation of each column of ``a`` with vector ``b``. Constant columns -> NaN."""
    a = a - a.mean(axis=0)
    b = b - b.mean()
    denom = np.sqrt((a ** 2).sum(axis=0) * (b ** 2).sum())
    with np.errstate(invalid="ignore", divide="ignore"):
        return (a * b[:, None]).sum(axis=0) / denom


def _residualise(a: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Residuals of each column of ``a`` after least-squares regression on ``z`` (with intercept)."""
    zc = z - z.mean()
    ac = a - a.mean(axis=0)
    beta = (ac * zc[:, None]).sum(axis=0) / (zc ** 2).sum()
    return ac - np.outer(zc, beta)


def spearman_with_label(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Spearman's rho between each metric (column of X) and the 0/1 label."""
    return _pearson_cols(_rank_cols(X), rankdata(y))


def partial_spearman(X: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Partial Spearman correlation of each metric with the label, controlling for ``z`` (LOC).

    Ranks every variable, removes the linear effect of rank(z) from rank(metric) and from
    rank(label), then correlates the residuals (Conover, 1999).
    """
    rz = rankdata(z)
    rx = _residualise(_rank_cols(X), rz)
    ry = _residualise(rankdata(y)[:, None], rz)[:, 0]
    return _pearson_cols(rx, ry)


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """Cliff's delta: P(defective > clean) - P(defective < clean) for one metric."""
    pos, neg = x[y == 1], x[y == 0]
    n_pos, n_neg = len(pos), len(neg)
    # rank-sum identity: delta = 2*U/(n_pos*n_neg) - 1, with U the Mann-Whitney statistic
    r = rankdata(np.concatenate([pos, neg]))
    u = r[:n_pos].sum() - n_pos * (n_pos + 1) / 2
    return 2 * u / (n_pos * n_neg) - 1


def cliffs_label(d: float) -> str:
    """Romano et al. (2006) thresholds."""
    a = abs(d)
    return "negligible" if a < 0.147 else "small" if a < 0.33 else "medium" if a < 0.474 else "large"


def stratified_bootstrap_indices(y: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    """Bootstrap row indices that keep the number of defective and clean modules fixed."""
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    return np.hstack([rng.choice(pos, size=(n_boot, len(pos))),
                      rng.choice(neg, size=(n_boot, len(neg)))])


def bootstrap_ci(stat_fn, X, y, *extra, n_boot=N_BOOT, seed=config.RANDOM_SEED, level=CI_LEVEL):
    """Percentile CI for a vector-valued statistic ``stat_fn(X, y, *extra)``."""
    idx = stratified_bootstrap_indices(y, n_boot, seed)
    reps = np.vstack([stat_fn(X[i], y[i], *(e[i] for e in extra)) for i in idx])
    with warnings.catch_warnings():  # a metric identical to the control gives all-NaN partials
        warnings.simplefilter("ignore", RuntimeWarning)
        lo, hi = np.nanpercentile(reps, [(1 - level) / 2 * 100, (1 + level) / 2 * 100], axis=0)
    return lo, hi


# ---------------------------------------------------------------- per-dataset tables
def load_clean(name: str) -> pd.DataFrame:
    return pd.read_csv(config.PROCESSED_DIR / f"{name}_clean.csv")


def metric_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in ("module_id", config.LABEL_COL)]


def association_table(df: pd.DataFrame, dataset: str, n_boot: int = N_BOOT,
                      seed: int = config.RANDOM_SEED) -> pd.DataFrame:
    cols = metric_columns(df)
    X = df[cols].to_numpy(float)
    y = df[config.LABEL_COL].to_numpy(int)
    z = df[config.LOC_COL].to_numpy(float)

    rho = spearman_with_label(X, y)
    rho_lo, rho_hi = bootstrap_ci(spearman_with_label, X, y, n_boot=n_boot, seed=seed)
    prho = partial_spearman(X, y, z)
    prho_lo, prho_hi = bootstrap_ci(partial_spearman, X, y, z, n_boot=n_boot, seed=seed)
    rho_loc = _pearson_cols(_rank_cols(X), rankdata(z))
    deltas = np.array([cliffs_delta(X[:, j], y) for j in range(X.shape[1])])

    out = pd.DataFrame({
        "dataset": dataset, "metric": cols,
        "rho": rho, "rho_lo": rho_lo, "rho_hi": rho_hi,
        "partial_rho_LOC": prho, "partial_lo": prho_lo, "partial_hi": prho_hi,
        "rho_with_LOC": rho_loc,
        "cliffs_delta": deltas,
        "median_defective": df.loc[df[config.LABEL_COL] == 1, cols].median().to_numpy(),
        "median_clean": df.loc[df[config.LABEL_COL] == 0, cols].median().to_numpy(),
    })
    out.loc[out.metric == config.LOC_COL, ["partial_rho_LOC", "partial_lo", "partial_hi"]] = np.nan
    out["effect_size"] = out.cliffs_delta.map(cliffs_label)
    out["ci_excludes_0"] = (out.rho_lo > 0) | (out.rho_hi < 0)
    out["partial_ci_excludes_0"] = (out.partial_lo > 0) | (out.partial_hi < 0)
    out["rank_in_dataset"] = out.rho.rank(ascending=False, method="min").astype(int)
    return out.sort_values("rho", ascending=False).reset_index(drop=True)


def consistency_table(assoc: pd.DataFrame) -> pd.DataFrame:
    """Metrics present in every study dataset: is the direction and strength consistent?"""
    n = assoc.dataset.nunique()
    common = assoc.groupby("metric").dataset.nunique().pipe(lambda s: s[s == n].index)
    a = assoc[assoc.metric.isin(common)]
    wide = a.pivot(index="metric", columns="dataset",
                   values=["rho", "partial_rho_LOC", "rank_in_dataset"])
    wide.columns = [f"{v}_{d}" for v, d in wide.columns]
    g = a.groupby("metric")
    wide["rho_CI>0_in_all"] = g.rho_lo.min() > 0
    wide["partial_CI>0_in"] = g.apply(lambda t: int((t.partial_lo > 0).sum()), include_groups=False)
    wide["partial_CI<0_in"] = g.apply(lambda t: int((t.partial_hi < 0).sum()), include_groups=False)
    wide["mean_rho"] = g.rho.mean()
    return wide.sort_values("mean_rho", ascending=False).reset_index()


def size_band_table(df: pd.DataFrame, dataset: str, n_bands: int = 5) -> pd.DataFrame:
    """Defect rate and defect density by LOC quintile.

    Modules are ordered by LOC (ties broken by file order) and cut into equal-sized bands.
    ``defective_per_KLOC`` = defective modules per 1,000 LOC in the band: what an effort-aware
    inspector gains per line read. It decides whether largest-first or smallest-first suits an
    LOC budget, which a plain correlation with the label cannot show.
    """
    loc = df[config.LOC_COL]
    band = pd.qcut(loc.rank(method="first"), n_bands, labels=[f"Q{i}" for i in range(1, n_bands + 1)])
    g = df.groupby(band, observed=True)
    out = pd.DataFrame({
        "modules": g.size(),
        "LOC_min": g[config.LOC_COL].min(), "LOC_max": g[config.LOC_COL].max(),
        "defective": g[config.LABEL_COL].sum(),
        "share_of_all_LOC_%": 100 * g[config.LOC_COL].sum() / loc.sum(),
    })
    out["share_of_all_defective_%"] = 100 * out.defective / df[config.LABEL_COL].sum()
    out["defect_rate_%"] = 100 * out.defective / out.modules
    out["defective_per_KLOC"] = 1000 * out.defective / g[config.LOC_COL].sum()
    out.insert(0, "dataset", dataset)
    return out.reset_index(names="LOC_band")


def run(n_boot: int = N_BOOT) -> tuple[pd.DataFrame, pd.DataFrame]:
    assoc = pd.concat([association_table(load_clean(d), d, n_boot=n_boot)
                       for d in config.STUDY_DATASETS], ignore_index=True)
    cons = consistency_table(assoc)
    bands = pd.concat([size_band_table(load_clean(d), d) for d in config.STUDY_DATASETS], ignore_index=True)
    bands.round(3).to_csv(config.TABLES_DIR / "02_size_bands.csv", index=False, lineterminator="\n")
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    assoc.round(4).to_csv(config.TABLES_DIR / "02_metric_associations.csv", index=False, lineterminator="\n")
    cons.round(4).to_csv(config.TABLES_DIR / "02_cross_dataset_consistency.csv", index=False, lineterminator="\n")
    return assoc, cons


if __name__ == "__main__":
    a, c = run()
    print(c.to_string())
