"""Effort-aware evaluation of inspection orders (Theme B).

Shared by the research code and the Streamlit tool, so both compute Recall@20%LOC identically.

Definitions (proposal Section 4.5)
-----------------------------------
* A *strategy* gives every module a score; modules are inspected from the highest score down.
* Budget B = fraction x total LOC of the modules being ranked (a test fold).
* Modules are inspected in ranked order and inspection **stops at the first module that would
  take the cumulative LOC above B** (no partial credit, no skipping ahead to smaller modules).
* Recall@B = defective modules inspected / all defective modules in the fold.
* Ties in the score are broken uniformly at random and the result is averaged over many draws,
  so no strategy benefits from the file order of the data.
"""
from __future__ import annotations

import numpy as np

LOC_BUDGETS = (0.10, 0.20, 0.30)   # 0.20 is the primary budget
MODULE_BUDGET = 0.20               # secondary: top 20% of modules by count
TIE_DRAWS = 200                    # random tie-breaks for score-based strategies
RANDOM_DRAWS = 1000                # draws for the random-order baseline (proposal: 1,000 per fold)


def inspected_count(loc_in_order: np.ndarray, frac: float) -> np.ndarray:
    """How many modules fit in the budget, for each row of ``loc_in_order`` (shape draws x n)."""
    loc_in_order = np.atleast_2d(loc_in_order)
    budget = frac * loc_in_order[0].sum()
    return _prefix_within(np.cumsum(loc_in_order, axis=1), budget)


def _prefix_within(cum: np.ndarray, budget: float) -> np.ndarray:
    within = cum <= budget + 1e-9
    # cum is increasing (LOC > 0), so 'within' is a run of True then False; count the run
    return within.sum(axis=1)


def tie_broken_orders(score: np.ndarray, draws: int, rng: np.random.Generator) -> np.ndarray:
    """``draws`` inspection orders (row = order of indices): score descending, ties at random."""
    n = len(score)
    tiebreak = rng.random((draws, n))
    key = np.broadcast_to(-np.asarray(score, float), (draws, n))
    return np.lexsort((tiebreak, key), axis=-1)


def recall_at_loc_budget(orders: np.ndarray, loc: np.ndarray, y: np.ndarray, frac: float) -> float:
    """Mean Recall@frac*LOC over the given orders."""
    orders = np.atleast_2d(orders)
    k = _prefix_within(np.cumsum(loc[orders], axis=1), frac * loc.sum())
    hits = np.cumsum(y[orders], axis=1)
    found = np.where(k > 0, hits[np.arange(len(k)), np.maximum(k - 1, 0)], 0)
    return float(found.mean() / y.sum())


def recall_at_module_budget(orders: np.ndarray, y: np.ndarray, frac: float = MODULE_BUDGET) -> float:
    """Mean recall when the top floor(frac * n) modules are inspected, whatever their size."""
    orders = np.atleast_2d(orders)
    k = int(np.floor(frac * orders.shape[1]))
    return float(y[orders[:, :k]].sum(axis=1).mean() / y.sum())


def gain_curve(orders: np.ndarray, loc: np.ndarray, y: np.ndarray,
               grid: np.ndarray = np.linspace(0, 1, 101)) -> np.ndarray:
    """Mean recall at each LOC fraction in ``grid`` (same stopping rule)."""
    return np.array([recall_at_loc_budget(orders, loc, y, f) for f in grid])


def evaluate_scores(score, loc, y, rng, draws=TIE_DRAWS, budgets=LOC_BUDGETS, curve=False) -> dict:
    """All effort metrics for one strategy's scores on one set of modules."""
    loc = np.asarray(loc, float)
    y = np.asarray(y, int)
    if y.sum() == 0:
        raise ValueError("no defective modules: recall is undefined")
    if (loc <= 0).any():
        raise ValueError("LOC must be positive for every module")
    orders = tie_broken_orders(score, draws, rng)
    out = {f"recall_{int(round(b * 100))}LOC": recall_at_loc_budget(orders, loc, y, b) for b in budgets}
    out["recall_20mod"] = recall_at_module_budget(orders, y)
    out["LOC_inspected_20"] = float(np.mean(
        [loc[o[: _prefix_within(np.cumsum(loc[o])[None], 0.2 * loc.sum())[0]]].sum() / loc.sum()
         for o in orders[:20]]))
    if curve:
        out["curve"] = gain_curve(orders, loc, y)
    return out


# ---------------------------------------------------------------- heuristic scores
def heuristic_scores(loc: np.ndarray, cc: np.ndarray) -> dict[str, np.ndarray]:
    """Scores for the simple heuristics (higher = inspect earlier)."""
    loc = np.asarray(loc, float)
    return {
        "Largest first": loc,
        "Smallest first": -loc,
        "Most complex first": np.asarray(cc, float),
        "Random": np.zeros_like(loc),          # all tied -> uniformly random order
    }
