"""Logic behind the Software Defect Prioritisation Tool, kept free of Streamlit so it can be tested.

Rules from the proposal (prototype section):
* The tool only *loads* the saved per-dataset pipelines in ``models/``. It never trains on uploads.
* Uploaded files are validated before anything is scored; problems are reported, never silently fixed.
* Recall@20%LOC is shown only when the upload has a ``defective`` column, and it is computed with the
  same function as the research code (``src.evaluation.evaluate_scores``).
* The Random baseline only makes sense when there are labels to score, so it appears only in labelled mode.
* If uploaded modules are identical to modules a model was trained on, the user is warned: recall on
  training modules is optimistic for the ML strategies.
"""
from __future__ import annotations

import io
import json
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from src import config, evaluation as ev
from src.run_experiments import EFFORT_SUFFIX, row_fingerprints

MODELS_DIR = config.MODELS_DIR
ID_COL = "module_id"
LABEL_COL = config.LABEL_COL
MAX_ROWS = 100_000
DISPLAY_SEED = config.RANDOM_SEED
LABEL_VALUES = {"1": 1, "0": 0, "1.0": 1, "0.0": 0, "y": 1, "n": 0,
                "yes": 1, "no": 0, "true": 1, "false": 0}

HEURISTICS = ("Largest first", "Smallest first", "Most complex first")
MODEL_ORDER = ("Logistic Regression", "Random Forest", "Naive Bayes")


# ------------------------------------------------------------------------------------- models
@dataclass
class ModelBundle:
    dataset: str
    model: str
    pipeline: object
    meta: dict
    train_fingerprints: set


def available_datasets(models_dir: Path = MODELS_DIR) -> list[str]:
    manifest = json.loads((models_dir / "models_manifest.json").read_text())
    return sorted({m["dataset"] for m in manifest})


def load_bundles(dataset: str, models_dir: Path = MODELS_DIR) -> dict[str, ModelBundle]:
    """Load the three saved pipelines trained on ``dataset``. Nothing is (re)trained here."""
    manifest = json.loads((models_dir / "models_manifest.json").read_text())
    out = {}
    for meta in manifest:
        if meta["dataset"] != dataset:
            continue
        slug = meta["model"].lower().replace(" ", "_")
        b = joblib.load(models_dir / f"{dataset}_{slug}.joblib")
        out[meta["model"]] = ModelBundle(dataset, meta["model"], b["pipeline"], b["meta"],
                                         b["train_fingerprints"])
    if not out:
        raise FileNotFoundError(f"no saved models for dataset {dataset!r} in {models_dir}")
    return {m: out[m] for m in MODEL_ORDER if m in out}


def version_warning(bundles: dict[str, ModelBundle]) -> str | None:
    trained = {b.meta["sklearn_version"] for b in bundles.values()}
    if trained != {sklearn.__version__}:
        return (f"Models were saved with scikit-learn {', '.join(sorted(trained))} but "
                f"{sklearn.__version__} is installed. Install the versions in requirements-lock.txt.")
    return None


def required_columns(bundles: dict[str, ModelBundle]) -> list[str]:
    """Union of model features plus the LOC and complexity columns used by the heuristics."""
    cols: list[str] = []
    for b in bundles.values():
        cols += [c for c in b.meta["features"] if c not in cols]
    for c in (config.LOC_COL, config.COMPLEXITY_COL):
        if c not in cols:
            cols.append(c)
    return cols


def template_csv(bundles: dict[str, ModelBundle]) -> bytes:
    """An empty CSV with the expected header, for users preparing their own files."""
    return (",".join([ID_COL, *required_columns(bundles), LABEL_COL]) + "\n").encode()


# --------------------------------------------------------------------------------- validation
@dataclass
class Validated:
    ok: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    X: pd.DataFrame | None = None        # required metric columns, float
    ids: pd.Series | None = None
    y: np.ndarray | None = None          # None = unlabelled mode

    @property
    def labelled(self) -> bool:
        return self.y is not None


def read_csv(data: bytes | str) -> tuple[pd.DataFrame | None, str | None]:
    """Parse uploaded bytes. Returns (frame, error message)."""
    if isinstance(data, str):
        data = data.encode()
    if not data or not data.strip():
        return None, "The file is empty."
    try:
        df = pd.read_csv(io.BytesIO(data), encoding="utf-8-sig", skipinitialspace=True)
    except UnicodeDecodeError:
        return None, "The file is not UTF-8 text. Save it as a CSV (UTF-8) and try again."
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as e:
        return None, f"The file could not be read as CSV: {str(e).splitlines()[0]}"
    df.columns = [str(c).strip() for c in df.columns]
    return df, None


def _rows(idx, limit: int = 5) -> str:
    rows = [str(i + 2) for i in idx[:limit]]          # +2: header line and 1-based numbering
    more = f" and {len(idx) - limit} more" if len(idx) > limit else ""
    return ", ".join(rows) + more


def validate(df: pd.DataFrame, bundles: dict[str, ModelBundle]) -> Validated:
    """Check an uploaded table against what the saved models need. Nothing is fixed silently."""
    v = Validated(ok=False)
    req = required_columns(bundles)

    dupes = sorted({c for c in df.columns if list(df.columns).count(c) > 1})
    if dupes:
        v.errors.append(f"Duplicate column names: {', '.join(dupes)}.")
        return v
    if len(df) == 0:
        v.errors.append("The file has a header but no modules.")
        return v
    if len(df) > MAX_ROWS:
        v.errors.append(f"The file has {len(df):,} rows; the limit is {MAX_ROWS:,}.")
        return v

    missing = [c for c in req if c not in df.columns]
    if missing:
        lower = {c.lower(): c for c in df.columns}
        hints = [f"{c} (found '{lower[c.lower()]}': names are case-sensitive)"
                 for c in missing if c.lower() in lower]
        v.errors.append(f"Missing {len(missing)} required column(s): {', '.join(missing)}.")
        if hints:
            v.errors.append("Possible case mismatch: " + "; ".join(hints) + ".")
        return v

    X = df[req].apply(pd.to_numeric, errors="coerce")
    for c in req:
        bad = np.flatnonzero(X[c].isna() & df[c].notna())
        if len(bad):
            v.errors.append(f"Column {c} has non-numeric values in row(s) {_rows(bad)} "
                            f"(e.g. '{df[c].iloc[bad[0]]}').")
    for c in req:
        miss = np.flatnonzero(df[c].isna())
        if len(miss):
            v.errors.append(f"Column {c} has missing values in row(s) {_rows(miss)}.")
    if v.errors:
        return v

    X = X.astype(float)
    inf = np.flatnonzero(~np.isfinite(X.to_numpy()).all(axis=1))
    if len(inf):
        v.errors.append(f"Infinite values in row(s) {_rows(inf)}.")
    neg_cols = [c for c in req if (X[c] < 0).any()]
    if neg_cols:
        v.errors.append(f"Negative values in {', '.join(neg_cols)}: static code metrics cannot be negative.")
    zero_loc = np.flatnonzero(X[config.LOC_COL] <= 0)
    if len(zero_loc):
        v.errors.append(f"{config.LOC_COL} must be greater than 0 (row(s) {_rows(zero_loc)}); "
                        "the inspection budget is measured in lines of code.")
    if v.errors:
        return v

    # module identifiers
    if ID_COL in df.columns:
        ids = df[ID_COL].astype(str).str.strip()
        blank = np.flatnonzero(df[ID_COL].isna() | (ids == ""))
        if len(blank):
            v.errors.append(f"{ID_COL} is blank in row(s) {_rows(blank)}.")
            return v
        dup = ids[ids.duplicated(keep=False)]
        if len(dup):
            v.warnings.append(f"{dup.nunique()} {ID_COL} value(s) appear more than once "
                              f"(e.g. '{dup.iloc[0]}'); rows are still ranked separately.")
    else:
        ids = pd.Series([f"row_{i + 1}" for i in range(len(df))])
        v.notes.append(f"No {ID_COL} column, so modules are named by row number (row_1, row_2, …).")
    ids.index = X.index

    # optional labels
    y = None
    if LABEL_COL in df.columns:
        raw = df[LABEL_COL].astype(str).str.strip().str.lower()
        mapped = raw.map(LABEL_VALUES)
        bad = np.flatnonzero(mapped.isna())
        if len(bad):
            v.errors.append(f"Column {LABEL_COL} must be 0/1 (or Y/N); bad value(s) in row(s) {_rows(bad)}.")
            return v
        y = mapped.to_numpy(int)
        if y.sum() == 0:
            v.warnings.append(f"The {LABEL_COL} column has no defective modules, so recall cannot be "
                              "calculated. Showing rankings only.")
            y = None
        elif y.sum() < 5:
            v.warnings.append(f"Only {y.sum()} defective module(s): recall values will be very coarse.")

    extra = [c for c in df.columns if c not in req and c not in (ID_COL, LABEL_COL)]
    if extra:
        v.notes.append(f"Ignored {len(extra)} column(s) the models do not use: "
                       f"{', '.join(extra[:8])}{' …' if len(extra) > 8 else ''}.")
    if len(df) < 10:
        v.warnings.append("Fewer than 10 modules: a 20% LOC budget may cover only one or two of them.")

    v.ok, v.X, v.ids, v.y = True, X, ids, y
    return v


def in_sample_share(X: pd.DataFrame, bundles: dict[str, ModelBundle]) -> float:
    """Fraction of uploaded modules whose metric values exactly match a training module."""
    b = next(iter(bundles.values()))                   # all models share the dataset's modules
    fps = row_fingerprints(X[b.meta["features"]].astype(float))
    return float(np.mean([f in b.train_fingerprints for f in fps]))


# ------------------------------------------------------------------------------------ scoring
def strategy_scores(X: pd.DataFrame, bundles: dict[str, ModelBundle], effort_aware: bool,
                    include_random: bool) -> dict[str, tuple[np.ndarray, str]]:
    """name -> (score, kind). Higher score = inspect earlier."""
    loc = X[config.LOC_COL].to_numpy(float)
    out = {}
    for name, b in bundles.items():
        p = b.pipeline.predict_proba(X[b.meta["features"]])[:, 1]
        out[name] = (p, "model")
        if effort_aware:
            out[name + EFFORT_SUFFIX] = (p / loc, "model (effort-aware, supplementary)")
    for name, s in ev.heuristic_scores(loc, X[config.COMPLEXITY_COL].to_numpy(float)).items():
        if name in HEURISTICS or (name == "Random" and include_random):
            out[name] = (s, "heuristic")
    return out


def ranked_table(score: np.ndarray, X: pd.DataFrame, ids: pd.Series, y: np.ndarray | None,
                 budget: float = 0.20, seed: int = DISPLAY_SEED) -> pd.DataFrame:
    """One inspection order for display/export: score descending, ties broken by a seeded draw."""
    rng = np.random.default_rng(seed)
    order = ev.tie_broken_orders(score, 1, rng)[0]
    loc = X[config.LOC_COL].to_numpy(float)[order]
    k = int(ev.inspected_count(loc, budget)[0])
    t = pd.DataFrame({
        "rank": np.arange(1, len(order) + 1),
        ID_COL: ids.to_numpy()[order],
        "score": np.asarray(score, float)[order],
        config.LOC_COL: loc,
        config.COMPLEXITY_COL: X[config.COMPLEXITY_COL].to_numpy(float)[order],
        "cumulative_LOC_pct": 100 * np.cumsum(loc) / loc.sum(),
        f"within_{int(round(budget * 100))}pct_LOC_budget": np.arange(len(order)) < k,
    })
    if y is not None:
        t[LABEL_COL] = y[order]
    return t


def tied_share(score: np.ndarray) -> float:
    """Fraction of modules that share their score with at least one other module."""
    s = pd.Series(np.asarray(score, float))
    return float(s.duplicated(keep=False).mean())


def labelled_results(scores: dict[str, tuple[np.ndarray, str]], X: pd.DataFrame, y: np.ndarray,
                     seed: int = config.RANDOM_SEED) -> pd.DataFrame:
    """Recall at 10/20/30% LOC and top-20%-modules for each strategy, via the research function."""
    loc = X[config.LOC_COL].to_numpy(float)
    rows = []
    for i, (name, (s, kind)) in enumerate(scores.items()):
        rng = np.random.default_rng([seed, i])
        draws = ev.RANDOM_DRAWS if name == "Random" else ev.TIE_DRAWS
        r = ev.evaluate_scores(s, loc, y, rng, draws=draws)
        rows.append({"strategy": name, "kind": kind,
                     "Recall@20%LOC": 100 * r["recall_20LOC"],
                     "Recall@10%LOC": 100 * r["recall_10LOC"],
                     "Recall@30%LOC": 100 * r["recall_30LOC"],
                     "Recall@top20%modules": 100 * r["recall_20mod"]})
    return pd.DataFrame(rows).sort_values("Recall@20%LOC", ascending=False, ignore_index=True)


def export_all(tables: dict[str, pd.DataFrame], dataset: str) -> bytes:
    """All rankings in one long CSV (one block per strategy)."""
    frames = [t.assign(strategy=name, models_trained_on=dataset) for name, t in tables.items()]
    out = pd.concat(frames, ignore_index=True)
    first = ["strategy", "models_trained_on"]
    return out[first + [c for c in out.columns if c not in first]].to_csv(
        index=False, lineterminator="\n").encode()
