"""Theme B (Objective O3): cross-validated comparison of ML rankings with simple heuristics.

For every dataset and every outer fold of a repeated stratified k-fold:
  1. fit LR, RF and NB on the training folds (tuning LR/RF on an inner CV of the training folds only);
  2. score the test fold with each model and each heuristic;
  3. compute Recall at 10/20/30% LOC, recall at the top 20% of modules, a cumulative-gain curve,
     and (models only) ROC-AUC and MCC at a 0.5 threshold.
Every strategy is evaluated on exactly the same test folds, so differences are paired.

Also: permutation importance for LR and RF (first repeat only) and final per-dataset pipelines,
trained on all modules, saved for the Streamlit tool.

Run from the repository root:  python -m src.run_experiments   (about 10-20 minutes on 2 cores)
"""
from __future__ import annotations

import hashlib
import json
import sys
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed
from sklearn.inspection import permutation_importance
from sklearn.metrics import matthews_corrcoef, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

from . import config, evaluation as ev, models as md
from .metric_analysis import load_clean, metric_columns

EFFORT_SUFFIX = " ÷ LOC"   # effort-aware variant: predicted risk per line of code


def row_fingerprints(X: pd.DataFrame) -> list[str]:
    """Short hash of each module's metric values, used by the tool to warn about in-sample uploads."""
    vals = X.round(6).astype(str).agg("|".join, axis=1)
    return [hashlib.sha1(v.encode()).hexdigest()[:16] for v in vals]


def run_fold(dataset, cols, X, y, loc, cc, split_id, k, train, test, do_importance):
    seed = config.RANDOM_SEED
    rng = np.random.default_rng([seed, split_id])
    rep, fold = divmod(split_id, k)
    Xtr, Xte, ytr, yte = X.iloc[train], X.iloc[test], y[train], y[test]
    base = {"dataset": dataset, "repeat": rep, "fold": fold, "n_test": len(test), "n_defective_test": int(yte.sum())}
    rows, curves, params, imps = [], [], [], []

    scores = dict(ev.heuristic_scores(loc[test], cc[test]))
    kinds = {name: "heuristic" for name in scores}
    probs = {}
    for name, (pipe, grid) in md.make_models(seed).items():
        est, best = md.fit_model(pipe, grid, Xtr, ytr, seed=seed, n_jobs=1)
        p = est.predict_proba(Xte)[:, 1]
        probs[name] = p
        scores[name], kinds[name] = p, "model"
        scores[name + EFFORT_SUFFIX], kinds[name + EFFORT_SUFFIX] = p / loc[test], "model (effort-aware)"
        params.append({**base, "model": name, **{k_.replace("clf__", ""): v for k_, v in best.items()}})
        if do_importance and name in ("Logistic Regression", "Random Forest"):
            r = permutation_importance(est, Xte, yte, scoring="roc_auc", n_repeats=10,
                                       random_state=seed, n_jobs=1)
            imps += [{**base, "model": name, "metric": c, "importance": m, "importance_sd": s}
                     for c, m, s in zip(cols, r.importances_mean, r.importances_std)]

    for name, s in scores.items():
        draws = ev.RANDOM_DRAWS if name == "Random" else ev.TIE_DRAWS
        res = ev.evaluate_scores(s, loc[test], yte, rng, draws=draws, curve=True)
        curve = res.pop("curve")
        row = {**base, "strategy": name, "kind": kinds[name], **res}
        if name in probs:
            row["roc_auc"] = roc_auc_score(yte, probs[name])
            row["mcc_0.5"] = matthews_corrcoef(yte, (probs[name] >= 0.5).astype(int))
        rows.append(row)
        curves.append({**base, "strategy": name, "curve": curve})
    return rows, curves, params, imps


def run_dataset(dataset: str, n_jobs: int = -1):
    df = load_clean(dataset)
    cols = metric_columns(df)
    X, y = df[cols], df[config.LABEL_COL].to_numpy(int)
    loc, cc = df[config.LOC_COL].to_numpy(float), df[config.COMPLEXITY_COL].to_numpy(float)
    k = config.n_folds_for(int(y.sum()))
    cv = RepeatedStratifiedKFold(n_splits=k, n_repeats=config.N_REPEATS, random_state=config.RANDOM_SEED)
    out = Parallel(n_jobs=n_jobs)(
        delayed(run_fold)(dataset, cols, X, y, loc, cc, i, k, tr, te, i < k)
        for i, (tr, te) in enumerate(cv.split(X, y)))
    rows = [r for o in out for r in o[0]]
    curves = [c for o in out for c in o[1]]
    params = [p for o in out for p in o[2]]
    imps = [m for o in out for m in o[3]]
    return k, pd.DataFrame(rows), curves, pd.DataFrame(params), pd.DataFrame(imps)


def save_final_models(dataset: str) -> list[dict]:
    """Train each model on all modules of a dataset and save it with metadata for the tool."""
    df = load_clean(dataset)
    cols = metric_columns(df)
    X, y = df[cols], df[config.LABEL_COL].to_numpy(int)
    config.MODELS_DIR.mkdir(exist_ok=True)
    fps = row_fingerprints(X)
    saved = []
    for name, (pipe, grid) in md.make_models().items():
        est, best = md.fit_model(pipe, grid, X, y)
        slug = name.lower().replace(" ", "_")
        meta = {"dataset": dataset, "model": name, "features": cols, "loc_column": config.LOC_COL,
                "complexity_column": config.COMPLEXITY_COL, "params": {k.replace("clf__", ""): v for k, v in best.items()},
                "n_train": len(df), "n_defective_train": int(y.sum()),
                "sklearn_version": sklearn.__version__, "seed": config.RANDOM_SEED}
        joblib.dump({"pipeline": est, "meta": meta, "train_fingerprints": set(fps)},
                    config.MODELS_DIR / f"{dataset}_{slug}.joblib", compress=3)
        saved.append(meta)
    return saved


def main() -> None:
    t0 = time.time()
    all_rows, all_params, all_imps, curve_rows, design = [], [], [], [], []
    grid = np.linspace(0, 1, 101)
    for d in config.STUDY_DATASETS:
        k, rows, curves, params, imps = run_dataset(d)
        design.append({"dataset": d, "folds": k, "repeats": config.N_REPEATS, "outer_splits": k * config.N_REPEATS})
        all_rows.append(rows); all_params.append(params); all_imps.append(imps)
        cdf = pd.DataFrame([{"strategy": c["strategy"], **dict(zip(grid.round(2), c["curve"]))} for c in curves])
        mean_curve = cdf.groupby("strategy").mean().reset_index().melt(
            id_vars="strategy", var_name="LOC_fraction", value_name="mean_recall")
        mean_curve.insert(0, "dataset", d)
        curve_rows.append(mean_curve)
        print(f"{d}: {k} folds x {config.N_REPEATS} repeats done ({time.time() - t0:.0f}s)", flush=True)

    T = config.TABLES_DIR
    pd.concat(all_rows).round(5).to_csv(T / "03_fold_results.csv", index=False, lineterminator="\n")
    pd.concat(curve_rows).round(5).to_csv(T / "03_gain_curves.csv", index=False, lineterminator="\n")
    pd.concat(all_params).to_csv(T / "03_tuned_params.csv", index=False, lineterminator="\n")
    pd.concat(all_imps).round(5).to_csv(T / "03_permutation_importance.csv", index=False, lineterminator="\n")
    pd.DataFrame(design).to_csv(T / "03_cv_design.csv", index=False, lineterminator="\n")

    metas = [m for d in config.STUDY_DATASETS for m in save_final_models(d)]
    (config.MODELS_DIR / "models_manifest.json").write_text(json.dumps(metas, indent=2) + "\n")
    print(f"done in {time.time() - t0:.0f}s; python {sys.version.split()[0]}, sklearn {sklearn.__version__}")


if __name__ == "__main__":
    main()
