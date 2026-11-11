"""Model pipelines and tuning grids (proposal Section 4.4).

* Every transformation sits inside a scikit-learn Pipeline, so it is fitted on training folds only.
* log1p is applied before LR and NB: the metrics are non-negative and strongly right-skewed.
  It has no parameters, so it cannot leak information. RF is invariant to monotone transforms.
* No resampling (no SMOTE). LR and RF use class_weight="balanced"; NB uses its defaults.
* LR and RF are tuned on a small fixed grid with an inner stratified 3-fold CV (ROC-AUC).
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from . import config

INNER_FOLDS = 3
RF_TREES = 300


def _log():
    return FunctionTransformer(np.log1p, feature_names_out="one-to-one")


def make_models(seed: int = config.RANDOM_SEED) -> dict[str, tuple[Pipeline, dict]]:
    """name -> (pipeline, parameter grid). An empty grid means no tuning."""
    lr = Pipeline([("log", _log()), ("scale", StandardScaler()),
                   ("clf", LogisticRegression(class_weight="balanced", max_iter=5000))])
    rf = Pipeline([("clf", RandomForestClassifier(n_estimators=RF_TREES, class_weight="balanced",
                                                  random_state=seed, n_jobs=1))])
    nb = Pipeline([("log", _log()), ("clf", GaussianNB())])
    return {
        "Logistic Regression": (lr, {"clf__C": [0.01, 0.1, 1.0, 10.0]}),
        "Random Forest": (rf, {"clf__min_samples_leaf": [1, 5], "clf__max_features": ["sqrt", 0.33]}),
        "Naive Bayes": (nb, {}),
    }


def fit_model(pipe: Pipeline, grid: dict, X, y, seed: int = config.RANDOM_SEED, n_jobs: int = -1):
    """Fit, tuning on an inner CV when a grid is given. Returns (fitted estimator, chosen params)."""
    if not grid:
        return pipe.fit(X, y), {}
    search = GridSearchCV(pipe, grid, scoring="roc_auc", n_jobs=n_jobs, refit=True,
                          cv=StratifiedKFold(INNER_FOLDS, shuffle=True, random_state=seed))
    search.fit(X, y)
    return search.best_estimator_, search.best_params_
