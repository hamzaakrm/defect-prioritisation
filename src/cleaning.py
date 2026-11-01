"""Documented data-quality rules for the NASA MDP datasets (proposal Sections 4.2-4.3).

The rules are fixed before any modelling and applied in the order below.
They follow the problems reported by Gray et al. (2011) and Shepperd et al. (2013).

  R1  Drop metric columns with more than 5% missing values.
  R2  Drop rows that still contain a missing value.
  R3  Drop implausible rows:
        R3a  any negative metric value
        R3b  LOC_TOTAL <= 0 (lines of code is the effort proxy, so it must be positive)
        R3c  a non-integer value in an integer count metric
        R3d  HALSTEAD_LENGTH != NUM_OPERATORS + NUM_OPERANDS (Halstead's definition)
        R3e  CYCLOMATIC_COMPLEXITY > NUM_OPERATORS + 1 (Shepperd et al., 2013)
        R3f  LOC_TOTAL < LOC_EXECUTABLE
  R4  Inconsistent records: identical metrics but different labels -> remove all copies.
  R5  Duplicate records: identical metrics and label -> keep one copy.
  R6  Drop constant metric columns (no information for ranking or modelling),
      except LOC_TOTAL and CYCLOMATIC_COMPLEXITY, which the heuristics need.

No values are imputed, and no rows are altered.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from . import config

# Metrics that are ratios or derived estimates and so may legitimately be non-integer.
_NON_INTEGER_PATTERNS = ("DENSITY", "HALSTEAD_", "MAINTENANCE_SEVERITY",
                         "NORMALIZED_", "PERCENT_")
_INTEGER_EXCEPTIONS = ("HALSTEAD_LENGTH",)  # a count, despite the prefix


def integer_count_columns(columns) -> list[str]:
    out = []
    for c in columns:
        if c == config.LABEL_COL:
            continue
        if c in _INTEGER_EXCEPTIONS or not any(p in c for p in _NON_INTEGER_PATTERNS):
            out.append(c)
    return out


@dataclass
class CleaningLog:
    dataset: str
    rows_raw: int = 0
    defective_raw: int = 0
    dropped_columns_missing: list = field(default_factory=list)
    rows_missing: int = 0
    implausible: dict = field(default_factory=dict)  # rule -> rows flagged (before removal)
    rows_implausible: int = 0
    rows_inconsistent: int = 0
    rows_duplicate: int = 0
    dropped_columns_constant: list = field(default_factory=list)
    rows_clean: int = 0
    defective_clean: int = 0
    n_features_clean: int = 0

    def as_row(self) -> dict:
        d = self.__dict__.copy()
        d["dropped_columns_missing"] = ", ".join(self.dropped_columns_missing) or "-"
        d["dropped_columns_constant"] = ", ".join(self.dropped_columns_constant) or "-"
        imp = d.pop("implausible")
        for rule, n in imp.items():
            d[f"flag_{rule}"] = n
        d["defect_rate_clean"] = round(self.defective_clean / self.rows_clean, 4) if self.rows_clean else None
        return d


def implausible_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Return a boolean frame with one column per R3 rule (True = row violates the rule)."""
    X = df.drop(columns=[config.LABEL_COL])
    flags = pd.DataFrame(index=df.index)
    flags["R3a_negative"] = (X < 0).any(axis=1)
    flags["R3b_loc_not_positive"] = df[config.LOC_COL] <= 0
    ints = integer_count_columns(df.columns)
    flags["R3c_non_integer_count"] = (X[ints] % 1 != 0).any(axis=1)
    if {"HALSTEAD_LENGTH", "NUM_OPERATORS", "NUM_OPERANDS"} <= set(X.columns):
        flags["R3d_halstead_length"] = X["HALSTEAD_LENGTH"] != X["NUM_OPERATORS"] + X["NUM_OPERANDS"]
    else:
        flags["R3d_halstead_length"] = False
    if {"CYCLOMATIC_COMPLEXITY", "NUM_OPERATORS"} <= set(X.columns):
        flags["R3e_cc_gt_operators"] = X["CYCLOMATIC_COMPLEXITY"] > X["NUM_OPERATORS"] + 1
    else:
        flags["R3e_cc_gt_operators"] = False
    if "LOC_EXECUTABLE" in X.columns:
        flags["R3f_loc_lt_executable"] = df[config.LOC_COL] < X["LOC_EXECUTABLE"]
    else:
        flags["R3f_loc_lt_executable"] = False
    return flags


def clean(df: pd.DataFrame, name: str) -> tuple[pd.DataFrame, CleaningLog]:
    """Apply rules R1-R6 and return the cleaned frame and a log of what each rule removed."""
    log = CleaningLog(dataset=name, rows_raw=len(df), defective_raw=int(df[config.LABEL_COL].sum()))
    df = df.copy()
    for col in (config.LOC_COL, config.COMPLEXITY_COL):
        if col not in df.columns:
            raise ValueError(f"{name}: required column {col} is missing")

    # R1
    miss_frac = df.drop(columns=[config.LABEL_COL]).isna().mean()
    drop_cols = [c for c in miss_frac.index if miss_frac[c] > config.MAX_FEATURE_MISSING_FRACTION]
    log.dropped_columns_missing = drop_cols
    df = df.drop(columns=drop_cols)

    # R2
    has_missing = df.isna().any(axis=1)
    log.rows_missing = int(has_missing.sum())
    df = df[~has_missing]

    # R3
    flags = implausible_flags(df)
    log.implausible = {k: int(v) for k, v in flags.sum().items()}
    bad = flags.any(axis=1)
    log.rows_implausible = int(bad.sum())
    df = df[~bad]

    # R4
    metrics = [c for c in df.columns if c != config.LABEL_COL]
    n_labels = df.groupby(metrics)[config.LABEL_COL].transform("nunique")
    inconsistent = n_labels > 1
    log.rows_inconsistent = int(inconsistent.sum())
    df = df[~inconsistent]

    # R5
    dup = df.duplicated(keep="first")
    log.rows_duplicate = int(dup.sum())
    df = df[~dup]

    # R6
    protected = (config.LOC_COL, config.COMPLEXITY_COL)  # needed by the heuristics
    const_cols = [c for c in metrics if df[c].nunique() <= 1 and c not in protected]
    log.dropped_columns_constant = const_cols
    df = df.drop(columns=const_cols)

    df = df.reset_index(drop=True)
    log.rows_clean = len(df)
    log.defective_clean = int(df[config.LABEL_COL].sum())
    log.n_features_clean = df.shape[1] - 1
    return df, log
