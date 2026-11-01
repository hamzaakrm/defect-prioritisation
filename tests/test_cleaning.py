"""Unit tests for the data-quality rules in src/cleaning.py."""
import numpy as np
import pandas as pd
import pytest

from src import cleaning, config


def make_df(rows):
    cols = ["LOC_TOTAL", "LOC_EXECUTABLE", "CYCLOMATIC_COMPLEXITY", "NUM_OPERATORS",
            "NUM_OPERANDS", "HALSTEAD_LENGTH", "HALSTEAD_VOLUME", "LOC_COMMENTS", config.LABEL_COL]
    return pd.DataFrame(rows, columns=cols)


# A valid module: LOC 10, exec 8, CC 2, ops 5, opnds 4, length 9, volume 20.5, comments varies
def ok(comments=0, label=0, loc=10):
    return [loc, 8, 2, 5, 4, 9, 20.5, comments, label]


def test_valid_rows_are_kept():
    df = make_df([ok(0), ok(1), ok(2, 1)])
    out, log = cleaning.clean(df, "T")
    assert len(out) == 3 and log.rows_clean == 3


def test_duplicates_keep_one_copy():
    df = make_df([ok(0), ok(0), ok(0), ok(1, 1)])
    out, log = cleaning.clean(df, "T")
    assert log.rows_duplicate == 2
    assert len(out) == 2


def test_inconsistent_records_removed_entirely():
    df = make_df([ok(0, 0), ok(0, 1), ok(0, 0), ok(3, 1)])
    out, log = cleaning.clean(df, "T")
    assert log.rows_inconsistent == 3
    assert len(out) == 1


@pytest.mark.parametrize("bad, rule", [
    ([10, 8, 2, 5, 4, 9, 20.5, -1, 0], "R3a_negative"),
    ([0, 0, 2, 5, 4, 9, 20.5, 0, 0], "R3b_loc_not_positive"),
    ([10, 8, 2.5, 5, 4, 9, 20.5, 0, 0], "R3c_non_integer_count"),
    ([10, 8, 2, 5, 4, 12, 20.5, 0, 0], "R3d_halstead_length"),
    ([10, 8, 9, 5, 4, 9, 20.5, 0, 0], "R3e_cc_gt_operators"),
    ([5, 8, 2, 5, 4, 9, 20.5, 0, 0], "R3f_loc_lt_executable"),
])
def test_each_implausibility_rule(bad, rule):
    df = make_df([ok(0), ok(1, 1), bad])
    out, log = cleaning.clean(df, "T")
    assert log.implausible[rule] >= 1
    assert log.rows_implausible == 1
    assert len(out) == 2


def test_non_integer_allowed_in_derived_metrics():
    df = make_df([ok(0), [10, 8, 2, 5, 4, 9, 33.33, 1, 1]])
    out, _ = cleaning.clean(df, "T")
    assert len(out) == 2


def test_sparse_column_dropped_not_rows():
    df = make_df([ok(i, i % 2) for i in range(20)])
    df["SPARSE"] = np.nan
    df.loc[0, "SPARSE"] = 1.0
    out, log = cleaning.clean(df, "T")
    assert "SPARSE" in log.dropped_columns_missing
    assert len(out) == 20


def test_constant_columns_dropped():
    df = make_df([ok(i, i % 2) for i in range(5)])
    out, log = cleaning.clean(df, "T")
    # LOC_TOTAL etc. are constant in this toy data, so they are dropped
    assert "LOC_COMMENTS" not in log.dropped_columns_constant
    assert "HALSTEAD_VOLUME" in log.dropped_columns_constant
    assert "LOC_TOTAL" not in log.dropped_columns_constant  # protected
    assert "LOC_TOTAL" in out.columns


def test_missing_required_column_raises():
    df = make_df([ok(0)]).drop(columns=["CYCLOMATIC_COMPLEXITY"])
    with pytest.raises(ValueError):
        cleaning.clean(df, "T")


def test_real_datasets_meet_inclusion_threshold():
    from src import data_io
    for name in config.STUDY_DATASETS:
        out, _ = cleaning.clean(data_io.load_raw(name), name)
        assert out[config.LABEL_COL].sum() >= config.MIN_DEFECTIVE_MODULES
        assert (out[config.LOC_COL] > 0).all()
        assert not out.drop(columns=config.LABEL_COL).duplicated().any()
