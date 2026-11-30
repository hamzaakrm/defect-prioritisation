"""Tests for the Streamlit tool: input validation, ranking, labelled recall and in-sample warning."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app import core
from src import config, evaluation as ev

FIX = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module")
def kc1():
    return core.load_bundles("KC1")


def check(name, bundles):
    df, err = core.read_csv((FIX / name).read_bytes())
    assert err is None, err
    return core.validate(df, bundles)


# ------------------------------------------------------------------------- loading
def test_models_load_without_training(kc1):
    assert list(kc1) == ["Logistic Regression", "Random Forest", "Naive Bayes"]
    assert all(hasattr(b.pipeline, "predict_proba") for b in kc1.values())
    assert core.available_datasets() == ["CM1", "KC1", "PC1"]


def test_template_header_matches_required_columns(kc1):
    header = core.template_csv(kc1).decode().strip().split(",")
    assert header[0] == "module_id" and header[-1] == "defective"
    assert header[1:-1] == core.required_columns(kc1)
    df, _ = core.read_csv(core.template_csv(kc1))
    assert not core.validate(df, kc1).ok                  # header only -> rejected


# ---------------------------------------------------------------------- validation
def test_valid_unlabelled_and_labelled(kc1):
    v = check("kc1_unlabelled.csv", kc1)
    assert v.ok and not v.labelled and len(v.X) == 12
    v = check("kc1_labelled.csv", kc1)
    assert v.ok and v.labelled and v.y.sum() >= 1


@pytest.mark.parametrize("name, fragment", [
    ("missing_loc_column.csv", "Missing 1 required column(s): LOC_TOTAL"),
    ("lowercase_column.csv", "case-sensitive"),
    ("non_numeric.csv", "BRANCH_COUNT has non-numeric values in row(s) 5"),
    ("missing_value.csv", "HALSTEAD_EFFORT has missing values in row(s) 7"),
    ("zero_loc.csv", "LOC_TOTAL must be greater than 0 (row(s) 4)"),
    ("negative_metric.csv", "Negative values in NUM_OPERANDS"),
    ("bad_label.csv", "must be 0/1"),
    ("header_only.csv", "no modules"),
])
def test_invalid_files_are_rejected_with_a_clear_message(kc1, name, fragment):
    v = check(name, kc1)
    assert not v.ok
    assert any(fragment in e for e in v.errors), v.errors


def test_empty_file():
    df, err = core.read_csv(b"")
    assert df is None and "empty" in err


def test_garbage_bytes_are_not_parsed_as_csv():
    df, err = core.read_csv(b"\xff\xfe\x00\x81\x00binary")
    assert df is None and err


def test_no_defectives_falls_back_to_unlabelled(kc1):
    v = check("no_defectives.csv", kc1)
    assert v.ok and not v.labelled
    assert any("no defective modules" in w for w in v.warnings)


def test_extra_columns_ignored_and_duplicate_ids_warned(kc1):
    v = check("extra_and_duplicate_id.csv", kc1)
    assert v.ok
    assert any("extra_note" in n for n in v.notes)
    assert any("more than once" in w for w in v.warnings)


def test_integer_and_y_n_inputs_accepted(kc1):
    df = pd.read_csv(FIX / "kc1_labelled.csv")
    df[core.required_columns(kc1)] = df[core.required_columns(kc1)].round().astype(int).clip(lower=0)
    df["LOC_TOTAL"] = df["LOC_TOTAL"].clip(lower=1)
    df["defective"] = df["defective"].map({1: "Y", 0: "N"})
    df = df.drop(columns="module_id")
    v = core.validate(df, kc1)
    assert v.ok and v.labelled and v.ids.iloc[0] == "row_1"


# ---------------------------------------------------------------- scoring / ranking
def test_random_only_in_labelled_mode(kc1):
    v = check("kc1_unlabelled.csv", kc1)
    names = core.strategy_scores(v.X, kc1, effort_aware=False, include_random=False)
    assert "Random" not in names and len(names) == 6
    names = core.strategy_scores(v.X, kc1, effort_aware=True, include_random=True)
    assert "Random" in names and "Random Forest ÷ LOC" in names and len(names) == 10


def test_ranked_table_budget_flags(kc1):
    X = pd.DataFrame({config.LOC_COL: [10, 20, 30, 40.], config.COMPLEXITY_COL: [1, 5, 2, 3.]})
    ids = pd.Series(list("abcd"))
    t = core.ranked_table(-X[config.LOC_COL].to_numpy(), X, ids, None)   # smallest first
    assert list(t["module_id"]) == list("abcd")
    # 20% of 100 LOC = 20: 'a' (10) fits, 'b' would take it to 30 -> stop
    assert list(t["within_20pct_LOC_budget"]) == [True, False, False, False]
    assert t["cumulative_LOC_pct"].iloc[-1] == pytest.approx(100)


def test_hand_calculated_recall_through_the_tool():
    """LOC 10/20/30/40 (budget 20), defective = a, b, d (3 in total).
    Smallest first: a fits (10), b would reach 30 -> stop -> 1/3.
    Largest first: d (40) exceeds 20 -> nothing inspected -> 0.
    Most complex first (CC 1,5,2,3): b (20 LOC = budget exactly) fits, d would exceed -> 1/3."""
    X = pd.DataFrame({config.LOC_COL: [10, 20, 30, 40.], config.COMPLEXITY_COL: [1, 5, 2, 3.]})
    y = np.array([1, 1, 0, 1])
    scores = core.strategy_scores(X, {}, effort_aware=False, include_random=False)
    res = core.labelled_results(scores, X, y).set_index("strategy")["Recall@20%LOC"]
    assert res["Smallest first"] == pytest.approx(100 / 3)
    assert res["Largest first"] == 0
    assert res["Most complex first"] == pytest.approx(100 / 3)


def test_tool_recall_equals_research_function(kc1):
    v = check("kc1_labelled.csv", kc1)
    scores = core.strategy_scores(v.X, kc1, effort_aware=False, include_random=False)
    res = core.labelled_results(scores, v.X, v.y).set_index("strategy")
    for i, (name, (s, _)) in enumerate(scores.items()):
        direct = ev.evaluate_scores(s, v.X[config.LOC_COL], v.y,
                                    np.random.default_rng([config.RANDOM_SEED, i]))
        assert res.loc[name, "Recall@20%LOC"] == pytest.approx(100 * direct["recall_20LOC"])


def test_scores_are_probabilities_and_deterministic(kc1):
    v = check("kc1_unlabelled.csv", kc1)
    a = core.strategy_scores(v.X, kc1, False, False)
    b = core.strategy_scores(v.X, kc1, False, False)
    for name in kc1:
        assert ((a[name][0] >= 0) & (a[name][0] <= 1)).all()
        assert np.array_equal(a[name][0], b[name][0])
    t1 = core.ranked_table(a["Random Forest"][0], v.X, v.ids, None)
    t2 = core.ranked_table(b["Random Forest"][0], v.X, v.ids, None)
    assert t1.equals(t2)


# ------------------------------------------------------------------- in-sample check
def test_in_sample_warning(kc1):
    v = check("kc1_unlabelled.csv", kc1)
    assert core.in_sample_share(v.X, kc1) == 1.0          # rows copied from KC1 training data
    X = v.X.copy()
    X["LOC_TOTAL"] += 1000                                 # no longer identical to any training module
    assert core.in_sample_share(X, kc1) == 0.0
    cm1 = core.load_bundles("CM1")
    cm1_df = pd.read_csv(config.PROCESSED_DIR / "CM1_clean.csv").head(5)
    assert core.in_sample_share(cm1_df[core.required_columns(cm1)], cm1) == 1.0


def test_export_all_has_every_strategy(kc1):
    v = check("kc1_labelled.csv", kc1)
    scores = core.strategy_scores(v.X, kc1, False, False)
    tables = {n: core.ranked_table(s, v.X, v.ids, v.y) for n, (s, _) in scores.items()}
    out = pd.read_csv(pd.io.common.BytesIO(core.export_all(tables, "KC1")))
    assert set(out["strategy"]) == set(scores) and len(out) == 12 * len(scores)
    assert (out["models_trained_on"] == "KC1").all()


# ------------------------------------------------------------------- app smoke test
def test_app_runs_with_example_data():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(Path(core.__file__).with_name("streamlit_app.py")), default_timeout=60)
    at.run()
    assert not at.exception
    assert any("Upload a CSV" in i.value for i in at.info)
    at.button[0].click().run()                             # "Use example data" (CM1, in-sample)
    assert not at.exception
    assert any("identical to modules" in w.value for w in at.warning)
    assert any("Loaded 454 modules" in s.value for s in at.success)
