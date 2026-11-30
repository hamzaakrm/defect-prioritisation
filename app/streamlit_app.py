"""Software Defect Prioritisation Tool (dissertation Step 7).

Run from the repository root:   streamlit run app/streamlit_app.py

Upload a CSV of static code metrics for your modules. The tool ranks the modules with the saved
models (trained on one NASA MDP dataset) and with simple size/complexity heuristics, shows which
modules fit in a 20% lines-of-code inspection budget, and exports the rankings. If the file has a
`defective` column, it also reports Recall@20%LOC for every strategy.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from app import core  # noqa: E402
from src import config  # noqa: E402

st.set_page_config(page_title="Defect Prioritisation Tool", page_icon="🔎", layout="wide")


@st.cache_resource(show_spinner="Loading saved models…")
def bundles_for(dataset: str):
    return core.load_bundles(dataset)


# ---------------------------------------------------------------------------- sidebar
st.sidebar.header("Settings")
datasets = core.available_datasets()
dataset = st.sidebar.selectbox(
    "Models trained on", datasets, index=0,
    help="Each NASA MDP dataset has its own saved Logistic Regression, Random Forest and Naive Bayes "
         "pipeline. Pick the one whose metrics and project type are closest to your code.")
bundles = bundles_for(dataset)
budget_pct = st.sidebar.select_slider("Inspection budget (% of total LOC)", options=[10, 20, 30], value=20,
                                      help="20% is the study's primary budget.")
effort_aware = st.sidebar.checkbox(
    "Show effort-aware model rankings (risk ÷ LOC)", value=False,
    help="Supplementary and exploratory: added after the planned analysis (see docs/decisions.md).")
st.sidebar.download_button("Download CSV template", core.template_csv(bundles),
                           file_name=f"template_{dataset}.csv", mime="text/csv")
with st.sidebar.expander("About the saved models"):
    for b in bundles.values():
        st.markdown(f"**{b.model}**: {b.meta['n_train']} modules "
                    f"({b.meta['n_defective_train']} defective), params {b.meta['params'] or 'default'}")
    st.caption("Trained once by `src/run_experiments.py`. The tool never trains on uploaded files.")

msg = core.version_warning(bundles)
if msg:
    st.sidebar.warning(msg)

# ---------------------------------------------------------------------------- input
st.title("Software Defect Prioritisation Tool")
st.markdown(
    "Rank software modules for testing using static code metrics. Compare machine-learning risk "
    "rankings with simple heuristics and see which modules fit in a fixed inspection budget.")

c1, c2 = st.columns([3, 1])
upload = c1.file_uploader("Upload module metrics (CSV)", type=["csv"])
use_example = c2.button("Use example data", help=f"Loads the cleaned {dataset} file. These are the "
                        "modules the models were trained on, so results will be optimistic.")
if use_example:
    st.session_state["example"] = dataset
if upload is not None:
    st.session_state.pop("example", None)

with st.expander(f"Required columns for {dataset} models ({len(core.required_columns(bundles))})"):
    st.code(", ".join(core.required_columns(bundles)), language=None)
    st.markdown(f"Optional: `{core.ID_COL}` (module name) and `{core.LABEL_COL}` (0/1). "
                f"With `{core.LABEL_COL}`, the tool also reports recall for every strategy.")

if upload is not None:
    df, err = core.read_csv(upload.getvalue())
    source = upload.name
elif st.session_state.get("example") == dataset:
    df, err = core.read_csv((config.PROCESSED_DIR / f"{dataset}_clean.csv").read_bytes())
    source = f"example: {dataset}_clean.csv"
else:
    st.info("Upload a CSV, or click **Use example data** to try the tool.")
    st.stop()

if err:
    st.error(err)
    st.stop()

v = core.validate(df, bundles)
for e in v.errors:
    st.error(e)
if not v.ok:
    st.stop()
for w in v.warnings:
    st.warning(w)
for n in v.notes:
    st.caption(n)

share = core.in_sample_share(v.X, bundles)
if share > 0:
    n_same = round(share * len(v.X))
    st.warning(f"**{n_same:,} of {len(v.X):,} modules ({share:.1%}) are identical to modules the {dataset} models were "
               "trained on.** Model rankings for them are in-sample and will look better than they would "
               "on new code. Use a different 'Models trained on' dataset, or report the cross-validated "
               "results from the study instead.")

mode = "labelled" if v.labelled else "unlabelled"
st.success(f"Loaded {len(v.X):,} modules from {source} ({mode}"
           + (f", {int(v.y.sum())} defective" if v.labelled else "") + ").")

# ---------------------------------------------------------------------------- results
budget = budget_pct / 100
scores = core.strategy_scores(v.X, bundles, effort_aware=effort_aware, include_random=v.labelled)
tables = {name: core.ranked_table(s, v.X, v.ids, v.y, budget=budget)
          for name, (s, _) in scores.items() if name != "Random"}

if v.labelled:
    st.subheader("How many defective modules each strategy finds")
    res = core.labelled_results(scores, v.X, v.y)
    show = res.rename(columns={"Recall@20%LOC": "Recall@20%LOC (primary)"})
    st.dataframe(show, hide_index=True, use_container_width=True,
                 column_config={c: st.column_config.NumberColumn(c, format="%.1f%%")
                                for c in show.columns if c.startswith("Recall")})
    st.caption("Recall = defective modules inspected ÷ all defective modules. Inspection follows the ranking "
               "and stops at the first module that would exceed the LOC budget (no partial credit). Ties are "
               f"broken at random and averaged ({core.ev.TIE_DRAWS} draws; Random uses "
               f"{core.ev.RANDOM_DRAWS}). Same function as the study's research code.")
    chart = res.set_index("strategy")[[f"Recall@{budget_pct}%LOC"]]
    st.bar_chart(chart, horizontal=True)

st.subheader("Rankings")
st.caption(f"Modules marked ✓ fit in the {budget_pct}% LOC budget. Model scores are predicted probabilities "
           "of being defective; heuristic scores are LOC (negated for smallest first) or cyclomatic complexity.")
budget_col = f"within_{budget_pct}pct_LOC_budget"
tabs = st.tabs(list(tables))
for tab, (name, t) in zip(tabs, tables.items()):
    with tab:
        inb = t[budget_col]
        k = int(inb.sum())
        loc_used = t.loc[inb, config.LOC_COL].sum() / t[config.LOC_COL].sum()
        m1, m2, m3 = st.columns(3)
        m1.metric("Modules in budget", f"{k:,} of {len(t):,}")
        m2.metric("LOC used", f"{loc_used:.1%}")
        if v.labelled:
            m3.metric("Defective in budget (this ordering)", f"{int(t.loc[inb, core.LABEL_COL].sum())}")
        ties = core.tied_share(scores[name][0])
        if ties > 0.05:
            st.caption(f"{ties:.0%} of modules share a score with another module; the order among tied "
                       "modules shown here is one seeded random draw.")
        st.dataframe(t, hide_index=True, use_container_width=True, height=420,
                     column_config={"score": st.column_config.NumberColumn(format="%.4f"),
                                    "cumulative_LOC_pct": st.column_config.NumberColumn(format="%.1f%%")})
        st.download_button(f"Download {name} ranking (CSV)", t.to_csv(index=False).encode(),
                           file_name=f"ranking_{name.replace(' ', '_').replace('÷', 'per')}.csv",
                           mime="text/csv", key=f"dl_{name}")

st.download_button("Download all rankings (CSV)", core.export_all(tables, dataset),
                   file_name=f"rankings_all_{dataset}.csv", mime="text/csv", type="primary")

with st.expander("How to read these results"):
    st.markdown(
        "- The study found that **smallest-first** was the strongest simple heuristic on all three "
        "datasets, and that probability-ranked models beat it only on PC1. Rankings here are for your "
        "modules; they do not change those findings.\n"
        "- Models were trained on one NASA project. Code from a different domain, language or metric "
        "extractor may be ranked poorly.\n"
        "- A module counts as defective if at least one defect was recorded; recall measures how many "
        "of those a tester would reach within the budget, not how many bugs exist.")
