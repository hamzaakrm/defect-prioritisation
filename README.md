# Does Defect Prediction Beat Simple Heuristics?

MSc Software Engineering dissertation, University of Hertfordshire (7COM1040 ML4SE).
Student: Hamza · Supervisor: Dr Alveen Singh

An empirical study of whether ML-based prioritisation (Logistic Regression, Random Forest,
Naïve Bayes) using static code metrics finds more recorded defective modules than simple
size and complexity heuristics when only 20% of the lines of code can be inspected.
Data: NASA MDP datasets (CM1, KC1, PC1).

## Repository layout

```
data/raw/mdp_original/      original NASA MDP ARFF files (analysed), with SHA256SUMS.txt
data/raw/mdp_shepperd_dpp/  Shepperd et al. (2013) D'' versions (cross-check only)
data/processed/             cleaned CSVs produced by src/prepare_data.py
notebooks/                  01_data_preparation.ipynb (O1), 02_metric_analysis.ipynb (O2), 03_model_comparison.ipynb (O3)
src/                        shared code: config, loading, cleaning rules
models/                     saved per-dataset pipelines for the tool (src/run_experiments.py)
app/                        Streamlit Software Defect Prioritisation Tool (core.py logic, streamlit_app.py UI)
tests/                      pytest unit tests (tests/fixtures: edge-case CSVs for the tool)
results/tables, figures     outputs written by the notebooks
docs/                       dataset notes, decisions log
```

## Reproduce

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements-lock.txt   # exact versions used for the reported results

python -m src.prepare_data      # clean datasets -> data/processed, results/tables
python -m pytest -q             # run tests
python -m src.metric_analysis   # metric-defect association tables
python -m src.run_experiments   # CV comparison + saved models (about 10 min on 2 cores)
jupyter notebook notebooks/01_data_preparation.ipynb
streamlit run app/streamlit_app.py     # the tool, at http://localhost:8501
```

All random seeds are set in `src/config.py`.

## Progress

| Step | Status |
|---|---|
| 1. Download datasets, record provenance | Done |
| 2. Clean data (rules R1–R6, documented in `src/cleaning.py`) | Done |
| 3. Metric–defect analysis (Theme A, O2; `src/metric_analysis.py`, notebook 02) | Done (permutation importance with models in 03) |
| 4–6. Models, baselines, Recall@20%LOC evaluation (O3; `src/run_experiments.py`, notebook 03) | Done |
| 7. Streamlit tool (`app/`, tests in `tests/test_app.py`) | Done |
| 8. Dissertation | Next |

## Software Defect Prioritisation Tool

```bash
streamlit run app/streamlit_app.py
```

1. Choose which dataset's saved models to use (CM1, KC1 or PC1). The tool only loads the pipelines in
   `models/`; it never trains on uploaded data.
2. Upload a CSV with the metric columns those models need (download the template from the sidebar).
   Optional columns: `module_id` and `defective` (0/1 or Y/N).
3. The file is validated first: missing, misspelt or non-numeric columns, missing values, negative
   metrics, `LOC_TOTAL` ≤ 0 and invalid labels are reported with row numbers and nothing is scored.
4. Each strategy (LR, RF, NB, largest first, smallest first, most complex first; optional
   risk ÷ LOC variants) gets a ranked table showing which modules fit in the 10/20/30% LOC budget.
   Rankings can be downloaded one at a time or all together.
5. If the file has a `defective` column, the tool also reports Recall@10/20/30%LOC and recall at the
   top 20% of modules for every strategy, plus the Random baseline. These use
   `src.evaluation.evaluate_scores`, the same function as the study.
6. If uploaded modules are identical to modules the chosen models were trained on, a warning says how
   many, because model results on training modules are optimistic. **Use example data** loads such an
   in-sample file on purpose.
