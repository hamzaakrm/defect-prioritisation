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
app/                        Streamlit Software Defect Prioritisation Tool (later)
tests/                      pytest unit tests
results/tables, figures     outputs written by the notebooks
docs/                       dataset notes, decisions log
```

## Reproduce

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt

python -m src.prepare_data      # clean datasets -> data/processed, results/tables
python -m pytest -q             # run tests
python -m src.metric_analysis   # metric-defect association tables
python -m src.run_experiments   # CV comparison + saved models (about 10 min on 2 cores)
jupyter notebook notebooks/01_data_preparation.ipynb
```

All random seeds are set in `src/config.py`.

## Progress

| Step | Status |
|---|---|
| 1. Download datasets, record provenance | Done |
| 2. Clean data (rules R1–R6, documented in `src/cleaning.py`) | Done |
| 3. Metric–defect analysis (Theme A, O2; `src/metric_analysis.py`, notebook 02) | Done (permutation importance with models in 03) |
| 4–6. Models, baselines, Recall@20%LOC evaluation (O3; `src/run_experiments.py`, notebook 03) | Done |
| 7. Streamlit tool | Next |
| 8. Dissertation | To do |
