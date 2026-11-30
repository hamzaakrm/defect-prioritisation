# Decisions log

Record every analysis decision here with its date and reason, so it can be cited in the methodology chapter.

| Date | Decision | Reason |
|---|---|---|
| 2026-11-01 | Use the original NASA MDP files from the Shepperd et al. (2013) mirror (github.com/klainfo/NASADefectDataset, commit 9a25ad6), and clean them ourselves | Original PROMISE/MDP hosts are offline. Own rules keep every treatment visible |
| 2026-11-01 | Cleaning rules R1–R6 fixed (see src/cleaning.py) before any modelling | Proposal Section 4.3 |
| 2026-11-01 | Drop the `DECISION_DENSITY` column instead of rows with missing values | Missing exactly when DECISION_COUNT = 0 (ratio undefined). Dropping rows would remove 32% of CM1 |
| 2026-11-01 | Remove all copies of inconsistent records. Keep one copy of each duplicate | Untrustworthy labels. Duplicates leak across CV folds |
| 2026-11-01 | Study datasets: CM1, KC1, PC1 (all ≥ 30 defective after cleaning). PC3/PC4 eligible as optional 4th | Proposal Section 4.2 criteria |
| 2026-11-11 | Theme A uses rank statistics only: Spearman ρ, partial Spearman controlling for LOC_TOTAL, Cliff's δ (Romano et al. 2006 thresholds) | Metrics are skewed with many ties; rank methods need no transformation |
| 2026-11-11 | 95% percentile bootstrap CIs, 2,000 stratified resamples (class counts fixed), seed 42; no p-values | Proposal Section 4.6; stratifying keeps the few defective modules in every resample |
| 2026-11-11 | Added LOC-band (quintile) table of defective modules per KLOC | Shows the effort-aware size effect that a plain correlation hides; motivates smallest-first baseline |
| 2026-11-11 | Outer CV: 5 repeats x 10 folds; 5 folds if < 5 defective per test fold (CM1 -> 5x5) | Proposal: reduce k if few positives; keeps recall per fold meaningful |
| 2026-11-11 | log1p before LR and NB (inside pipeline); LR standardised; class_weight balanced for LR, RF; NB defaults | Skewed non-negative metrics; parameter-free transform cannot leak |
| 2026-11-11 | Grids: LR C in {0.01,0.1,1,10}; RF (300 trees) min_samples_leaf {1,5} x max_features {sqrt,0.33}; inner stratified 3-fold, ROC-AUC | Proposal: small fixed grid via inner CV |
| 2026-11-11 | Ties broken at random: 200 draws per strategy per fold, 1,000 for Random | Proposal Section 4.5 |
| 2026-11-11 | Added effort-aware variants (model probability / LOC), labelled supplementary and exploratory | Motivated by notebook 02 F5; post hoc, so not part of the pre-planned comparison |
| 2026-11-11 | Experiments run with Python 3.13, scikit-learn 1.9.1 (same sklearn as requirements-lock) | Saved models must load in the Windows environment |
| 2026-11-30 | Tool loads saved per-dataset pipelines only; user chooses CM1, KC1 or PC1 models | Proposal (prototype): never train on uploads |
| 2026-11-30 | Invalid uploads are rejected with row-level messages, not imputed or clipped | Keeps the tool's inputs as transparent as the study's cleaning rules |
| 2026-11-30 | Displayed/exported ranking breaks ties with one seeded draw (seed 42); recall in the tool averages 200 draws (1,000 for Random) via `evaluate_scores` | Reproducible exports; recall identical to research code |
| 2026-11-30 | Risk ÷ LOC rankings offered in the tool behind an off-by-default option, labelled supplementary | Post hoc variant (2026-11-11), so not presented as a planned strategy |
| 2026-11-30 | In-sample check compares exact metric fingerprints with each dataset's training modules | Proposal: warn when results would be optimistic |
| 2026-11-30 | `pywinpty` in requirements-lock.txt limited to Windows with a platform marker | Lock file failed to install on macOS/Linux |

## Open items
- Confirm module granularity per dataset from MDP documentation and cite it.
- Confirm data licence / terms-of-use wording with supervisor.
- Decide with supervisor whether to add a 4th dataset (PC3 or PC4).
- Confirm university ethics position for secondary, non-personal data (proposal Section 7).
