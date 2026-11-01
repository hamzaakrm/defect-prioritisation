# Decisions log

Record every analysis decision here with its date and reason, so it can be cited in the methodology chapter.

| Date | Decision | Reason |
|---|---|---|
| 2026-11-01 | Use the original NASA MDP files from the Shepperd et al. (2013) mirror (github.com/klainfo/NASADefectDataset, commit 9a25ad6), and clean them ourselves | Original PROMISE/MDP hosts are offline. Own rules keep every treatment visible |
| 2026-11-01 | Cleaning rules R1–R6 fixed (see src/cleaning.py) before any modelling | Proposal Section 4.3 |
| 2026-11-01 | Drop the `DECISION_DENSITY` column instead of rows with missing values | Missing exactly when DECISION_COUNT = 0 (ratio undefined). Dropping rows would remove 32% of CM1 |
| 2026-11-01 | Remove all copies of inconsistent records. Keep one copy of each duplicate | Untrustworthy labels. Duplicates leak across CV folds |
| 2026-11-01 | Study datasets: CM1, KC1, PC1 (all ≥ 30 defective after cleaning). PC3/PC4 eligible as optional 4th | Proposal Section 4.2 criteria |

## Open items
- Confirm module granularity per dataset from MDP documentation and cite it.
- Confirm data licence / terms-of-use wording with supervisor.
- Decide with supervisor whether to add a 4th dataset (PC3 or PC4).
- Confirm university ethics position for secondary, non-personal data (proposal Section 7).
