"""Project-wide configuration: paths, dataset choices, key columns and seeds.

Everything that affects results is set here so it is recorded in version control.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "mdp_original"          # analysed source
SHEPPERD_DPP_DIR = ROOT / "data" / "raw" / "mdp_shepperd_dpp"  # used only as a cross-check
PROCESSED_DIR = ROOT / "data" / "processed"
TABLES_DIR = ROOT / "results" / "tables"
FIGURES_DIR = ROOT / "results" / "figures"

# Source: NASA MDP data sets, original versions as redistributed by Shepperd et al. (2013),
# mirrored at github.com/klainfo/NASADefectDataset (commit pinned below).
SOURCE_REPO = "https://github.com/klainfo/NASADefectDataset"
SOURCE_COMMIT = "9a25ad697a4f3177ea541392e9ed21005d5f7aa1"

# Datasets analysed in the study (proposal Section 4.2). Others are screened only.
STUDY_DATASETS = ["CM1", "KC1", "PC1"]
ALL_MDP_DATASETS = ["CM1", "JM1", "KC1", "KC3", "KC4", "MC1", "MC2",
                    "MW1", "PC1", "PC2", "PC3", "PC4", "PC5"]

LABEL_COL = "defective"             # 1 = at least one recorded defect, 0 = none recorded
LOC_COL = "LOC_TOTAL"               # effort proxy and size heuristic
COMPLEXITY_COL = "CYCLOMATIC_COMPLEXITY"  # complexity heuristic

# Cleaning thresholds (fixed before any modelling)
MAX_FEATURE_MISSING_FRACTION = 0.05  # drop a metric column if more than 5% of rows are missing
MIN_DEFECTIVE_MODULES = 30           # exclusion criterion after cleaning

RANDOM_SEED = 42

# Outer validation (proposal Section 4.5): repeated stratified k-fold.
N_REPEATS = 5
N_FOLDS = 10
MIN_DEFECTIVE_PER_TEST_FOLD = 5      # if 10 folds would give fewer, use REDUCED_FOLDS
REDUCED_FOLDS = 5
MODELS_DIR = ROOT / "models"
PRACTICAL_THRESHOLD_PP = 5.0         # provisional practical difference in Recall@20%LOC
SENSITIVITY_THRESHOLDS_PP = (2.5, 5.0, 10.0)


def n_folds_for(n_defective: int) -> int:
    """10 folds unless that leaves fewer than MIN_DEFECTIVE_PER_TEST_FOLD defective per test fold."""
    return N_FOLDS if n_defective / N_FOLDS >= MIN_DEFECTIVE_PER_TEST_FOLD else REDUCED_FOLDS
