"""Screen all NASA MDP datasets, clean the study datasets and write processed CSVs.

Run from the repository root:  python -m src.prepare_data
"""
from __future__ import annotations

import hashlib

import pandas as pd

from . import cleaning, config, data_io


def sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def screening_table() -> pd.DataFrame:
    """Apply the cleaning rules to every MDP dataset and check the inclusion criteria."""
    rows = []
    for name in config.ALL_MDP_DATASETS:
        raw = data_io.load_raw(name)
        _, log = cleaning.clean(raw, name)
        row = log.as_row()
        row["has_loc"] = config.LOC_COL in raw.columns
        row["has_cyclomatic"] = config.COMPLEXITY_COL in raw.columns
        row["meets_min_defective"] = log.defective_clean >= config.MIN_DEFECTIVE_MODULES
        row["eligible"] = row["has_loc"] and row["has_cyclomatic"] and row["meets_min_defective"]
        row["selected_for_study"] = name in config.STUDY_DATASETS
        rows.append(row)
    return pd.DataFrame(rows)


def provenance_table() -> pd.DataFrame:
    rows = []
    for name in config.STUDY_DATASETS:
        p = config.RAW_DIR / f"{name}.arff"
        rows.append({
            "dataset": name,
            "file": f"data/raw/mdp_original/{name}.arff",
            "source": config.SOURCE_REPO,
            "commit": config.SOURCE_COMMIT,
            "version": "NASA MDP original (pre-cleaning), as redistributed by Shepperd et al. (2013)",
            "sha256": sha256(p),
        })
    return pd.DataFrame(rows)


def shepperd_crosscheck() -> pd.DataFrame:
    """Compare our cleaned sizes with Shepperd et al.'s D'' version (sanity check only)."""
    rows = []
    for name in config.STUDY_DATASETS:
        ours, _ = cleaning.clean(data_io.load_raw(name), name)
        dpp = data_io.load_shepperd_dpp(name)
        rows.append({
            "dataset": name,
            "ours_rows": len(ours), "ours_defective": int(ours[config.LABEL_COL].sum()),
            "shepperd_dpp_rows": len(dpp), "shepperd_dpp_defective": int(dpp[config.LABEL_COL].sum()),
        })
    return pd.DataFrame(rows)


def main() -> None:
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)

    screen = screening_table()
    screen.to_csv(config.TABLES_DIR / "01_dataset_screening.csv", index=False, lineterminator="\n")
    provenance_table().to_csv(config.TABLES_DIR / "01_provenance.csv", index=False, lineterminator="\n")
    shepperd_crosscheck().to_csv(config.TABLES_DIR / "01_shepperd_dpp_crosscheck.csv", index=False, lineterminator="\n")

    for name in config.STUDY_DATASETS:
        clean_df, _ = cleaning.clean(data_io.load_raw(name), name)
        clean_df.insert(0, "module_id", [f"{name}_{i:05d}" for i in range(len(clean_df))])
        clean_df.to_csv(config.PROCESSED_DIR / f"{name}_clean.csv", index=False, lineterminator="\n")
        print(f"{name}: {len(clean_df)} modules, {int(clean_df[config.LABEL_COL].sum())} defective")


if __name__ == "__main__":
    main()
