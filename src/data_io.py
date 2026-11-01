"""Loading NASA MDP ARFF files into pandas DataFrames with a binary label."""
from pathlib import Path

import pandas as pd
from scipy.io import arff

from . import config


def load_arff(path: Path) -> pd.DataFrame:
    """Read an MDP ARFF file and return metrics plus a 0/1 ``defective`` column."""
    data, _ = arff.loadarff(str(path))
    df = pd.DataFrame(data)
    label_candidates = [c for c in df.columns if c.lower() in ("defective", "label")]
    if len(label_candidates) != 1:
        raise ValueError(f"{path.name}: could not identify a single label column")
    raw = df.pop(label_candidates[0])
    raw = raw.str.decode("utf-8") if raw.dtype == object else raw.astype(str)
    mapping = {"Y": 1, "N": 0}
    if not set(raw.unique()) <= set(mapping):
        raise ValueError(f"{path.name}: unexpected label values {sorted(raw.unique())}")
    df[config.LABEL_COL] = raw.map(mapping).astype(int)
    return df


def load_raw(name: str) -> pd.DataFrame:
    return load_arff(config.RAW_DIR / f"{name}.arff")


def load_shepperd_dpp(name: str) -> pd.DataFrame:
    return load_arff(config.SHEPPERD_DPP_DIR / f"{name}.arff")
