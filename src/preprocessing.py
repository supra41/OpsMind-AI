"""Chronological split and the scikit-learn preprocessing pipeline."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config


def split_frames(df: pd.DataFrame) -> dict[str, tuple[pd.DataFrame, np.ndarray, pd.DataFrame]]:
    """Return {split: (X, y, meta)} with rows in chronological order."""
    out = {}
    for name in ("train", "valid", "test"):
        part = df[df.split == name].sort_values(config.TIME_COL)
        out[name] = (part[config.FEATURES].copy(), part[config.TARGET].to_numpy(int),
                     part[["order_id", config.TIME_COL]].reset_index(drop=True))
    tr, va, te = (out[s][2][config.TIME_COL] for s in ("train", "valid", "test"))
    assert tr.max() < va.min() and va.max() < te.min(), "splits overlap in time"
    return out


def build_preprocessor(scale: bool = True) -> ColumnTransformer:
    num_steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    cat = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False)),
    ])
    return ColumnTransformer(
        [("num", Pipeline(num_steps), config.NUMERIC_FEATURES), ("cat", cat, config.CATEGORICAL_FEATURES)],
        verbose_feature_names_out=True,
    )


def transformed_to_raw_map(preprocessor: ColumnTransformer) -> list[str]:
    """Map every transformed column back to the raw feature it came from."""
    raw = []
    cats = sorted(config.CATEGORICAL_FEATURES, key=len, reverse=True)
    for name in preprocessor.get_feature_names_out():
        block, col = name.split("__", 1)
        if block == "num":
            raw.append(col.replace("missingindicator_", ""))
        else:
            raw.append(next(c for c in cats if col.startswith(c + "_")))
    return raw
