from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from .loader import get_feature_columns


def log_scale(df: pd.DataFrame) -> np.ndarray:
    feature_cols = get_feature_columns(df)
    X = df[feature_cols].to_numpy(dtype=np.float64)
    X = np.where(X > 0, X, np.nan)
    col_min = np.nanmin(X, axis=0)
    col_min = np.where(np.isfinite(col_min), col_min, 1.0)
    X = np.where(np.isnan(X), col_min, X)
    return np.log1p(X)


def fit_pca(df: pd.DataFrame, n: int = 3, scaled: np.ndarray | None = None):
    X = scaled if scaled is not None else log_scale(df)
    model = PCA(n_components=n, random_state=0)
    scores = model.fit_transform(X)
    return model, scores


def humidity_residual(df: pd.DataFrame) -> np.ndarray:
    """Regress (humidity, temperature) out of each log-scaled channel.

    Returns the per-channel residual matrix (rows align with df).
    """
    X = log_scale(df)
    H = df[["humidity", "temperature"]].to_numpy(dtype=np.float64)
    H = np.column_stack([H, np.ones(len(H))])
    coef, *_ = np.linalg.lstsq(H, X, rcond=None)
    pred = H @ coef
    return X - pred
