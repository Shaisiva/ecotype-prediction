"""
Fitted preprocessing for Forest Cover Type (54 sklearn features).
IQR clipping and log1p on selected numeric columns; binary columns unchanged.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class ForestCoverPreprocessor(BaseEstimator, TransformerMixin):
    """Clip numeric outliers (train IQR bounds), apply log1p to skewed numeric columns."""

    def __init__(self, skew_threshold: float = 0.5, iqr_factor: float = 1.5):
        self.skew_threshold = skew_threshold
        self.iqr_factor = iqr_factor
        self.numeric_slice = slice(0, 10)
        self.log1p_cols_: np.ndarray | None = None
        self.q_low_: np.ndarray | None = None
        self.q_high_: np.ndarray | None = None

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=np.float64)
        num = X[:, self.numeric_slice].copy()

        # IQR bounds per numeric column
        q1 = np.percentile(num, 25, axis=0)
        q3 = np.percentile(num, 75, axis=0)
        iqr = q3 - q1
        self.q_low_ = q1 - self.iqr_factor * iqr
        self.q_high_ = q3 + self.iqr_factor * iqr

        # Which numeric cols are right-skewed (positive skew) -> log1p after shift if needed
        s = np.array([pd.Series(num[:, j]).skew() for j in range(10)])
        self.log1p_cols_ = np.where(s > self.skew_threshold)[0]
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float64).copy()
        num = X[:, self.numeric_slice].copy()

        for j in range(10):
            num[:, j] = np.clip(num[:, j], self.q_low_[j], self.q_high_[j])

        for j in self.log1p_cols_:
            col = num[:, j]
            min_v = col.min()
            if min_v < 0:
                col = col - min_v
            else:
                col = col.copy()
            num[:, j] = np.log1p(np.maximum(col, 0.0))

        X[:, self.numeric_slice] = num
        return X
