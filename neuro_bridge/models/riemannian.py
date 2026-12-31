"""Deterministic Riemannian geometry decoder (Covariance + Tangent Space + LogisticRegression)."""

from __future__ import annotations

from pathlib import Path
import pickle
from typing import Optional

import numpy as np
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class RiemannianDecoder:
    """Sub-millisecond 8-channel motor imagery classifier using SPD covariance matrices."""

    def __init__(self, estimator: str = "lwf", c_reg: float = 1.0) -> None:
        self.estimator = estimator
        self.c_reg = c_reg
        self.pipeline: Pipeline = Pipeline(
            [
                ("cov", Covariances(estimator=estimator)),
                ("ts", TangentSpace(metric="riemann")),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=c_reg, max_iter=1000, class_weight="balanced")),
            ]
        )
        self._is_fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RiemannianDecoder":
        """Fit on windowed EEG of shape ``(n_windows, 8, n_samples)``."""
        X64 = np.asarray(X, dtype=np.float64)
        self.pipeline.fit(X64, y)
        self._is_fitted = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities for ``(n_windows, 8, n_samples)``."""
        if not self._is_fitted:
            raise RuntimeError("RiemannianDecoder must be fitted before predict_proba")
        X64 = np.asarray(X, dtype=np.float64)
        # Guard against rank-deficient flatline/zero windows causing log-eig NaNs
        if np.any(np.std(X64, axis=-1) < 1e-6):
            X64 = X64 + np.random.default_rng(0).normal(0.0, 1e-4, size=X64.shape)
        return self.pipeline.predict_proba(X64).astype(np.float32)

    def predict_single(self, window: np.ndarray) -> np.ndarray:
        """Fast single-window inference for shape ``(8, n_samples)`` -> ``(n_classes,)``."""
        return self.predict_proba(window[None, :, :])[0]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(self.pipeline, f)

    @classmethod
    def load(cls, path: Path) -> "RiemannianDecoder":
        obj = cls()
        with path.open("rb") as f:
            obj.pipeline = pickle.load(f)
        obj._is_fitted = True
        return obj
