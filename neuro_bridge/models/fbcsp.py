"""Filter Bank Common Spatial Patterns (FBCSP) + Shrinkage-LDA & Causal Euclidean Alignment."""

from __future__ import annotations

from pathlib import Path
import pickle
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import linalg
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler

from neuro_bridge.config import CAP_CHANNELS, TARGET_SFREQ, WINDOW_SAMPLES

DEFAULT_FBCSP_BANDS: Tuple[Tuple[float, float], ...] = (
    (8.0, 12.0),
    (12.0, 16.0),
    (16.0, 22.0),
    (22.0, 30.0),
)


def _matrix_inv_sqrt(cov: np.ndarray, reg: float = 1e-4) -> np.ndarray:
    """Compute symmetric inverse square root C^{-1/2} with shrinkage regularization."""
    n = cov.shape[0]
    reg_cov = cov + reg * np.trace(cov) / max(1, n) * np.eye(n)
    eigvals, eigvecs = linalg.eigh(reg_cov)
    eigvals = np.maximum(eigvals, 1e-6)
    return (eigvecs / np.sqrt(eigvals)) @ eigvecs.T


def compute_trial_covariances(X: np.ndarray) -> np.ndarray:
    """Compute normalized spatial covariances of shape ``(N, C, C)`` for ``(N, C, T)``."""
    N, C, T = X.shape
    covs = np.einsum("nct,ndt->ncd", X.astype(np.float64), X.astype(np.float64)) / max(1, T - 1)
    # Normalize each window by its trace for amplitude invariance
    traces = np.trace(covs, axis1=1, axis2=2)[:, None, None]
    return covs / np.maximum(traces, 1e-8)


def apply_euclidean_alignment_train(
    X: np.ndarray,
    subject_ids: Sequence[int],
) -> Tuple[np.ndarray, Dict[int, np.ndarray]]:
    """Align each subject's training windows by its mean covariance R_s^{-1/2}."""
    X64 = np.asarray(X, dtype=np.float64)
    subj_arr = np.asarray(subject_ids)
    aligned = np.empty_like(X64, dtype=np.float32)
    whiteners: Dict[int, np.ndarray] = {}

    for s in np.unique(subj_arr):
        mask = subj_arr == s
        covs = compute_trial_covariances(X64[mask])
        r_mean = np.mean(covs, axis=0)
        w = _matrix_inv_sqrt(r_mean)
        whiteners[int(s)] = w
        aligned[mask] = np.einsum("cd,ndt->nct", w, X64[mask]).astype(np.float32)
    return aligned, whiteners


class OnlineEuclideanAligner:
    """Strictly causal running covariance alignment for unseen subjects/live streaming."""

    def __init__(self, n_channels: int = len(CAP_CHANNELS), ema_alpha: float = 0.04) -> None:
        self.n_channels = n_channels
        self.ema_alpha = ema_alpha
        self.reset()

    def reset(self) -> None:
        self._r_bar = np.eye(self.n_channels, dtype=np.float64)
        self._w = np.eye(self.n_channels, dtype=np.float64)
        self._count = 0

    def transform_window(self, window: np.ndarray, update: bool = True) -> np.ndarray:
        """Align a single causal window ``(C, T)`` using only past+current windows."""
        x = np.asarray(window, dtype=np.float64)
        if update:
            cov = (x @ x.T) / max(1, x.shape[1] - 1)
            cov /= max(float(np.trace(cov)), 1e-8)
            if self._count == 0:
                self._r_bar = cov
            else:
                alpha = max(self.ema_alpha, 1.0 / (self._count + 1))
                self._r_bar = (1.0 - alpha) * self._r_bar + alpha * cov
            self._count += 1
            if self._count >= 3:
                self._w = _matrix_inv_sqrt(self._r_bar)
        return (self._w @ x).astype(np.float32)


class FBCSPDecoder:
    """Sub-millisecond Filter Bank Common Spatial Patterns + Shrinkage-LDA classifier."""

    def __init__(
        self,
        sfreq: float = TARGET_SFREQ,
        n_samples: int = WINDOW_SAMPLES,
        bands: Tuple[Tuple[float, float], ...] = DEFAULT_FBCSP_BANDS,
        n_components_per_side: int = 2,
        reg: float = 1e-3,
    ) -> None:
        self.sfreq = sfreq
        self.n_samples = n_samples
        self.bands = bands
        self.n_components_per_side = n_components_per_side
        self.reg = reg

        freqs = np.fft.rfftfreq(n_samples, d=1.0 / sfreq)
        self._band_masks = [(freqs >= lo) & (freqs <= hi) for lo, hi in bands]
        self._hann = np.hanning(n_samples)[None, None, :]

        self._filters: List[np.ndarray] = []  # one (K_filters, C) per band
        self._scaler = StandardScaler()
        self._lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
        self._classes: Optional[np.ndarray] = None
        self._is_fitted = False

    def _extract_band_batch(self, X: np.ndarray, band_idx: int) -> np.ndarray:
        """Exact frequency-band extraction inside the causal window ``(N, C, T)``."""
        spec = np.fft.rfft(X, axis=-1)
        mask = self._band_masks[band_idx]
        spec_masked = np.zeros_like(spec)
        spec_masked[..., mask] = spec[..., mask]
        return np.fft.irfft(spec_masked, n=X.shape[-1], axis=-1)

    def _fit_ovr_csp(self, X_band: np.ndarray, y: np.ndarray, classes: np.ndarray) -> np.ndarray:
        """Fit One-vs-Rest CSP spatial filters for a single sub-band."""
        covs = compute_trial_covariances(X_band)
        C = X_band.shape[1]
        m = self.n_components_per_side
        spatial_filters: List[np.ndarray] = []

        target_classes = classes if len(classes) > 2 else classes[:1]
        for cls in target_classes:
            c_pos = np.mean(covs[y == cls], axis=0)
            c_neg = np.mean(covs[y != cls], axis=0)
            c_sum = c_pos + c_neg
            c_sum_reg = c_sum + self.reg * np.trace(c_sum) / max(1, C) * np.eye(C)
            eigvals, eigvecs = linalg.eigh(c_pos, c_sum_reg)
            # eigvecs columns sorted ascending: bottom m and top m maximize variance ratio
            idx = np.concatenate([np.arange(m), np.arange(C - m, C)])
            spatial_filters.append(eigvecs[:, idx].T)  # (2*m, C)

        return np.vstack(spatial_filters).astype(np.float64)

    def _transform_features(self, X: np.ndarray) -> np.ndarray:
        X64 = np.asarray(X, dtype=np.float64)
        feats: List[np.ndarray] = []
        for b_idx, W in enumerate(self._filters):
            Xb = self._extract_band_batch(X64, b_idx)
            # Project: (K, C) x (N, C, T) -> (N, K, T)
            proj = np.einsum("kc,nct->nkt", W, Xb)
            var = np.var(proj, axis=-1)
            # Log-normalized variance features
            var_sum = np.sum(var, axis=1, keepdims=True) + 1e-12
            feats.append(np.log(var / var_sum + 1e-8))
        return np.hstack(feats)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "FBCSPDecoder":
        X64 = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y)
        self._classes = np.unique(y_arr)
        self._filters = []
        for b_idx in range(len(self.bands)):
            Xb = self._extract_band_batch(X64, b_idx)
            self._filters.append(self._fit_ovr_csp(Xb, y_arr, self._classes))

        feats = self._transform_features(X64)
        feats_scaled = self._scaler.fit_transform(feats)
        self._lda.fit(feats_scaled, y_arr)
        self._is_fitted = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError("FBCSPDecoder must be fitted before predict_proba")
        feats = self._transform_features(X)
        feats_scaled = self._scaler.transform(feats)
        return self._lda.predict_proba(feats_scaled).astype(np.float32)

    def predict_single(self, window: np.ndarray) -> np.ndarray:
        return self.predict_proba(window[None, :, :])[0]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: Path) -> "FBCSPDecoder":
        with path.open("rb") as f:
            return pickle.load(f)
