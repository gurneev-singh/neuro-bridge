"""Guided live calibration recorder & fast custom FBCSP + EEGNet-ONNX trainer."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from neuro_bridge.config import CAP_CHANNELS, CLASS_TO_ID, INTENT_CLASSES, TARGET_SFREQ, WINDOW_SAMPLES
from neuro_bridge.models.eegnet import EEGNetClassifier, EEGNetConfig, OnnxEEGNetRunner
from neuro_bridge.models.fbcsp import FBCSPDecoder


@dataclass
class CalibrationStatus:
    active: bool
    completed: bool
    current_cue: Optional[str]
    progress: float
    trial_index: int
    total_trials: int
    message: str


class LiveCalibrationManager:
    """Collects guided LEFT/RIGHT/FORWARD segments from any active stream and fits custom models."""

    def __init__(
        self,
        sfreq: float = TARGET_SFREQ,
        trials_per_class: int = 3,
        trial_sec: float = 2.0,
    ) -> None:
        self.sfreq = sfreq
        self.trials_per_class = trials_per_class
        self.trial_samples = int(round(trial_sec * sfreq))
        self.skip_onset_samples = int(round(0.35 * sfreq))
        self.reset()

    def reset(self) -> None:
        self._active = False
        self._completed = False
        self._schedule: List[str] = []
        self._trial_idx = 0
        self._sample_in_trial = 0
        self._current_buf: List[np.ndarray] = []
        self._recorded_trials: List[Tuple[int, np.ndarray]] = []
        self._message = "Calibration idle"

    def start(self, trials_per_class: Optional[int] = None) -> CalibrationStatus:
        if trials_per_class is not None:
            self.trials_per_class = max(2, trials_per_class)
        self.reset()
        # Balanced round-robin schedule: LEFT, RIGHT, FORWARD
        for _ in range(self.trials_per_class):
            for cls_name in INTENT_CLASSES:
                self._schedule.append(cls_name)
        self._active = True
        self._message = f"Recording {len(self._schedule)} guided trials..."
        return self.status()

    @property
    def is_active(self) -> bool:
        return self._active

    def status(self) -> CalibrationStatus:
        total = len(self._schedule)
        if total == 0:
            return CalibrationStatus(
                active=False,
                completed=self._completed,
                current_cue=None,
                progress=1.0 if self._completed else 0.0,
                trial_index=0,
                total_trials=0,
                message=self._message,
            )
        cue = self._schedule[self._trial_idx] if self._active and self._trial_idx < total else None
        frac = (
            (self._trial_idx + (self._sample_in_trial / max(1, self.trial_samples))) / total
            if self._active
            else (1.0 if self._completed else 0.0)
        )
        return CalibrationStatus(
            active=self._active,
            completed=self._completed,
            current_cue=cue,
            progress=round(min(1.0, frac), 3),
            trial_index=min(self._trial_idx + 1, total) if self._active else total,
            total_trials=total,
            message=self._message,
        )

    def feed_norm_chunk(self, norm_chunk: np.ndarray, artifact_detected: bool) -> bool:
        """Feed causal MI-band samples during calibration. Returns True when recording finishes."""
        if not self._active:
            return False

        n = norm_chunk.shape[1]
        if not artifact_detected or self._sample_in_trial < self.skip_onset_samples:
            self._current_buf.append(norm_chunk.copy())
        self._sample_in_trial += n

        if self._sample_in_trial >= self.trial_samples:
            cue = self._schedule[self._trial_idx]
            full = np.concatenate(self._current_buf, axis=1) if self._current_buf else np.empty((len(CAP_CHANNELS), 0), dtype=np.float32)
            # Trim initial cue reaction delay
            trimmed = full[:, self.skip_onset_samples :]
            if trimmed.shape[1] >= WINDOW_SAMPLES:
                self._recorded_trials.append((CLASS_TO_ID[cue], trimmed))

            self._trial_idx += 1
            self._sample_in_trial = 0
            self._current_buf = []

            if self._trial_idx >= len(self._schedule):
                self._active = False
                self._completed = True
                self._message = "Training personalized FBCSP + EEGNet-ONNX..."
                return True

        return False

    def fit_custom_models(
        self,
        save_dir: Path,
        epochs: int = 18,
        base_weights_path: Optional[Path] = None,
    ) -> Tuple[OnnxEEGNetRunner, FBCSPDecoder, Dict[str, object]]:
        """Slice recorded trials into windows and fit personalized FBCSP + EEGNet-ONNX."""
        xs: List[np.ndarray] = []
        ys: List[int] = []
        for lbl, arr in self._recorded_trials:
            for start in range(0, arr.shape[1] - WINDOW_SAMPLES + 1, 8):
                xs.append(arr[:, start : start + WINDOW_SAMPLES])
                ys.append(lbl)

        if len(xs) < 6 or len(set(ys)) < 2:
            raise RuntimeError("Insufficient clean calibration windows recorded across classes.")

        X = np.stack(xs, axis=0).astype(np.float32)
        y = np.asarray(ys, dtype=np.int64)

        save_dir.mkdir(parents=True, exist_ok=True)
        fbcsp = FBCSPDecoder().fit(X, y)
        fbcsp.save(save_dir / "fbcsp_custom.joblib")

        net = EEGNetClassifier(EEGNetConfig())
        used_transfer = False
        if base_weights_path is not None and base_weights_path.exists():
            net.load_weights(base_weights_path).fine_tune(X, y, epochs=epochs)
            used_transfer = True
        else:
            net.fit(X, y, epochs=epochs)
        onnx_path = net.export_onnx(save_dir / "eegnet_custom.onnx")
        runner = OnnxEEGNetRunner(onnx_path)

        # In-session sanity score on collected windows (reported transparently as calibration fit)
        ens_probs = 0.5 * fbcsp.predict_proba(X) + 0.5 * runner.predict_proba(X)
        fit_acc = float(np.mean(np.argmax(ens_probs, axis=1) == y))
        tag = "transfer" if used_transfer else "scratch"
        self._message = f"Custom {tag} profile active ({len(X)} windows, fit={fit_acc * 100:.1f}%)"

        return runner, fbcsp, {
            "n_windows": int(len(X)),
            "n_trials": int(len(self._recorded_trials)),
            "used_transfer_base": used_transfer,
            "calibration_fit_acc": round(fit_acc, 4),
        }
