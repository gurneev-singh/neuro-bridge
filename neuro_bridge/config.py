"""Core hardware, DSP, and decoder constants for neuro-bridge."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

# Hardware-realistic 8-channel smart baseball cap montage (10-10 naming):
# - Sweatband front/temple ring: Fp1, Fp2 (EOG/frontal), T7, T8 (temporal EMG / audio guard)
# - Crown flexible bridge: Fz (frontal theta / focus), C3, Cz, C4 (sensorimotor mu/beta ERD)
CAP_CHANNELS: Tuple[str, ...] = ("Fp1", "Fp2", "Fz", "C3", "Cz", "C4", "T7", "T8")
MOTOR_CHANNELS: Tuple[str, ...] = ("Fz", "C3", "Cz", "C4")
EOG_CHANNELS: Tuple[str, ...] = ("Fp1", "Fp2")
TEMPORAL_CHANNELS: Tuple[str, ...] = ("T7", "T8")

# Channel indices inside CAP_CHANNELS
IDX_FP1 = 0
IDX_FP2 = 1
IDX_FZ = 2
IDX_C3 = 3
IDX_CZ = 4
IDX_C4 = 5
IDX_T7 = 6
IDX_T8 = 7

# Native sampling rate of PhysioNet EEGBCI (160 Hz)
TARGET_SFREQ: float = 160.0

# Sliding window & real-time hop budget
WINDOW_SEC: float = 1.25
WINDOW_SAMPLES: int = int(round(WINDOW_SEC * TARGET_SFREQ))  # 200 samples
HOP_SAMPLES: int = 2  # 12.5 ms per decode hop (80 Hz update rate)
LATENCY_BUDGET_MS: float = 15.0

# Decoded intent classes (active motor imagery classes)
INTENT_CLASSES: Tuple[str, ...] = ("LEFT", "RIGHT", "FORWARD")
CLASS_TO_ID = {label: idx for idx, label in enumerate(INTENT_CLASSES)}
ID_TO_CLASS = {idx: label for idx, label in enumerate(INTENT_CLASSES)}

# Runtime high-level states (includes confidence-gated REST & safety ARTIFACT_HOLD)
STATE_REST = "REST"
STATE_ARTIFACT_HOLD = "ARTIFACT_HOLD"


@dataclass(frozen=True)
class DSPConfig:
    """Configuration for causal dry-EEG signal conditioning and artifact gating."""

    sfreq: float = TARGET_SFREQ
    notch_freqs: Tuple[float, ...] = (50.0, 60.0)
    notch_q: float = 30.0
    bandpass_low_hz: float = 1.0
    bandpass_high_hz: float = 40.0
    bandpass_order: int = 4
    mi_low_hz: float = 8.0
    mi_high_hz: float = 30.0
    use_mi_band_for_norm: bool = True
    emg_low_hz: float = 40.0
    emg_high_hz: float = 75.0
    emg_rms_threshold_uv: float = 18.0
    motion_ptp_threshold_uv: float = 180.0
    eog_nlms_mu: float = 0.015
    eog_max_weight: float = 0.75
    norm_ema_tau_sec: float = 10.0
    norm_clip_std: float = 8.0
    use_eog_regression: bool = True
    use_causal_norm: bool = True
    shared_channel_scale: bool = True  # Preserve C3/C4 spatial amplitude asymmetry
    enable_gesture_triggers: bool = True
    double_blink_thresh_uv: float = 65.0
