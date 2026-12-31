"""PhysioNet EEGBCI 8-channel dataset loader with strict leak-free trial/run splitting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import mne
import numpy as np

from neuro_bridge.config import (
    CAP_CHANNELS,
    CLASS_TO_ID,
    DSPConfig,
    HOP_SAMPLES,
    IDX_C3,
    IDX_C4,
    IDX_CZ,
    IDX_FP1,
    IDX_FP2,
    IDX_FZ,
    TARGET_SFREQ,
    WINDOW_SAMPLES,
)
from neuro_bridge.dsp import CausalEEGPreprocessor

# PhysioNet EEGBCI Motor Imagery runs:
# - Runs 4, 8, 12: T1 = Left fist, T2 = Right fist
# - Runs 6, 10, 14: T1 = Both fists, T2 = Both feet (mapped to FORWARD)
LR_IMAGERY_RUNS: Tuple[int, ...] = (4, 8, 12)
FEET_IMAGERY_RUNS: Tuple[int, ...] = (6, 10, 14)
DEFAULT_IMAGERY_RUNS: Tuple[int, ...] = (4, 6, 8, 10, 12, 14)


@dataclass
class TrialRecord:
    """Single continuous motor-imagery trial in microvolts after causal conditioning."""

    subject_id: int
    run_id: int
    trial_id: int
    label: int
    label_name: str
    data_norm: np.ndarray  # shape (8, n_samples), causally filtered + normalized
    data_uv: np.ndarray  # shape (8, n_samples), causally filtered in uV


def load_physionet_run(
    subject_id: int,
    run_id: int,
    data_dir: Optional[Path] = None,
    dsp_cfg: Optional[DSPConfig] = None,
) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, int, str]]]:
    """Download/load one EEGBCI run, map to 8 cap channels, and return continuous data + events.

    Returns:
        raw_uv: Continuous raw EEG in uV of shape ``(8, n_samples)`` at 160 Hz.
        events_list: List of ``(sample_idx, duration_samples, annotation_str)``.
        Also returns filtered_uv? Wait: raw_uv is returned so callers/simulator can run causal DSP live!
    """
    mne.set_log_level("ERROR")
    target_dir = data_dir if data_dir is not None else Path("mne_data")
    target_dir.mkdir(parents=True, exist_ok=True)
    edf_paths = mne.datasets.eegbci.load_data(
        subjects=subject_id,
        runs=[run_id],
        path=str(target_dir),
        update_path=False,
        verbose=False,
    )
    raw = mne.io.read_raw_edf(edf_paths[0], preload=True, verbose=False)
    mne.datasets.eegbci.standardize(raw)

    if abs(float(raw.info["sfreq"]) - TARGET_SFREQ) > 1e-3:
        raw.resample(TARGET_SFREQ, verbose=False)

    missing = [ch for ch in CAP_CHANNELS if ch not in raw.ch_names]
    if missing:
        raise ValueError(f"Subject {subject_id} run {run_id} missing cap channels: {missing}")

    raw.pick(list(CAP_CHANNELS))
    raw_uv = (raw.get_data() * 1e6).astype(np.float32)  # Volts -> uV

    events: List[Tuple[int, int, str]] = []
    sfreq = float(raw.info["sfreq"])
    for onset_s, dur_s, desc in zip(
        raw.annotations.onset, raw.annotations.duration, raw.annotations.description
    ):
        s_idx = int(round(float(onset_s) * sfreq))
        d_samp = max(1, int(round(float(dur_s) * sfreq)))
        events.append((s_idx, d_samp, str(desc).strip()))

    return raw_uv, events


def load_physionet_trials(
    subjects: Sequence[int],
    runs: Sequence[int] = DEFAULT_IMAGERY_RUNS,
    data_dir: Optional[Path] = None,
    dsp_cfg: Optional[DSPConfig] = None,
    trial_offset_sec: float = 0.5,
    trial_duration_sec: float = 3.0,
) -> List[TrialRecord]:
    """Load and causally condition 3-class MI trials (LEFT, RIGHT, FORWARD) across subjects.

    Causal DSP runs forward across each continuous run so no future trial leaks into
    earlier samples, and each trial retains its metadata for strict leak-free splitting.
    """
    cfg = dsp_cfg or DSPConfig()
    trials: List[TrialRecord] = []
    offset_samp = int(round(trial_offset_sec * cfg.sfreq))
    dur_samp = int(round(trial_duration_sec * cfg.sfreq))
    global_trial_id = 0

    for subj in subjects:
        for run_id in runs:
            raw_uv, events = load_physionet_run(subj, run_id, data_dir=data_dir, dsp_cfg=cfg)
            pre = CausalEEGPreprocessor(cfg)
            filtered_uv, norm_sig, _ = pre.process_chunk(raw_uv, audio_active=False)

            is_lr_run = run_id in LR_IMAGERY_RUNS or run_id in (3, 7, 11)
            is_feet_run = run_id in FEET_IMAGERY_RUNS or run_id in (5, 9, 13)

            for onset_samp, _, desc in events:
                label_name: Optional[str] = None
                if is_lr_run and desc == "T1":
                    label_name = "LEFT"
                elif is_lr_run and desc == "T2":
                    label_name = "RIGHT"
                elif is_feet_run and desc == "T2":
                    label_name = "FORWARD"

                if label_name is None:
                    continue

                start = onset_samp + offset_samp
                end = start + dur_samp
                if end > norm_sig.shape[1] or (end - start) < WINDOW_SAMPLES:
                    continue

                trials.append(
                    TrialRecord(
                        subject_id=int(subj),
                        run_id=int(run_id),
                        trial_id=global_trial_id,
                        label=CLASS_TO_ID[label_name],
                        label_name=label_name,
                        data_norm=norm_sig[:, start:end].copy(),
                        data_uv=filtered_uv[:, start:end].copy(),
                    )
                )
                global_trial_id += 1

    return trials


def slice_trials_to_windows(
    trials: Sequence[TrialRecord],
    window_samples: int = WINDOW_SAMPLES,
    stride_samples: int = 16,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slice pre-split trials into sliding windows.

    Returns:
        X: float32 array of shape ``(n_windows, 8, window_samples)``
        y: int64 array of shape ``(n_windows,)``
        trial_ids: int64 array of shape ``(n_windows,)``
    """
    xs: List[np.ndarray] = []
    ys: List[int] = []
    tids: List[int] = []

    for tr in trials:
        n_samp = tr.data_norm.shape[1]
        for start in range(0, n_samp - window_samples + 1, stride_samples):
            xs.append(tr.data_norm[:, start : start + window_samples])
            ys.append(tr.label)
            tids.append(tr.trial_id)

    if not xs:
        return (
            np.empty((0, len(CAP_CHANNELS), window_samples), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.int64),
        )

    return np.stack(xs, axis=0).astype(np.float32), np.asarray(ys, dtype=np.int64), np.asarray(tids, dtype=np.int64)


def slice_trials_with_meta(
    trials: Sequence[TrialRecord],
    window_samples: int = WINDOW_SAMPLES,
    stride_samples: int = 16,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Slice pre-split trials into sliding windows, also returning per-window subject IDs."""
    xs: List[np.ndarray] = []
    ys: List[int] = []
    tids: List[int] = []
    sids: List[int] = []

    for tr in trials:
        n_samp = tr.data_norm.shape[1]
        for start in range(0, n_samp - window_samples + 1, stride_samples):
            xs.append(tr.data_norm[:, start : start + window_samples])
            ys.append(tr.label)
            tids.append(tr.trial_id)
            sids.append(tr.subject_id)

    if not xs:
        return (
            np.empty((0, len(CAP_CHANNELS), window_samples), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.int64),
        )

    return (
        np.stack(xs, axis=0).astype(np.float32),
        np.asarray(ys, dtype=np.int64),
        np.asarray(tids, dtype=np.int64),
        np.asarray(sids, dtype=np.int64),
    )


def split_trials_chronological(
    trials: Sequence[TrialRecord],
    test_fraction: float = 0.25,
) -> Tuple[List[TrialRecord], List[TrialRecord]]:
    """Split trials chronologically *per subject* (earlier trials train, later trials test).

    Guarantees zero overlapping sliding windows and mimics real-world calibration-then-use.
    """
    by_subj: Dict[int, List[TrialRecord]] = {}
    for tr in trials:
        by_subj.setdefault(tr.subject_id, []).append(tr)

    train_trials: List[TrialRecord] = []
    test_trials: List[TrialRecord] = []
    for subj, s_trials in sorted(by_subj.items()):
        s_sorted = sorted(s_trials, key=lambda t: (t.run_id, t.trial_id))
        split_idx = max(1, int(round(len(s_sorted) * (1.0 - test_fraction))))
        split_idx = min(split_idx, len(s_sorted) - 1) if len(s_sorted) > 1 else len(s_sorted)
        train_trials.extend(s_sorted[:split_idx])
        test_trials.extend(s_sorted[split_idx:])

    return train_trials, test_trials


def split_trials_by_subject(
    trials: Sequence[TrialRecord],
    test_subjects: Sequence[int],
) -> Tuple[List[TrialRecord], List[TrialRecord]]:
    """Strict subject-disjoint split for zero-shot cross-subject evaluation."""
    test_set = set(int(s) for s in test_subjects)
    train_trials = [t for t in trials if t.subject_id not in test_set]
    test_trials = [t for t in trials if t.subject_id in test_set]
    return train_trials, test_trials


def generate_synthetic_mi_trials(
    subjects: Sequence[int] = (1, 2, 3),
    trials_per_class: int = 12,
    trial_sec: float = 3.0,
    sfreq: float = TARGET_SFREQ,
    seed: int = 42,
) -> List[TrialRecord]:
    """Generate physics-realistic synthetic 8-channel motor imagery trials for fast tests.

    Encodes physiological mu (10 Hz) + beta (20 Hz) Event-Related Desynchronization (ERD):
    - LEFT: contralateral C4 mu/beta power suppression
    - RIGHT: contralateral C3 mu/beta power suppression
    - FORWARD: midline Cz + bilateral beta modulation
    """
    rng = np.random.default_rng(seed)
    n_samp = int(round(trial_sec * sfreq))
    t = np.arange(n_samp, dtype=np.float64) / sfreq
    trials: List[TrialRecord] = []
    tid = 0

    for subj in subjects:
        subj_freq_shift = rng.uniform(-0.8, 0.8)
        for rep in range(trials_per_class):
            for label_name in ("LEFT", "RIGHT", "FORWARD"):
                # Base 1/f-like colored background EEG + 10.5 Hz idle mu rhythm
                white = rng.normal(0.0, 4.0, size=(len(CAP_CHANNELS), n_samp))
                mu_base = 12.0 * np.sin(2 * np.pi * (10.5 + subj_freq_shift) * t + rng.uniform(0, 2 * np.pi))
                beta_base = 5.0 * np.sin(2 * np.pi * (20.5 + subj_freq_shift) * t + rng.uniform(0, 2 * np.pi))

                sig = white.copy()
                sig[IDX_C3] += mu_base + beta_base
                sig[IDX_C4] += mu_base + beta_base
                sig[IDX_CZ] += 0.8 * mu_base + 0.8 * beta_base
                sig[IDX_FZ] += 8.0 * np.sin(2 * np.pi * 6.0 * t + rng.uniform(0, 2 * np.pi))
                sig[IDX_FP1] += 4.0 * np.sin(2 * np.pi * 1.5 * t)
                sig[IDX_FP2] += 4.0 * np.sin(2 * np.pi * 1.5 * t)

                # Apply class-specific ERD (amplitude suppression)
                if label_name == "LEFT":
                    sig[IDX_C4] -= 0.72 * (mu_base + beta_base)
                    sig[IDX_C3] += 0.20 * mu_base
                elif label_name == "RIGHT":
                    sig[IDX_C3] -= 0.72 * (mu_base + beta_base)
                    sig[IDX_C4] += 0.20 * mu_base
                else:  # FORWARD (Feet -> Cz beta/mu suppression + frontal boost)
                    sig[IDX_CZ] -= 0.75 * (mu_base + beta_base)
                    sig[IDX_FZ] += 5.0 * np.sin(2 * np.pi * 18.0 * t)

                pre = CausalEEGPreprocessor(DSPConfig(sfreq=sfreq))
                filt, norm, _ = pre.process_chunk(sig)
                trials.append(
                    TrialRecord(
                        subject_id=int(subj),
                        run_id=4 if label_name in ("LEFT", "RIGHT") else 6,
                        trial_id=tid,
                        label=CLASS_TO_ID[label_name],
                        label_name=label_name,
                        data_norm=norm,
                        data_uv=filt,
                    )
                )
                tid += 1

    return trials
