"""Real-time EEG stream sources (PhysioNet EDF replay & synthetic) + live artifact injector."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Protocol, Sequence, Tuple

import numpy as np

from neuro_bridge.config import (
    CAP_CHANNELS,
    IDX_C3,
    IDX_C4,
    IDX_CZ,
    IDX_FP1,
    IDX_FP2,
    IDX_FZ,
    IDX_T7,
    IDX_T8,
    STATE_REST,
    TARGET_SFREQ,
)
from neuro_bridge.dataset import FEET_IMAGERY_RUNS, LR_IMAGERY_RUNS, load_physionet_run


@dataclass
class ArtifactConfig:
    """Toggleable real-world dry-electrode artifact stressors."""

    blink_burst: bool = False
    jaw_emg: bool = False
    powerline_60hz: bool = False
    motion_drift: bool = False


class ArtifactInjector:
    """Injects physically realistic dry-cap noise & intentional micro-gestures in real time."""

    def __init__(self, sfreq: float = TARGET_SFREQ, seed: int = 99) -> None:
        self.sfreq = sfreq
        self.rng = np.random.default_rng(seed)
        self._sample_cursor = 0
        self._bump_countdown = 0
        # Sample-accurate queues for one-shot UI gesture triggers
        self._double_blink_offset: Optional[int] = None
        self._jaw_tap_remaining = 0

    def reset(self) -> None:
        self._sample_cursor = 0
        self._bump_countdown = 0
        self._double_blink_offset = None
        self._jaw_tap_remaining = 0

    def trigger_event(self, event_name: str) -> None:
        """Schedule a realistic one-shot DOUBLE_BLINK or JAW_TAP pulse onto the live stream."""
        if event_name == "double_blink":
            self._double_blink_offset = 0
        elif event_name == "jaw_tap":
            self._jaw_tap_remaining = int(round(0.16 * self.sfreq))  # Crisp 160 ms light tap

    def apply(self, chunk_uv: np.ndarray, cfg: ArtifactConfig) -> np.ndarray:
        out = chunk_uv.copy()
        n = out.shape[1]
        t = (self._sample_cursor + np.arange(n, dtype=np.float64)) / self.sfreq

        if cfg.powerline_60hz:
            hum = 80.0 * np.sin(2.0 * np.pi * 60.0 * t)
            out += hum[None, :]

        if cfg.blink_burst:
            # Periodic eye blink pulse every ~1.2 s (strongest at Fp1/Fp2, decays posteriorly)
            phase = np.mod(t, 1.2)
            pulse = 115.0 * np.exp(-((phase - 0.35) ** 2) / (2.0 * 0.045 ** 2))
            out[IDX_FP1] += pulse
            out[IDX_FP2] += pulse
            out[IDX_FZ] += 0.32 * pulse
            out[IDX_C3] += 0.12 * pulse
            out[IDX_CZ] += 0.14 * pulse
            out[IDX_C4] += 0.12 * pulse

        # One-shot intentional double-blink (two bilateral peaks at 80ms and 380ms)
        if self._double_blink_offset is not None:
            local_t = (self._double_blink_offset + np.arange(n, dtype=np.float64)) / self.sfreq
            p1 = 115.0 * np.exp(-((local_t - 0.08) ** 2) / (2.0 * 0.025 ** 2))
            p2 = 115.0 * np.exp(-((local_t - 0.38) ** 2) / (2.0 * 0.025 ** 2))
            pulse = p1 + p2
            out[IDX_FP1] += pulse
            out[IDX_FP2] += pulse
            self._double_blink_offset += n
            if self._double_blink_offset > int(round(0.55 * self.sfreq)):
                self._double_blink_offset = None

        # Sustained uncontrolled jaw clench vs crisp one-shot light jaw tap
        # Frequencies (43 Hz, 69 Hz) sit cleanly inside 40-75 Hz EMG band outside 50/60 Hz notches
        if cfg.jaw_emg or self._jaw_tap_remaining > 0:
            emg = (
                36.0 * np.sin(2.0 * np.pi * 43.0 * t + self.rng.uniform(0, 2 * np.pi))
                + 32.0 * np.sin(2.0 * np.pi * 69.0 * t + self.rng.uniform(0, 2 * np.pi))
                + self.rng.normal(0.0, 24.0, size=n)
            )
            if not cfg.jaw_emg and self._jaw_tap_remaining < n:
                emg[self._jaw_tap_remaining :] = 0.0
            out[IDX_T7] += emg
            out[IDX_T8] += emg * 0.95
            out[IDX_FZ] += emg * 0.20
            if self._jaw_tap_remaining > 0:
                self._jaw_tap_remaining = max(0, self._jaw_tap_remaining - n)

        if cfg.motion_drift:
            # Slow cap sway + periodic sharp electrode pop > 220 uV
            sway = 55.0 * np.sin(2.0 * np.pi * 0.45 * t)
            out += sway[None, :]
            if self._bump_countdown <= 0:
                pop_idx = min(n - 1, 0)
                out[IDX_C3, pop_idx] += 260.0
                out[IDX_FP1, pop_idx] -= 230.0
                self._bump_countdown = int(self.sfreq * 1.5)
            else:
                self._bump_countdown -= n

        self._sample_cursor += n
        return out.astype(np.float32)


class EEGSource(Protocol):
    """Unified streaming source protocol for virtual replay or future hardware BLE/LSL."""

    sfreq: float
    source_name: str

    def read_chunk(self, n_samples: int) -> Tuple[np.ndarray, str]:
        """Return ``(chunk_uv shape (8, n_samples), ground_truth_label)``."""
        ...


class PhysioNetReplaySource:
    """Streams real continuous 8-channel PhysioNet EEGBCI recordings in a loop."""

    def __init__(
        self,
        subject_id: int = 1,
        runs: Sequence[int] = (4, 6),
        data_dir: Optional[Path] = None,
    ) -> None:
        self.sfreq = TARGET_SFREQ
        self.subject_id = subject_id
        self.source_name = f"physionet_s{subject_id:03d}"

        chunks: List[np.ndarray] = []
        labels: List[str] = []

        for run_id in runs:
            raw_uv, events = load_physionet_run(subject_id, run_id, data_dir=data_dir)
            n_samp = raw_uv.shape[1]
            run_labels = [STATE_REST] * n_samp

            is_lr = run_id in LR_IMAGERY_RUNS or run_id in (3, 7, 11)
            is_feet = run_id in FEET_IMAGERY_RUNS or run_id in (5, 9, 13)

            for onset, dur, desc in events:
                lbl = STATE_REST
                if is_lr and desc == "T1":
                    lbl = "LEFT"
                elif is_lr and desc == "T2":
                    lbl = "RIGHT"
                elif is_feet and desc == "T2":
                    lbl = "FORWARD"
                end = min(n_samp, onset + dur)
                for idx in range(max(0, onset), end):
                    run_labels[idx] = lbl

            chunks.append(raw_uv)
            labels.extend(run_labels)

        self._data = np.concatenate(chunks, axis=1).astype(np.float32)
        self._labels = labels
        self._cursor = 0
        self._locked_label: Optional[str] = None
        self._locked_span_idx = 0
        self._locked_offset = 0
        self._label_spans: dict[str, List[Tuple[int, int]]] = self._index_label_spans(labels)

    @staticmethod
    def _index_label_spans(labels: List[str]) -> dict[str, List[Tuple[int, int]]]:
        spans: dict[str, List[Tuple[int, int]]] = {}
        i = 0
        n = len(labels)
        while i < n:
            lbl = labels[i]
            j = i
            while j < n and labels[j] == lbl:
                j += 1
            # Use pure active imagery window (skip 0.5s onset & 0.4s post-trial rebound)
            if (j - i) >= 400:
                spans.setdefault(lbl, []).append((i + 80, j - 64))
            i = j
        return spans

    def set_forced_intent(self, state: Optional[str]) -> None:
        """Jump playback to real recorded trials of ``state`` (or None for continuous loop)."""
        if state is None or state not in self._label_spans:
            self._locked_label = None
            return
        self._locked_label = state
        # Start on span 1 if multiple spans exist (avoids initial run-start transients)
        span_list = self._label_spans[state]
        self._locked_span_idx = 1 if len(span_list) > 1 else 0
        self._locked_offset = 0

    def read_chunk(self, n_samples: int) -> Tuple[np.ndarray, str]:
        if self._locked_label is not None and self._locked_label in self._label_spans:
            span_list = self._label_spans[self._locked_label]
            out = np.empty((len(CAP_CHANNELS), n_samples), dtype=np.float32)
            fade_len = 16  # 100 ms cosine cross-fade across trial boundaries
            for i in range(n_samples):
                s0, s1 = span_list[self._locked_span_idx]
                span_len = max(1, s1 - s0)
                pos = self._locked_offset
                sample = self._data[:, s0 + pos]
                # Smoothly cross-fade tail of current trial into head of next trial
                rem = span_len - pos
                if rem <= fade_len:
                    next_idx = (self._locked_span_idx + 1) % len(span_list)
                    ns0, _ = span_list[next_idx]
                    alpha = 0.5 * (1.0 - np.cos(np.pi * (fade_len - rem + 1) / (fade_len + 1)))
                    sample = (1.0 - alpha) * sample + alpha * self._data[:, ns0 + (fade_len - rem)]
                out[:, i] = sample
                self._locked_offset += 1
                if self._locked_offset >= span_len:
                    self._locked_span_idx = (self._locked_span_idx + 1) % len(span_list)
                    self._locked_offset = fade_len if span_len > fade_len else 0
            return out, self._locked_label

        total = self._data.shape[1]
        out = np.empty((len(CAP_CHANNELS), n_samples), dtype=np.float32)
        chunk_labels: List[str] = []
        for i in range(n_samples):
            idx = (self._cursor + i) % total
            out[:, i] = self._data[:, idx]
            chunk_labels.append(self._labels[idx])
        self._cursor = (self._cursor + n_samples) % total
        gt = chunk_labels[-1]
        return out, gt


class SyntheticStreamSource:
    """Offline physics-realistic 8-channel EEG generator cycling REST -> LEFT -> RIGHT -> FORWARD."""

    def __init__(self, sfreq: float = TARGET_SFREQ, seed: int = 7) -> None:
        self.sfreq = sfreq
        self.source_name = "synthetic_virtual_cap"
        self.rng = np.random.default_rng(seed)
        self._cursor = 0
        self._forced_state: Optional[str] = None
        # 5-second blocks cycling cleanly
        self._schedule = [STATE_REST, "LEFT", STATE_REST, "RIGHT", STATE_REST, "FORWARD"]
        self._block_samples = int(5.0 * sfreq)

    def set_forced_intent(self, state: Optional[str]) -> None:
        """Allow UI demo buttons to override mental state on demand (or None for auto cycle)."""
        self._forced_state = state

    def read_chunk(self, n_samples: int) -> Tuple[np.ndarray, str]:
        t = (self._cursor + np.arange(n_samples, dtype=np.float64)) / self.sfreq
        if self._forced_state is not None:
            gt = self._forced_state
        else:
            block_idx = (self._cursor // self._block_samples) % len(self._schedule)
            gt = self._schedule[block_idx]

        sig = self.rng.normal(0.0, 4.8, size=(len(CAP_CHANNELS), n_samples))
        mu = 12.5 * np.sin(2.0 * np.pi * 10.5 * t)
        beta = 5.2 * np.sin(2.0 * np.pi * 20.5 * t)

        if gt == STATE_REST:
            # Relaxed resting idling: strong Cz & symmetric C3/C4 mu (no Cz suppression, no L/R asymmetry)
            sig[IDX_C3] += 11.0 * np.sin(2.0 * np.pi * 10.5 * t + 0.5)
            sig[IDX_C4] += 11.0 * np.sin(2.0 * np.pi * 10.5 * t + 0.5)
            sig[IDX_CZ] += 14.5 * np.sin(2.0 * np.pi * 10.5 * t + 0.5)
            sig[IDX_FZ] += 5.0 * np.sin(2.0 * np.pi * 6.0 * t)
        else:
            sig[IDX_C3] += mu + beta
            sig[IDX_C4] += mu + beta
            sig[IDX_CZ] += 0.85 * (mu + beta)
            sig[IDX_FZ] += 8.0 * np.sin(2.0 * np.pi * 6.0 * t)

        sig[IDX_FP1] += 3.0 * np.sin(2.0 * np.pi * 1.4 * t)
        sig[IDX_FP2] += 3.0 * np.sin(2.0 * np.pi * 1.4 * t)

        if gt == "LEFT":
            sig[IDX_C4] -= 0.75 * (mu + beta)
            sig[IDX_C3] += 0.25 * beta
        elif gt == "RIGHT":
            sig[IDX_C3] -= 0.75 * (mu + beta)
            sig[IDX_C4] += 0.25 * beta
        elif gt == "FORWARD":
            sig[IDX_CZ] -= 0.78 * (mu + beta)
            sig[IDX_FZ] += 6.0 * np.sin(2.0 * np.pi * 19.0 * t)
        elif gt == "LOW_FOCUS":
            # High frontal theta + high alpha idling, low beta
            sig[IDX_FZ] += 18.0 * np.sin(2.0 * np.pi * 5.5 * t)
            sig[IDX_C3] += 14.0 * np.sin(2.0 * np.pi * 10.0 * t)
            sig[IDX_C4] += 14.0 * np.sin(2.0 * np.pi * 10.0 * t)

        self._cursor += n_samples
        return sig.astype(np.float32), gt
