"""Strictly causal dry-EEG preprocessing, artifact gating, and focus biomarkers.

All filters and normalizers operate sample-by-sample or chunk-by-chunk using persistent
filter states (``sosfilt`` with ``zi``) and causal running statistics. No zero-phase
(``filtfilt``) or future-sample lookahead is permitted anywhere in this module.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
from scipy import signal

from neuro_bridge.config import (
    CAP_CHANNELS,
    DSPConfig,
    IDX_C3,
    IDX_C4,
    IDX_CZ,
    IDX_FP1,
    IDX_FP2,
    IDX_FZ,
    IDX_T7,
    IDX_T8,
)


@dataclass
class DSPTelemetry:
    """Diagnostic telemetry emitted for each processed EEG chunk."""

    artifact_detected: bool
    artifact_reason: Optional[str]
    gesture_trigger: Optional[str]
    emg_rms_uv: float
    motion_ptp_uv: float
    audio_guard_active: bool
    focus_score: float
    cognitive_load: float
    band_powers: Dict[str, float]


def _design_notch_sos(freq_hz: float, q: float, sfreq: float) -> np.ndarray:
    b, a = signal.iirnotch(w0=freq_hz, Q=q, fs=sfreq)
    return signal.tf2sos(b, a).astype(np.float64)


class CausalEEGPreprocessor:
    """Stateful, strictly causal preprocessor for 8-channel dry-cap EEG.

    Expects input chunks in microvolts (uV) of shape ``(8, n_samples)``.
    """

    def __init__(self, cfg: Optional[DSPConfig] = None, n_channels: int = len(CAP_CHANNELS)) -> None:
        self.cfg = cfg or DSPConfig()
        self.n_channels = n_channels

        # Build causal SOS cascade: powerline notches + 1-40 Hz bandpass
        sos_parts = [
            _design_notch_sos(f, self.cfg.notch_q, self.cfg.sfreq)
            for f in self.cfg.notch_freqs
            if 0.0 < f < (self.cfg.sfreq * 0.5 - 1.0)
        ]
        bp_sos = signal.butter(
            self.cfg.bandpass_order,
            [self.cfg.bandpass_low_hz, self.cfg.bandpass_high_hz],
            btype="bandpass",
            fs=self.cfg.sfreq,
            output="sos",
        ).astype(np.float64)
        sos_parts.append(bp_sos)
        self._main_sos = np.vstack(sos_parts)

        # Separate 8-30 Hz causal SOS for sensorimotor mu/beta MI decoding
        self._mi_sos = signal.butter(
            4,
            [self.cfg.mi_low_hz, self.cfg.mi_high_hz],
            btype="bandpass",
            fs=self.cfg.sfreq,
            output="sos",
        ).astype(np.float64)

        # Separate 40-75 Hz SOS monitor for temporalis EMG / jaw-clench detection
        nyquist = self.cfg.sfreq * 0.5
        emg_hi = min(self.cfg.emg_high_hz, nyquist - 1.0)
        self._emg_sos = signal.butter(
            4,
            [self.cfg.emg_low_hz, emg_hi],
            btype="bandpass",
            fs=self.cfg.sfreq,
            output="sos",
        ).astype(np.float64)

        self.reset()

    def reset(self) -> None:
        """Reset all filter states, NLMS weights, and causal normalizer accumulators."""
        self._main_zi = np.zeros((self._main_sos.shape[0], self.n_channels, 2), dtype=np.float64)
        self._mi_zi = np.zeros((self._mi_sos.shape[0], self.n_channels, 2), dtype=np.float64)
        self._emg_zi = np.zeros((self._emg_sos.shape[0], self.n_channels, 2), dtype=np.float64)

        # Causal NLMS weights projecting [Fp1, Fp2] -> cortical channels [Fz, C3, Cz, C4]
        self._eog_targets = (IDX_FZ, IDX_C3, IDX_CZ, IDX_C4)
        self._eog_weights = np.zeros((len(self._eog_targets), 2), dtype=np.float64)

        # Causal running EMA mean & variance per channel
        self._ema_alpha = float(1.0 / max(1.0, self.cfg.sfreq * self.cfg.norm_ema_tau_sec))
        self._ema_mean = np.zeros(self.n_channels, dtype=np.float64)
        self._ema_var = np.ones(self.n_channels, dtype=np.float64)
        self._norm_initialized = False

        # Recent 250 ms EMG & filtered buffer for artifact gating + smooth focus readout
        self._gate_len = max(8, int(round(0.25 * self.cfg.sfreq)))
        self._fast_emg_len = max(4, int(round(0.05 * self.cfg.sfreq)))
        self._emg_ring = np.zeros((self.n_channels, self._gate_len), dtype=np.float64)
        self._bp_ring = np.zeros((self.n_channels, self._gate_len), dtype=np.float64)
        self._focus_ema = 0.5
        self._load_ema = 0.4
        self._focus_initialized = False

        # Intentional micro-gesture state (double-blink on Fp1/Fp2 + short jaw-tap on T7/T8)
        self._sample_counter = 0
        self._last_blink_sample = -10_000
        self._blink_active = False
        self._last_gesture_sample = -10_000
        self._emg_burst_samples = 0
        self._emg_burst_active = False

    def process_chunk(
        self,
        chunk_uv: np.ndarray,
        audio_active: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, DSPTelemetry]:
        """Process a chunk of shape ``(8, n_samples)`` in microvolts strictly causally.

        Returns:
            filtered_uv: Filtered, EOG-cleaned EEG in uV, shape ``(8, n_samples)`` (float32).
            normalized: Causally z-scored EEG ready for neural decoding, shape ``(8, n_samples)``.
            telemetry: Artifact gate & spectral Focus metrics for this chunk.
        """
        x = np.asarray(chunk_uv, dtype=np.float64)
        if x.ndim != 2 or x.shape[0] != self.n_channels:
            raise ValueError(f"Expected shape ({self.n_channels}, n_samples), got {x.shape}")
        if x.shape[1] == 0:
            raise ValueError("Chunk must contain at least 1 sample")

        # 1. Causal powerline notch + 1-40 Hz bandpass
        filtered, self._main_zi = signal.sosfilt(self._main_sos, x, axis=-1, zi=self._main_zi)

        # 2. Causal 40-75 Hz EMG monitor (measured before EOG subtraction)
        emg_band, self._emg_zi = signal.sosfilt(self._emg_sos, x, axis=-1, zi=self._emg_zi)

        # 3. Bone-conduction audio echo guard:
        #    When temple transducers play near T7/T8, attenuate temporal coupling & freeze EOG adaptation.
        if audio_active:
            filtered[IDX_T7, :] *= 0.25
            filtered[IDX_T8, :] *= 0.25

        # 4. Causal NLMS EOG blink subtraction (Fp1, Fp2 -> Fz, C3, Cz, C4)
        if self.cfg.use_eog_regression and not audio_active:
            filtered = self._apply_causal_eog_nlms(filtered)

        # 5. Update short 250 ms artifact gate ring buffers
        n = filtered.shape[1]
        if n >= self._gate_len:
            self._emg_ring[:] = emg_band[:, -self._gate_len :]
            self._bp_ring[:] = filtered[:, -self._gate_len :]
        else:
            self._emg_ring = np.roll(self._emg_ring, -n, axis=1)
            self._emg_ring[:, -n:] = emg_band
            self._bp_ring = np.roll(self._bp_ring, -n, axis=1)
            self._bp_ring[:, -n:] = filtered

        # Evaluate EMG & motion gates. During audio playback, evaluate EMG on non-temporal channels
        # to avoid false jaw-clench vetoes from bone-conduction vibration at T7/T8.
        emg_channels = (IDX_FZ, IDX_C3, IDX_C4) if audio_active else (IDX_T7, IDX_T8)
        emg_rms = float(np.sqrt(np.mean(self._emg_ring[list(emg_channels), :] ** 2)))
        emg_fast_rms = float(np.sqrt(np.mean(self._emg_ring[list(emg_channels), -self._fast_emg_len :] ** 2)))
        # Measure ring_ptp on EOG-cleaned cortical+temporal channels so natural blinks on Fp1/Fp2
        # don't spam MOTION_POP; sharp electrode pops anywhere still trip raw_step_max.
        ring_ptp = float(np.max(np.ptp(self._bp_ring[[IDX_FZ, IDX_C3, IDX_CZ, IDX_C4, IDX_T7, IDX_T8], :], axis=1)))
        raw_step_max = float(np.max(np.abs(np.diff(x, axis=1)))) if x.shape[1] > 1 else 0.0
        motion_ptp = max(ring_ptp, raw_step_max)

        artifact_reason: Optional[str] = None
        if motion_ptp > self.cfg.motion_ptp_threshold_uv:
            artifact_reason = "MOTION_POP"
        elif emg_rms > self.cfg.emg_rms_threshold_uv:
            artifact_reason = "JAW_EMG"
        artifact_detected = artifact_reason is not None

        # 6. Layer 1 Intentional micro-gesture detectors:
        #    - DOUBLE_BLINK on bilateral Fp1/Fp2
        #    - JAW_TAP on crisp 50-420 ms T7/T8 EMG pulse (sustained >420 ms stays JAW_EMG veto)
        gesture_trigger: Optional[str] = None
        if self.cfg.enable_gesture_triggers and motion_ptp <= self.cfg.motion_ptp_threshold_uv:
            if not audio_active:
                gesture_trigger = self._update_jaw_tap(emg_fast_rms, n)
            if gesture_trigger is None and not artifact_detected:
                gesture_trigger = self._detect_double_blink(filtered)

        # 7. Causal MI sub-band (8-30 Hz) + asymmetry-preserving causal scaling
        if self.cfg.use_mi_band_for_norm:
            mi_sig, self._mi_zi = signal.sosfilt(self._mi_sos, filtered, axis=-1, zi=self._mi_zi)
        else:
            mi_sig = filtered

        if self.cfg.use_causal_norm:
            normalized = self._apply_causal_norm(mi_sig, freeze=artifact_detected)
        else:
            normalized = mi_sig.copy()

        # 8. Layer 2 Cognitive State (Focus + Frontal Cognitive Load)
        focus_score, cognitive_load, band_powers = self._compute_focus_metrics(self._bp_ring)
        self._sample_counter += n

        telemetry = DSPTelemetry(
            artifact_detected=artifact_detected,
            artifact_reason=artifact_reason,
            gesture_trigger=gesture_trigger,
            emg_rms_uv=round(emg_rms, 3),
            motion_ptp_uv=round(motion_ptp, 3),
            audio_guard_active=audio_active,
            focus_score=round(focus_score, 4),
            cognitive_load=round(cognitive_load, 4),
            band_powers=band_powers,
        )
        return filtered.astype(np.float32), normalized.astype(np.float32), telemetry

    def _update_jaw_tap(self, emg_fast_rms: float, n_samples: int) -> Optional[str]:
        """Classify a crisp 50-420 ms T7/T8 EMG burst as JAW_TAP; reject sustained clenching."""
        hi = self.cfg.emg_rms_threshold_uv
        lo = hi * 0.65
        min_samp = int(round(0.05 * self.cfg.sfreq))
        max_samp = int(round(0.42 * self.cfg.sfreq))
        refrac = int(round(0.8 * self.cfg.sfreq))
        triggered: Optional[str] = None

        if emg_fast_rms >= hi:
            self._emg_burst_active = True
            self._emg_burst_samples += n_samples
        elif self._emg_burst_active and emg_fast_rms < lo:
            if (
                min_samp <= self._emg_burst_samples <= max_samp
                and (self._sample_counter - self._last_gesture_sample) >= refrac
            ):
                triggered = "JAW_TAP"
                self._last_gesture_sample = self._sample_counter
            self._emg_burst_active = False
            self._emg_burst_samples = 0
        elif self._emg_burst_active:
            self._emg_burst_samples += n_samples
        return triggered

    def _detect_double_blink(self, filtered: np.ndarray) -> Optional[str]:
        """Detect intentional bilateral double-blink on Fp1/Fp2 (150-550 ms apart)."""
        bilateral = 0.5 * (np.abs(filtered[IDX_FP1, :]) + np.abs(filtered[IDX_FP2, :]))
        hi = self.cfg.double_blink_thresh_uv
        lo = hi * 0.45
        min_gap = int(round(0.15 * self.cfg.sfreq))
        max_gap = int(round(0.55 * self.cfg.sfreq))
        refrac = int(round(1.0 * self.cfg.sfreq))
        triggered: Optional[str] = None

        for idx_s, v in enumerate(bilateral):
            s = self._sample_counter + idx_s
            if not self._blink_active and v >= hi:
                self._blink_active = True
                gap = s - self._last_blink_sample
                if min_gap <= gap <= max_gap and (s - self._last_gesture_sample) >= refrac:
                    triggered = "DOUBLE_BLINK"
                    self._last_gesture_sample = s
                    self._last_blink_sample = -10_000
                else:
                    self._last_blink_sample = s
            elif self._blink_active and v < lo:
                self._blink_active = False
        return triggered

    def _apply_causal_eog_nlms(self, filtered: np.ndarray) -> np.ndarray:
        """Subtract correlated Fp1/Fp2 blink transients causally via bounded NLMS."""
        out = filtered.copy()
        refs = filtered[[IDX_FP1, IDX_FP2], :]  # (2, n_samples)
        mu = self.cfg.eog_nlms_mu
        w_lim = self.cfg.eog_max_weight
        leak = 0.9995

        for t in range(out.shape[1]):
            r = refs[:, t]
            norm_sq = float(r[0] * r[0] + r[1] * r[1]) + 1.0
            # Cap adaptation step during extreme spikes so single-sample pops don't hijack weights
            adapt_ok = norm_sq < 6400.0
            for idx_pos, ch_idx in enumerate(self._eog_targets):
                w = self._eog_weights[idx_pos]
                err = out[ch_idx, t] - (w[0] * r[0] + w[1] * r[1])
                out[ch_idx, t] = err
                if adapt_ok:
                    w = leak * w + (mu * err / norm_sq) * r
                    np.clip(w, -w_lim, w_lim, out=w)
                    self._eog_weights[idx_pos] = w
        return out

    def _apply_causal_norm(self, filtered: np.ndarray, freeze: bool = False) -> np.ndarray:
        """Causal EMA scaling. When shared_channel_scale=True, preserves C3/C4 lateral asymmetry."""
        n = filtered.shape[1]
        out = np.empty_like(filtered)
        alpha = self._ema_alpha
        clip_v = self.cfg.norm_clip_std
        shared = self.cfg.shared_channel_scale

        for t in range(n):
            sample = filtered[:, t]
            if not self._norm_initialized:
                self._ema_mean[:] = sample
                self._ema_var[:] = np.maximum(sample ** 2, 25.0)
                self._norm_initialized = True
            elif not freeze:
                diff = sample - self._ema_mean
                self._ema_mean += alpha * diff
                self._ema_var = (1.0 - alpha) * (self._ema_var + alpha * (diff ** 2))
            if shared:
                scale = float(np.sqrt(max(float(np.mean(self._ema_var)), 1e-4)))
                out[:, t] = np.clip((sample - self._ema_mean) / scale, -clip_v, clip_v)
            else:
                std = np.sqrt(np.maximum(self._ema_var, 1e-4))
                out[:, t] = np.clip((sample - self._ema_mean) / std, -clip_v, clip_v)
        return out

    def _compute_focus_metrics(self, window_uv: np.ndarray) -> Tuple[float, float, Dict[str, float]]:
        """Compute Theta/Alpha/Beta power, Focus score [0, 1], and Cognitive Load [0, 1]."""
        # Use cortical motor + frontal midline channels
        sig = window_uv[[IDX_FZ, IDX_C3, IDX_CZ, IDX_C4], :]
        n = sig.shape[1]
        if n < 16:
            return self._focus_ema, self._load_ema, {"theta": 0.0, "alpha": 0.0, "beta": 0.0}

        hann = np.hanning(n)
        spec = np.fft.rfft(sig * hann[None, :], axis=1)
        freqs = np.fft.rfftfreq(n, d=1.0 / self.cfg.sfreq)
        psd = (np.abs(spec) ** 2) / (np.sum(hann ** 2) * self.cfg.sfreq + 1e-12)

        def band_power(lo: float, hi: float, ch_slice=slice(None)) -> float:
            mask = (freqs >= lo) & (freqs < hi)
            if not np.any(mask):
                return 0.0
            return float(np.mean(np.sum(psd[ch_slice, :][:, mask], axis=1)))

        theta = band_power(4.0, 8.0)
        alpha = band_power(8.0, 13.0)
        beta = band_power(13.0, 30.0)
        fz_theta = band_power(4.0, 8.0, ch_slice=slice(0, 1))
        central_alpha = band_power(8.0, 13.0, ch_slice=slice(1, 4))

        # Combine Beta/(Alpha+Theta) engagement with Frontal-Theta / Central-Alpha cognitive load
        engagement = beta / (alpha + theta + 1e-6)
        workload = fz_theta / (central_alpha + 1e-6)
        raw_index = 0.65 * engagement + 0.35 * min(workload, 3.0) * 0.4
        instant_focus = float(1.0 / (1.0 + np.exp(-2.2 * (raw_index - 0.65))))
        instant_load = float(1.0 / (1.0 + np.exp(-1.6 * (min(workload, 4.0) - 1.1))))

        if not self._focus_initialized:
            self._focus_ema = instant_focus
            self._load_ema = instant_load
            self._focus_initialized = True
        else:
            self._focus_ema = 0.90 * self._focus_ema + 0.10 * instant_focus
            self._load_ema = 0.90 * self._load_ema + 0.10 * instant_load

        return self._focus_ema, self._load_ema, {
            "theta": round(theta, 3),
            "alpha": round(alpha, 3),
            "beta": round(beta, 3),
        }


def compute_focus_from_window(window_uv: np.ndarray, sfreq: float = 160.0) -> float:
    """Stateless helper to score Focus [0, 1] on a full 1.25s EEG window."""
    sig = window_uv[[IDX_FZ, IDX_C3, IDX_CZ, IDX_C4], :]
    n = sig.shape[1]
    hann = np.hanning(n)
    spec = np.fft.rfft(sig * hann[None, :], axis=1)
    freqs = np.fft.rfftfreq(n, d=1.0 / sfreq)
    psd = (np.abs(spec) ** 2) / (np.sum(hann ** 2) * sfreq + 1e-12)

    def bp(lo: float, hi: float) -> float:
        mask = (freqs >= lo) & (freqs < hi)
        return float(np.mean(np.sum(psd[:, mask], axis=1))) if np.any(mask) else 0.0

    theta, alpha, beta = bp(4.0, 8.0), bp(8.0, 13.0), bp(13.0, 30.0)
    engagement = beta / (alpha + theta + 1e-6)
    return float(1.0 / (1.0 + np.exp(-2.2 * (engagement - 0.65))))
