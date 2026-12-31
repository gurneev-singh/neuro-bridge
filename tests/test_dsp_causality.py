"""Unit tests verifying strict DSP causality, filtering, artifact gating, and audio guard."""

import numpy as np

from neuro_bridge.config import CAP_CHANNELS, DSPConfig, IDX_C3, IDX_C4, IDX_FP1, IDX_T7, IDX_T8
from neuro_bridge.dsp import CausalEEGPreprocessor


def test_strict_causality_no_future_leakage() -> None:
    """Output at t <= T_split must be identical even if future samples > T_split explode."""
    rng = np.random.default_rng(123)
    sig_a = rng.normal(0.0, 10.0, size=(len(CAP_CHANNELS), 400))
    sig_b = sig_a.copy()
    sig_b[:, 200:] += 5000.0  # Massive future disturbance

    pre_a = CausalEEGPreprocessor(DSPConfig())
    pre_b = CausalEEGPreprocessor(DSPConfig())

    # Process chunk-by-chunk up to sample 200
    filt_a1, norm_a1, _ = pre_a.process_chunk(sig_a[:, :200])
    filt_b1, norm_b1, _ = pre_b.process_chunk(sig_b[:, :200])
    np.testing.assert_allclose(filt_a1, filt_b1, atol=1e-6)
    np.testing.assert_allclose(norm_a1, norm_b1, atol=1e-6)

    # Even single-sample hop streaming must match bulk causal processing
    pre_stream = CausalEEGPreprocessor(DSPConfig())
    streamed = []
    for t in range(0, 200, 2):
        f_hop, _, _ = pre_stream.process_chunk(sig_a[:, t : t + 2])
        streamed.append(f_hop)
    filt_stream = np.concatenate(streamed, axis=1)
    np.testing.assert_allclose(filt_a1, filt_stream, atol=1e-4)


def test_powerline_notch_attenuates_60hz_hum() -> None:
    """Causal notch + bandpass must strongly attenuate 60 Hz interference while preserving 10 Hz mu."""
    sfreq = 160.0
    t = np.arange(800) / sfreq
    sig = np.zeros((len(CAP_CHANNELS), 800))
    sig[IDX_C3] = 20.0 * np.sin(2 * np.pi * 10.0 * t) + 120.0 * np.sin(2 * np.pi * 60.0 * t)

    pre = CausalEEGPreprocessor(DSPConfig(use_eog_regression=False))
    filt, _, _ = pre.process_chunk(sig)

    # Measure steady-state segment (last 2s)
    tail = filt[IDX_C3, 480:]
    rms_out = float(np.sqrt(np.mean(tail ** 2)))
    # 20 uV peak 10 Hz sine has ~14.1 uV RMS; 120 uV 60 Hz hum (~84.8 uV RMS) must be gone
    assert 11.0 < rms_out < 17.5


def test_jaw_emg_artifact_gate_and_audio_echo_guard() -> None:
    """High-frequency T7/T8 EMG triggers JAW_EMG veto unless suppressed by AUDIO_ACTIVE guard."""
    sfreq = 160.0
    t = np.arange(160) / sfreq
    clean = np.random.default_rng(1).normal(0.0, 5.0, size=(len(CAP_CHANNELS), 160))
    emg_burst = clean.copy()
    # 55 Hz temporalis burst at T7/T8
    emg_burst[IDX_T7] += 45.0 * np.sin(2 * np.pi * 55.0 * t)
    emg_burst[IDX_T8] += 45.0 * np.sin(2 * np.pi * 55.0 * t)

    pre = CausalEEGPreprocessor(DSPConfig())
    _, _, tel_clean = pre.process_chunk(clean)
    assert not tel_clean.artifact_detected

    _, _, tel_emg = pre.process_chunk(emg_burst, audio_active=False)
    assert tel_emg.artifact_detected
    assert tel_emg.artifact_reason == "JAW_EMG"

    # With bone-conduction audio_active=True, T7/T8 transducer vibration shouldn't false-trip JAW_EMG
    pre.reset()
    _, _, tel_audio = pre.process_chunk(emg_burst, audio_active=True)
    assert tel_audio.audio_guard_active
    assert not tel_audio.artifact_detected


def test_motion_pop_triggers_artifact_hold() -> None:
    sig = np.random.default_rng(2).normal(0.0, 4.0, size=(len(CAP_CHANNELS), 160))
    sig[IDX_FP1, 80:100] += 350.0  # Cap bump / huge motion transient
    pre = CausalEEGPreprocessor(DSPConfig())
    _, _, tel = pre.process_chunk(sig)
    assert tel.artifact_detected
    assert tel.artifact_reason == "MOTION_POP"


def test_shared_scaling_preserves_lateral_asymmetry() -> None:
    """Shared cross-channel scaling must preserve C3 vs C4 power differences."""
    sfreq = 160.0
    t = np.arange(320) / sfreq
    sig = np.zeros((len(CAP_CHANNELS), 320))
    sig[IDX_C3] = 25.0 * np.sin(2.0 * np.pi * 10.0 * t)
    sig[IDX_C4] = 5.0 * np.sin(2.0 * np.pi * 10.0 * t)

    pre = CausalEEGPreprocessor(DSPConfig(use_eog_regression=False, shared_channel_scale=True))
    _, norm, _ = pre.process_chunk(sig)
    ratio = float(np.std(norm[IDX_C3, 160:]) / max(np.std(norm[IDX_C4, 160:]), 1e-6))
    assert ratio > 3.5


def test_intentional_double_blink_gesture_trigger() -> None:
    """Two bilateral Fp1/Fp2 blink peaks ~300 ms apart must emit DOUBLE_BLINK."""
    sfreq = 160.0
    t = np.arange(200) / sfreq
    sig = np.random.default_rng(5).normal(0.0, 2.0, size=(len(CAP_CHANNELS), 200))
    # Two clean ~110 uV blink pulses at t=0.25s and t=0.55s (gap = 300 ms)
    b1 = 115.0 * np.exp(-((t - 0.25) ** 2) / (2.0 * 0.03 ** 2))
    b2 = 115.0 * np.exp(-((t - 0.55) ** 2) / (2.0 * 0.03 ** 2))
    sig[IDX_FP1] += b1 + b2
    sig[1] += b1 + b2  # IDX_FP2

    pre = CausalEEGPreprocessor(DSPConfig(enable_gesture_triggers=True))
    triggers = []
    for i in range(0, 200, 4):
        _, _, tel = pre.process_chunk(sig[:, i : i + 4])
        if tel.gesture_trigger:
            triggers.append(tel.gesture_trigger)
    assert "DOUBLE_BLINK" in triggers


def test_jaw_tap_vs_sustained_emg() -> None:
    """Crisp 160ms T7/T8 burst triggers JAW_TAP; 700ms clench triggers JAW_EMG veto without tap."""
    sfreq = 160.0
    t = np.arange(220) / sfreq
    rng = np.random.default_rng(9)

    # Crisp 160 ms tap (samples 20..46)
    sig_tap = rng.normal(0.0, 2.0, size=(len(CAP_CHANNELS), 220))
    burst = 34.0 * np.sin(2.0 * np.pi * 55.0 * t[:26]) + rng.normal(0.0, 14.0, size=26)
    sig_tap[IDX_T7, 20:46] += burst
    sig_tap[IDX_T8, 20:46] += burst

    pre = CausalEEGPreprocessor(DSPConfig(enable_gesture_triggers=True))
    taps = []
    for i in range(0, 220, 4):
        _, _, tel = pre.process_chunk(sig_tap[:, i : i + 4])
        if tel.gesture_trigger:
            taps.append(tel.gesture_trigger)
    assert "JAW_TAP" in taps

    # Sustained 750 ms clench (samples 20..140) -> JAW_EMG veto, NO JAW_TAP
    sig_long = rng.normal(0.0, 2.0, size=(len(CAP_CHANNELS), 220))
    long_burst = 36.0 * np.sin(2.0 * np.pi * 55.0 * t[:120]) + rng.normal(0.0, 14.0, size=120)
    sig_long[IDX_T7, 20:140] += long_burst
    sig_long[IDX_T8, 20:140] += long_burst

    pre.reset()
    long_taps = []
    long_vetoes = []
    for i in range(0, 220, 4):
        _, _, tel = pre.process_chunk(sig_long[:, i : i + 4])
        if tel.gesture_trigger:
            long_taps.append(tel.gesture_trigger)
        if tel.artifact_detected:
            long_vetoes.append(tel.artifact_reason)
    assert "JAW_EMG" in long_vetoes
    assert "JAW_TAP" not in long_taps
