"""Closed-loop real-time neural decoding, 3D avatar physics, and two-tier audio feedback."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
import time
from typing import Any, Dict, Optional

import numpy as np

from neuro_bridge.config import (
    CAP_CHANNELS,
    DSPConfig,
    HOP_SAMPLES,
    INTENT_CLASSES,
    STATE_ARTIFACT_HOLD,
    STATE_REST,
    TARGET_SFREQ,
    WINDOW_SAMPLES,
)
from neuro_bridge.dataset import generate_synthetic_mi_trials, slice_trials_to_windows
from neuro_bridge.dsp import CausalEEGPreprocessor
from neuro_bridge.models.eegnet import EEGNetClassifier, EEGNetConfig, OnnxEEGNetRunner
from neuro_bridge.models.fbcsp import FBCSPDecoder
from neuro_bridge.models.riemannian import RiemannianDecoder
from neuro_bridge.models.smoothing import IntentStateMachine
from neuro_bridge.stream.calibration import LiveCalibrationManager
from neuro_bridge.stream.hardware import LSLStreamSource, UDPStreamSource
from neuro_bridge.stream.sources import (
    ArtifactConfig,
    ArtifactInjector,
    EEGSource,
    PhysioNetReplaySource,
    SyntheticStreamSource,
)


@dataclass
class AvatarPose:
    x: float = 0.0
    z: float = 0.0
    yaw_rad: float = 0.0
    speed: float = 0.0


class AudioFeedbackCoordinator:
    """Two-tier closed-loop feedback coordinator.

    - Tier 1 (<15ms): Spatialized bone-conduction earcon trigger on state transitions.
    - Tier 2 (Event-triggered): Cooldown-debounced AI voice coaching prompt + echo guard.
    """

    def __init__(self, tier2_cooldown_sec: float = 10.0, low_focus_hold_sec: float = 3.5) -> None:
        self.tier2_cooldown_sec = tier2_cooldown_sec
        self.low_focus_hold_sec = low_focus_hold_sec
        self._last_tier2_ts = 0.0
        self._low_focus_since: Optional[float] = None
        self._audio_active_until = 0.0
        self._client_audio_active = False

    def set_client_audio_active(self, active: bool) -> None:
        self._client_audio_active = active

    @property
    def is_audio_active(self) -> bool:
        return self._client_audio_active or (time.monotonic() < self._audio_active_until)

    def trigger_manual_copilot(self, state: str, focus_score: float) -> Dict[str, Any]:
        now = time.monotonic()
        self._last_tier2_ts = now
        self._audio_active_until = now + 3.2
        text = self._compose_message(state, focus_score, manual=True)
        return {"text": text, "reason": "MANUAL_COPILOT", "duration_sec": 3.2}

    def evaluate(
        self,
        state: str,
        state_changed: bool,
        focus_score: float,
    ) -> TupleEventResult:
        now = time.monotonic()
        tier1_cue: Optional[Dict[str, Any]] = None
        tier2_voice: Optional[Dict[str, Any]] = None

        if state_changed:
            pan_map = {"LEFT": -0.9, "RIGHT": 0.9, "FORWARD": 0.0, STATE_REST: 0.0, STATE_ARTIFACT_HOLD: 0.0}
            freq_map = {"LEFT": 520.0, "RIGHT": 660.0, "FORWARD": 780.0, STATE_REST: 330.0, STATE_ARTIFACT_HOLD: 210.0}
            tier1_cue = {
                "cue": state,
                "pan": pan_map.get(state, 0.0),
                "freq_hz": freq_map.get(state, 440.0),
            }

        # Track sustained low focus for Tier-2 conversational intervention
        if focus_score < 0.36 and state != STATE_ARTIFACT_HOLD:
            if self._low_focus_since is None:
                self._low_focus_since = now
            elif (now - self._low_focus_since) >= self.low_focus_hold_sec and (now - self._last_tier2_ts) >= self.tier2_cooldown_sec:
                self._last_tier2_ts = now
                self._low_focus_since = None
                self._audio_active_until = now + 3.5
                tier2_voice = {
                    "text": self._compose_message(state, focus_score, manual=False),
                    "reason": "LOW_FOCUS_RECOVERY",
                    "duration_sec": 3.5,
                }
        else:
            self._low_focus_since = None

        return TupleEventResult(tier1_cue=tier1_cue, tier2_voice=tier2_voice)

    @staticmethod
    def _compose_message(state: str, focus_score: float, manual: bool) -> str:
        pct = int(round(focus_score * 100))
        if state == STATE_ARTIFACT_HOLD:
            return "Motion or jaw tension detected. Relax your face and hold steady."
        if not manual and focus_score < 0.36:
            return f"Focus dipped to {pct} percent. Slow breath in, relax jaw, re-lock target."
        if state in INTENT_CLASSES:
            return f"{state.lower()} motor rhythm locked at {pct} percent focus."
        return f"Cap steady at {pct} percent focus. Ready for left, right, or forward intent."


@dataclass
class TupleEventResult:
    tier1_cue: Optional[Dict[str, Any]]
    tier2_voice: Optional[Dict[str, Any]]


class NeuroBridgeEngine:
    """Orchestrates live source -> causal DSP -> <15ms decoder -> 3D pose & audio cues."""

    def __init__(
        self,
        artifact_dir: Path = Path("artifacts"),
        decoder_mode: str = "ensemble",
        prefer_physionet: bool = False,
        subject_id: int = 4,
    ) -> None:
        self.artifact_dir = artifact_dir
        self.decoder_mode = decoder_mode
        self.dsp = CausalEEGPreprocessor(DSPConfig())
        self.injector = ArtifactInjector(TARGET_SFREQ)
        self.artifact_cfg = ArtifactConfig()
        self.fsm = IntentStateMachine(ema_alpha=0.22, enter_threshold=0.62, exit_threshold=0.50, dwell_hops=5)
        self.audio = AudioFeedbackCoordinator()
        self.calibration = LiveCalibrationManager(sfreq=TARGET_SFREQ, trials_per_class=3, trial_sec=2.0)
        self.pose = AvatarPose()
        self._targets = [
            {"id": 1, "x": 0.0, "z": -5.5, "confirmed": False},
            {"id": 2, "x": -5.5, "z": -8.0, "confirmed": False},
            {"id": 3, "x": 5.5, "z": -8.0, "confirmed": False},
        ]
        self._confirmed_count = 0
        self._last_confirm_event: Optional[str] = None

        self._ring_norm = np.random.default_rng(0).normal(0.0, 1e-3, size=(len(CAP_CHANNELS), WINDOW_SAMPLES)).astype(np.float32)
        self._source_mode = "physionet" if prefer_physionet else "synthetic"
        self._onnx_runner, self._riemann, self._fbcsp = self._load_or_init_models(
            artifact_dir, mode=self._source_mode, subject_id=subject_id
        )
        # Warm up BLAS/ORT arenas on non-singular dummy data so the first live frame stays <15ms
        dummy_win = np.random.default_rng(1).normal(0.0, 1.0, size=(len(CAP_CHANNELS), WINDOW_SAMPLES)).astype(np.float32)
        self._onnx_runner.predict_single(dummy_win)
        self._riemann.predict_single(dummy_win)
        self._fbcsp.predict_single(dummy_win)
        self.source: EEGSource = self._build_source(prefer_physionet=prefer_physionet, subject_id=subject_id)
        self._hop_count = 0

    def _load_or_init_models(self, artifact_dir: Path, mode: str = "synthetic", subject_id: int = 4):
        if mode == "synthetic":
            model_dir = artifact_dir / "synthetic"
            onnx_path = model_dir / "eegnet_synthetic.onnx"
            riem_path = model_dir / "riemann_synthetic.joblib"
            fbcsp_path = model_dir / "fbcsp_synthetic.joblib"
            if not onnx_path.exists() or not riem_path.exists() or not fbcsp_path.exists():
                trials = generate_synthetic_mi_trials(subjects=(1, 2), trials_per_class=10)
                X, y, _ = slice_trials_to_windows(trials, stride_samples=16)
                riem = RiemannianDecoder().fit(X, y)
                riem.save(riem_path)
                fbcsp = FBCSPDecoder().fit(X, y)
                fbcsp.save(fbcsp_path)
                net = EEGNetClassifier(EEGNetConfig()).fit(X, y, epochs=12)
                net.export_onnx(onnx_path)
            else:
                riem = RiemannianDecoder.load(riem_path)
                fbcsp = FBCSPDecoder.load(fbcsp_path)
            return OnnxEEGNetRunner(onnx_path), riem, fbcsp

        subj_tag = f"s{subject_id:03d}"
        subj_onnx = artifact_dir / f"eegnet_{subj_tag}.onnx"
        subj_fbcsp = artifact_dir / f"fbcsp_{subj_tag}.joblib"

        onnx_path = subj_onnx if subj_onnx.exists() else (artifact_dir / "eegnet_calibrated.onnx")
        riem_path = artifact_dir / "riemann_calibrated.joblib"
        fbcsp_path = subj_fbcsp if subj_fbcsp.exists() else (artifact_dir / "fbcsp_calibrated.joblib")

        if not onnx_path.exists() or not riem_path.exists() or not fbcsp_path.exists():
            trials = generate_synthetic_mi_trials(subjects=(1, 2), trials_per_class=8)
            X, y, _ = slice_trials_to_windows(trials, stride_samples=20)
            riem = RiemannianDecoder().fit(X, y)
            riem.save(riem_path)
            fbcsp = FBCSPDecoder().fit(X, y)
            fbcsp.save(fbcsp_path)
            net = EEGNetClassifier(EEGNetConfig()).fit(X, y, epochs=10)
            net.export_onnx(onnx_path)
        else:
            riem = RiemannianDecoder.load(riem_path)
            fbcsp = FBCSPDecoder.load(fbcsp_path)

        return OnnxEEGNetRunner(onnx_path), riem, fbcsp

    def _build_source(self, prefer_physionet: bool, subject_id: int) -> EEGSource:
        if prefer_physionet:
            try:
                return PhysioNetReplaySource(subject_id=subject_id)
            except Exception:
                self._source_mode = "synthetic"
                self._onnx_runner, self._riemann, self._fbcsp = self._load_or_init_models(
                    self.artifact_dir, mode="synthetic", subject_id=subject_id
                )
        return SyntheticStreamSource()

    def switch_source(self, mode: str, subject_id: int = 4, udp_port: int = 9000) -> str:
        if hasattr(self.source, "close"):
            self.source.close()  # type: ignore[attr-defined]
        self.dsp.reset()
        self.fsm.reset()
        self.calibration.reset()
        self._ring_norm = np.random.default_rng(0).normal(0.0, 1e-3, size=(len(CAP_CHANNELS), WINDOW_SAMPLES)).astype(np.float32)
        if mode == "physionet":
            self._source_mode = "physionet"
            self._onnx_runner, self._riemann, self._fbcsp = self._load_or_init_models(
                self.artifact_dir, mode="physionet", subject_id=subject_id
            )
            self.source = PhysioNetReplaySource(subject_id=subject_id)
        elif mode == "udp":
            self._source_mode = "hardware"
            self.source = UDPStreamSource(port=udp_port)
        elif mode == "lsl":
            self._source_mode = "hardware"
            self.source = LSLStreamSource()
        else:
            self._source_mode = "synthetic"
            self._onnx_runner, self._riemann, self._fbcsp = self._load_or_init_models(
                self.artifact_dir, mode="synthetic", subject_id=subject_id
            )
            self.source = SyntheticStreamSource()
        return self.source.source_name

    def start_calibration(self, trials_per_class: int = 3) -> Dict[str, Any]:
        st = self.calibration.start(trials_per_class=trials_per_class)
        return asdict(st)

    def step(self, n_samples: int = HOP_SAMPLES) -> Dict[str, Any]:
        """Advance simulation by ``n_samples`` and return one real-time telemetry frame."""
        # During guided calibration on replay/synthetic sources, align stream cue to match prompt
        if self.calibration.is_active:
            cal_cue = self.calibration.status().current_cue
            if cal_cue and hasattr(self.source, "set_forced_intent"):
                if getattr(self.source, "_locked_label", None) != cal_cue and getattr(self.source, "_forced_state", None) != cal_cue:
                    self.source.set_forced_intent(cal_cue)  # type: ignore[attr-defined]

        raw_uv, gt_label = self.source.read_chunk(n_samples)
        noisy_uv = self.injector.apply(raw_uv, self.artifact_cfg)
        audio_active = self.audio.is_audio_active

        t0 = time.perf_counter_ns()
        filtered_uv, norm, tel = self.dsp.process_chunk(noisy_uv, audio_active=audio_active)

        if self.calibration.is_active:
            finished = self.calibration.feed_norm_chunk(norm, tel.artifact_detected)
            if finished:
                self._onnx_runner, self._fbcsp, _ = self.calibration.fit_custom_models(
                    self.artifact_dir / "custom",
                    epochs=18,
                    base_weights_path=self.artifact_dir / "eegnet_pretrained_base.pt",
                )
                if hasattr(self.source, "set_forced_intent"):
                    self.source.set_forced_intent(None)  # type: ignore[attr-defined]
                self.fsm.reset()

        self._ring_norm[:, :-n_samples] = self._ring_norm[:, n_samples:]
        self._ring_norm[:, -n_samples:] = norm

        if self.decoder_mode == "riemannian":
            probs = self._riemann.predict_single(self._ring_norm)
        elif self.decoder_mode == "fbcsp":
            probs = self._fbcsp.predict_single(self._ring_norm)
        elif self.decoder_mode == "ensemble":
            probs = 0.5 * self._fbcsp.predict_single(self._ring_norm) + 0.5 * self._onnx_runner.predict_single(self._ring_norm)
        else:
            probs = self._onnx_runner.predict_single(self._ring_norm)

        decision = self.fsm.update(probs, tel.artifact_detected)
        decode_ms = (time.perf_counter_ns() - t0) / 1e6

        # Update 3D rover physics
        dt = n_samples / self.source.sfreq
        self._update_pose(decision.state, dt)

        # Evaluate Tier-1 (<15ms) and Tier-2 (voice) feedback events + Layer 1 3D target interaction
        audio_events = self.audio.evaluate(decision.state, decision.state_changed, tel.focus_score)
        confirmed_target_id: Optional[int] = None
        if tel.gesture_trigger in ("DOUBLE_BLINK", "JAW_TAP"):
            audio_events.tier1_cue = {"cue": f"CONFIRM_{tel.gesture_trigger}", "pan": 0.0, "freq_hz": 980.0}
            confirmed_target_id = self._confirm_nearest_target(tel.gesture_trigger)
        self._hop_count += 1

        return {
            "hop": self._hop_count,
            "sfreq": self.source.sfreq,
            "source": self.source.source_name,
            "decoder": self.decoder_mode,
            "ground_truth": gt_label,
            "channels": list(CAP_CHANNELS),
            "samples_uv": np.round(filtered_uv, 2).tolist(),
            "latency_ms": round(decode_ms, 3),
            "intent": {
                "state": decision.state,
                "raw_top_class": decision.raw_top_class,
                "confidence": decision.confidence,
                "probabilities": decision.probabilities,
                "state_changed": decision.state_changed,
                "artifact_vetoed": decision.artifact_vetoed,
                "gesture_trigger": tel.gesture_trigger,
            },
            "dsp": {
                "artifact_detected": tel.artifact_detected,
                "artifact_reason": tel.artifact_reason,
                "gesture_trigger": tel.gesture_trigger,
                "emg_rms_uv": tel.emg_rms_uv,
                "motion_ptp_uv": tel.motion_ptp_uv,
                "audio_guard_active": tel.audio_guard_active,
                "focus_score": tel.focus_score,
                "cognitive_load": tel.cognitive_load,
                "band_powers": tel.band_powers,
            },
            "pose": asdict(self.pose),
            "world": {
                "targets": self._targets,
                "confirmed_count": self._confirmed_count,
                "confirmed_target_id": confirmed_target_id,
                "last_confirm_event": self._last_confirm_event,
            },
            "audio": {
                "tier1_cue": audio_events.tier1_cue,
                "tier2_voice": audio_events.tier2_voice,
            },
            "calibration": asdict(self.calibration.status()),
            "artifacts_enabled": asdict(self.artifact_cfg),
        }

    def _confirm_nearest_target(self, trigger_name: str) -> Optional[int]:
        """Confirm nearest 3D target beacon on Layer 1 DOUBLE_BLINK or JAW_TAP."""
        best_target = None
        best_dist = 999.0
        for tgt in self._targets:
            d = math.hypot(tgt["x"] - self.pose.x, tgt["z"] - self.pose.z)
            if d < best_dist:
                best_dist = d
                best_target = tgt
        if best_target is not None:
            self._confirmed_count += 1
            self._last_confirm_event = trigger_name
            tid = best_target["id"]
            # Respawn target ahead of the rover along (-sin(yaw), -cos(yaw))
            angle = self.pose.yaw_rad + (0.6 if tid % 2 == 0 else -0.6)
            best_target["x"] = round(max(-14.0, min(14.0, self.pose.x - math.sin(angle) * 6.5)), 2)
            best_target["z"] = round(max(-14.0, min(14.0, self.pose.z - math.cos(angle) * 6.5)), 2)
            return tid
        return None

    def _update_pose(self, state: str, dt: float) -> None:
        turn_rate = 1.35  # rad/s
        target_speed = 0.0
        if state == "LEFT":
            self.pose.yaw_rad += turn_rate * dt
            target_speed = 1.8
        elif state == "RIGHT":
            self.pose.yaw_rad -= turn_rate * dt
            target_speed = 1.8
        elif state == "FORWARD":
            target_speed = 2.6

        # Smooth inertia & wrap within [-18, 18] arena; heading 0 points along -Z (into screen)
        self.pose.speed = 0.85 * self.pose.speed + 0.15 * target_speed
        self.pose.x -= math.sin(self.pose.yaw_rad) * self.pose.speed * dt
        self.pose.z -= math.cos(self.pose.yaw_rad) * self.pose.speed * dt
        self.pose.x = max(-18.0, min(18.0, self.pose.x))
        self.pose.z = max(-18.0, min(18.0, self.pose.z))
