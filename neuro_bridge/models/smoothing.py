"""Causal EMA probability smoothing, hysteresis state machine, and artifact veto."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

from neuro_bridge.config import INTENT_CLASSES, STATE_ARTIFACT_HOLD, STATE_REST


@dataclass
class IntentDecision:
    """Smoothed, safety-gated command emitted by the streaming decoder."""

    state: str  # LEFT | RIGHT | FORWARD | REST | ARTIFACT_HOLD
    raw_top_class: str
    confidence: float
    probabilities: Dict[str, float]
    state_changed: bool
    artifact_vetoed: bool


class IntentStateMachine:
    """Converts noisy frame-level probabilities into stable, debounce-locked intents.

    Combines:
    1. Safety veto: immediate ``ARTIFACT_HOLD`` when EMG/motion gate trips.
    2. Causal EMA probability smoothing across hops.
    3. Confidence threshold + dwell-time hysteresis to avoid jitter/misfires.
    """

    def __init__(
        self,
        ema_alpha: float = 0.20,
        enter_threshold: float = 0.56,
        exit_threshold: float = 0.42,
        dwell_hops: int = 8,
    ) -> None:
        self.ema_alpha = ema_alpha
        self.enter_threshold = enter_threshold
        self.exit_threshold = exit_threshold
        self.dwell_hops = max(1, dwell_hops)
        self.reset()

    def reset(self) -> None:
        n = len(INTENT_CLASSES)
        self._ema_probs = np.full(n, 1.0 / n, dtype=np.float64)
        self._active_state = STATE_REST
        self._candidate_state: Optional[str] = None
        self._candidate_count = 0

    def update(self, probs: np.ndarray, artifact_detected: bool) -> IntentDecision:
        p = np.asarray(probs, dtype=np.float64)
        if p.shape != (len(INTENT_CLASSES),):
            raise ValueError(f"Expected probs shape {(len(INTENT_CLASSES),)}, got {p.shape}")

        prev_state = self._active_state

        if artifact_detected:
            # Decay confidence gently toward uniform and lock output to ARTIFACT_HOLD
            uniform = np.full_like(self._ema_probs, 1.0 / len(INTENT_CLASSES))
            self._ema_probs = 0.85 * self._ema_probs + 0.15 * uniform
            self._active_state = STATE_ARTIFACT_HOLD
            self._candidate_state = None
            self._candidate_count = 0
            top_idx = int(np.argmax(self._ema_probs))
            return IntentDecision(
                state=STATE_ARTIFACT_HOLD,
                raw_top_class=INTENT_CLASSES[top_idx],
                confidence=float(self._ema_probs[top_idx]),
                probabilities={cls: round(float(self._ema_probs[i]), 4) for i, cls in enumerate(INTENT_CLASSES)},
                state_changed=(prev_state != STATE_ARTIFACT_HOLD),
                artifact_vetoed=True,
            )

        # Causal EMA update
        self._ema_probs = (1.0 - self.ema_alpha) * self._ema_probs + self.ema_alpha * p
        top_idx = int(np.argmax(self._ema_probs))
        top_class = INTENT_CLASSES[top_idx]
        top_conf = float(self._ema_probs[top_idx])

        # Determine target state with hysteresis
        if self._active_state in INTENT_CLASSES:
            active_idx = INTENT_CLASSES.index(self._active_state)
            active_conf = float(self._ema_probs[active_idx])
            if top_class != self._active_state and top_conf >= self.enter_threshold:
                target = top_class
            elif active_conf < self.exit_threshold:
                target = STATE_REST
            else:
                target = self._active_state
        else:
            target = top_class if top_conf >= self.enter_threshold else STATE_REST

        if target == self._active_state:
            self._candidate_state = None
            self._candidate_count = 0
        else:
            if self._candidate_state == target:
                self._candidate_count += 1
            else:
                self._candidate_state = target
                self._candidate_count = 1
            if self._candidate_count >= self.dwell_hops:
                self._active_state = target
                self._candidate_state = None
                self._candidate_count = 0

        return IntentDecision(
            state=self._active_state,
            raw_top_class=top_class,
            confidence=round(top_conf, 4),
            probabilities={cls: round(float(self._ema_probs[i]), 4) for i, cls in enumerate(INTENT_CLASSES)},
            state_changed=(prev_state != self._active_state),
            artifact_vetoed=False,
        )
