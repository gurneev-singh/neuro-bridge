"""Unit tests for Riemannian & EEGNet ONNX models, hysteresis FSM, and <15ms latency."""

from pathlib import Path
import numpy as np

from neuro_bridge.benchmark import benchmark_streaming_latency
from neuro_bridge.config import LATENCY_BUDGET_MS, STATE_ARTIFACT_HOLD, STATE_REST
from neuro_bridge.dataset import generate_synthetic_mi_trials, slice_trials_to_windows, split_trials_chronological
from neuro_bridge.models.eegnet import EEGNetClassifier, EEGNetConfig, OnnxEEGNetRunner
from neuro_bridge.models.fbcsp import FBCSPDecoder
from neuro_bridge.models.riemannian import RiemannianDecoder
from neuro_bridge.models.smoothing import IntentStateMachine


def test_models_accuracy_onnx_export_and_latency(tmp_path: Path) -> None:
    trials = generate_synthetic_mi_trials(subjects=(1, 2), trials_per_class=10)
    tr, te = split_trials_chronological(trials, test_fraction=0.25)
    X_tr, y_tr, _ = slice_trials_to_windows(tr, stride_samples=16)
    X_te, y_te, _ = slice_trials_to_windows(te, stride_samples=16)

    fbcsp = FBCSPDecoder().fit(X_tr, y_tr)
    fb_acc = float(np.mean(np.argmax(fbcsp.predict_proba(X_te), axis=1) == y_te))
    assert fb_acc > 0.80

    riemann = RiemannianDecoder().fit(X_tr, y_tr)
    riem_acc = float(np.mean(np.argmax(riemann.predict_proba(X_te), axis=1) == y_te))
    assert riem_acc > 0.75

    eegnet = EEGNetClassifier(EEGNetConfig()).fit(X_tr, y_tr, epochs=12)
    onnx_path = eegnet.export_onnx(tmp_path / "eegnet.onnx")
    runner = OnnxEEGNetRunner(onnx_path)
    onnx_probs = runner.predict_proba(X_te)
    assert onnx_probs.shape == (len(X_te), 3)
    np.testing.assert_allclose(onnx_probs.sum(axis=1), 1.0, atol=1e-4)

    latency = benchmark_streaming_latency(
        onnx_path=onnx_path,
        riemann_model=riemann,
        fbcsp_model=fbcsp,
        n_hops=250,
    )
    assert latency["eegnet_onnx_e2e"]["p99_ms"] < LATENCY_BUDGET_MS
    assert latency["riemannian_e2e"]["p99_ms"] < LATENCY_BUDGET_MS
    assert latency["fbcsp_e2e"]["p99_ms"] < LATENCY_BUDGET_MS


def test_eegnet_transfer_save_load_and_fine_tune(tmp_path: Path) -> None:
    trials = generate_synthetic_mi_trials(subjects=(1, 2, 3), trials_per_class=6)
    pre_tr = [t for t in trials if t.subject_id in (1, 2)]
    tgt_tr = [t for t in trials if t.subject_id == 3]
    X_pre, y_pre, _ = slice_trials_to_windows(pre_tr, stride_samples=20)
    X_tgt, y_tgt, _ = slice_trials_to_windows(tgt_tr, stride_samples=20)

    base = EEGNetClassifier(EEGNetConfig()).fit(X_pre, y_pre, epochs=8)
    w_path = base.save_weights(tmp_path / "base.pt")
    assert w_path.exists()

    ft = EEGNetClassifier(EEGNetConfig()).load_weights(w_path).fine_tune(X_tgt[:30], y_tgt[:30], epochs=6)
    probs = ft.predict_proba(X_tgt[30:])
    assert probs.shape[1] == 3
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-4)


def test_intent_state_machine_hysteresis_and_artifact_veto() -> None:
    fsm = IntentStateMachine(ema_alpha=0.5, enter_threshold=0.60, exit_threshold=0.40, dwell_hops=3)

    # Single noisy spike should NOT flip state from REST
    dec1 = fsm.update(np.array([0.85, 0.10, 0.05]), artifact_detected=False)
    assert dec1.state == STATE_REST

    # Sustained LEFT intent crosses dwell_hops=3
    for _ in range(4):
        dec = fsm.update(np.array([0.90, 0.05, 0.05]), artifact_detected=False)
    assert dec.state == "LEFT"

    # Immediate veto on artifact
    dec_art = fsm.update(np.array([0.95, 0.03, 0.02]), artifact_detected=True)
    assert dec_art.state == STATE_ARTIFACT_HOLD
    assert dec_art.artifact_vetoed
