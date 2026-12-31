"""Milestone 1 CLI & benchmark: leak-free 8-channel accuracy + <15ms streaming latency."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix

from neuro_bridge.config import CAP_CHANNELS, DSPConfig, HOP_SAMPLES, INTENT_CLASSES, LATENCY_BUDGET_MS, WINDOW_SAMPLES
from neuro_bridge.dataset import (
    TrialRecord,
    generate_synthetic_mi_trials,
    load_physionet_trials,
    slice_trials_with_meta,
    split_trials_by_subject,
    split_trials_chronological,
)
from neuro_bridge.dsp import CausalEEGPreprocessor
from neuro_bridge.models.eegnet import EEGNetClassifier, EEGNetConfig, OnnxEEGNetRunner
from neuro_bridge.models.fbcsp import FBCSPDecoder, OnlineEuclideanAligner, apply_euclidean_alignment_train
from neuro_bridge.models.riemannian import RiemannianDecoder
from neuro_bridge.models.smoothing import IntentStateMachine


def _trial_level_scores(probs: np.ndarray, y_win: np.ndarray, trial_ids: np.ndarray, labels: Sequence[int]) -> Dict[str, object]:
    """Aggregate window probabilities per trial and compute confidence-gated precision."""
    y_true_tr: List[int] = []
    y_pred_tr: List[int] = []
    y_conf_tr: List[float] = []
    for tid in np.unique(trial_ids):
        mask = trial_ids == tid
        mean_prob = np.mean(probs[mask], axis=0)
        y_true_tr.append(int(y_win[mask][0]))
        y_pred_tr.append(int(np.argmax(mean_prob)))
        y_conf_tr.append(float(np.max(mean_prob)))

    yt_arr = np.asarray(y_true_tr)
    yp_arr = np.asarray(y_pred_tr)
    conf_arr = np.asarray(y_conf_tr)
    hi_mask = conf_arr >= 0.60
    gated_acc = round(float(accuracy_score(yt_arr[hi_mask], yp_arr[hi_mask])), 4) if np.any(hi_mask) else None

    return {
        "trial_accuracy": round(float(accuracy_score(y_true_tr, y_pred_tr)), 4),
        "trial_balanced_accuracy": round(float(balanced_accuracy_score(y_true_tr, y_pred_tr)), 4),
        "gated_trial_accuracy_conf60": gated_acc,
        "gated_coverage_conf60": round(float(np.mean(hi_mask)), 4),
        "confusion_matrix": confusion_matrix(y_true_tr, y_pred_tr, labels=list(labels)).tolist(),
    }


def _apply_causal_ea_by_subject(X: np.ndarray, sids: np.ndarray) -> np.ndarray:
    """Apply strictly causal OnlineEuclideanAligner independently per subject."""
    out = np.empty_like(X, dtype=np.float32)
    for s in np.unique(sids):
        aligner = OnlineEuclideanAligner()
        idx = np.where(sids == s)[0]
        for i in idx:
            out[i] = aligner.transform_window(X[i], update=True)
    return out


def benchmark_streaming_latency(
    onnx_path: Path,
    riemann_model: RiemannianDecoder,
    fbcsp_model: FBCSPDecoder | None = None,
    n_hops: int = 1000,
) -> Dict[str, Dict[str, float]]:
    """Measure end-to-end per-hop streaming latency (DSP + RingBuffer + EA + Model + Smoothing)."""
    rng = np.random.default_rng(7)
    pre = CausalEEGPreprocessor(DSPConfig())
    onnx_runner = OnnxEEGNetRunner(onnx_path)
    aligner = OnlineEuclideanAligner()
    fsm = IntentStateMachine()
    ring = np.zeros((len(CAP_CHANNELS), WINDOW_SAMPLES), dtype=np.float32)

    for _ in range(50):
        hop = rng.normal(0.0, 12.0, size=(len(CAP_CHANNELS), HOP_SAMPLES)).astype(np.float32)
        _, norm, tel = pre.process_chunk(hop)
        ring[:, :-HOP_SAMPLES] = ring[:, HOP_SAMPLES:]
        ring[:, -HOP_SAMPLES:] = norm
        aligned = aligner.transform_window(ring, update=True)
        fsm.update(onnx_runner.predict_single(aligned), tel.artifact_detected)
        riemann_model.predict_single(aligned)
        if fbcsp_model is not None:
            fbcsp_model.predict_single(aligned)

    timings: Dict[str, List[float]] = {"eegnet_onnx_e2e": [], "riemannian_e2e": []}
    if fbcsp_model is not None:
        timings["fbcsp_e2e"] = []

    pre.reset()
    fsm.reset()
    aligner.reset()
    for _ in range(n_hops):
        hop = rng.normal(0.0, 12.0, size=(len(CAP_CHANNELS), HOP_SAMPLES)).astype(np.float32)

        t0 = time.perf_counter_ns()
        _, norm, tel = pre.process_chunk(hop)
        ring[:, :-HOP_SAMPLES] = ring[:, HOP_SAMPLES:]
        ring[:, -HOP_SAMPLES:] = norm
        aligned = aligner.transform_window(ring, update=not tel.artifact_detected)
        probs_onnx = onnx_runner.predict_single(aligned)
        fsm.update(probs_onnx, tel.artifact_detected)
        timings["eegnet_onnx_e2e"].append((time.perf_counter_ns() - t0) / 1e6)

        t1 = time.perf_counter_ns()
        _, norm2, tel2 = pre.process_chunk(hop)
        aligned2 = aligner.transform_window(ring, update=False)
        probs_riem = riemann_model.predict_single(aligned2)
        fsm.update(probs_riem, tel2.artifact_detected)
        timings["riemannian_e2e"].append((time.perf_counter_ns() - t1) / 1e6)

        if fbcsp_model is not None:
            t2 = time.perf_counter_ns()
            _, norm3, tel3 = pre.process_chunk(hop)
            aligned3 = aligner.transform_window(ring, update=False)
            probs_fb = fbcsp_model.predict_single(aligned3)
            fsm.update(probs_fb, tel3.artifact_detected)
            timings["fbcsp_e2e"].append((time.perf_counter_ns() - t2) / 1e6)

    def summarize(samples: List[float]) -> Dict[str, float]:
        arr = np.asarray(samples, dtype=np.float64)
        return {
            "mean_ms": round(float(np.mean(arr)), 3),
            "p50_ms": round(float(np.percentile(arr, 50)), 3),
            "p95_ms": round(float(np.percentile(arr, 95)), 3),
            "p99_ms": round(float(np.percentile(arr, 99)), 3),
            "max_ms": round(float(np.max(arr)), 3),
            "under_15ms_p99": bool(np.percentile(arr, 99) < LATENCY_BUDGET_MS),
        }

    return {k: summarize(v) for k, v in timings.items()}


def _evaluate_split(
    X_train: np.ndarray,
    y_train: np.ndarray,
    sids_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    tids_test: np.ndarray,
    sids_test: np.ndarray,
    artifact_dir: Path,
    tag: str,
    epochs: int,
    labels: Sequence[int] = (0, 1, 2),
) -> Dict[str, object]:
    # Apply Euclidean Alignment strictly from training data per subject & causally on test stream
    X_tr_ea, _ = apply_euclidean_alignment_train(X_train, sids_train)
    X_te_ea = _apply_causal_ea_by_subject(X_test, sids_test)

    fbcsp = FBCSPDecoder().fit(X_tr_ea, y_train)
    fb_probs = fbcsp.predict_proba(X_te_ea)
    fb_preds = np.argmax(fb_probs, axis=1)

    riemann = RiemannianDecoder().fit(X_tr_ea, y_train)
    riem_probs = riemann.predict_proba(X_te_ea)
    riem_preds = np.argmax(riem_probs, axis=1)

    cfg = EEGNetConfig(n_classes=len(labels))
    eegnet = EEGNetClassifier(cfg).fit(X_tr_ea, y_train, epochs=epochs)
    onnx_path = eegnet.export_onnx(artifact_dir / f"eegnet_{tag}.onnx")
    riemann.save(artifact_dir / f"riemann_{tag}.joblib")
    fbcsp.save(artifact_dir / f"fbcsp_{tag}.joblib")

    onnx_runner = OnnxEEGNetRunner(onnx_path)
    onnx_probs = onnx_runner.predict_proba(X_te_ea)
    onnx_preds = np.argmax(onnx_probs, axis=1)

    ens_probs = 0.5 * fb_probs + 0.5 * onnx_probs
    ens_preds = np.argmax(ens_probs, axis=1)

    def metric_block(probs: np.ndarray, preds: np.ndarray) -> Dict[str, object]:
        return {
            "window_accuracy": round(float(accuracy_score(y_test, preds)), 4),
            "window_balanced_accuracy": round(float(balanced_accuracy_score(y_test, preds)), 4),
            **_trial_level_scores(probs, y_test, tids_test, labels=labels),
        }

    return {
        "n_train_windows": int(len(y_train)),
        "n_test_windows": int(len(y_test)),
        "ensemble_fbcsp_onnx": metric_block(ens_probs, ens_preds),
        "fbcsp_lda": metric_block(fb_probs, fb_preds),
        "riemannian": metric_block(riem_probs, riem_preds),
        "eegnet_onnx": metric_block(onnx_probs, onnx_preds),
        "onnx_path": str(onnx_path),
        "riemann_model": riemann,
        "fbcsp_model": fbcsp,
    }


def _evaluate_per_subject_summary(
    trials: Sequence[TrialRecord],
    artifact_dir: Optional[Path] = None,
    epochs: int = 25,
) -> Dict[str, Dict[str, object]]:
    """Measure per-subject calibration and export personalized responder weights."""
    summary: Dict[str, Dict[str, object]] = {}
    for subj in sorted(set(t.subject_id for t in trials)):
        s_trials = [t for t in trials if t.subject_id == subj]
        tr, te = split_trials_chronological(s_trials, test_fraction=0.25)
        X_tr, y_tr, _, _ = slice_trials_with_meta(tr, stride_samples=16)
        X_te, y_te, tids_te, _ = slice_trials_with_meta(te, stride_samples=16)
        fb3 = FBCSPDecoder().fit(X_tr, y_tr)
        p3 = fb3.predict_proba(X_te)

        if artifact_dir is not None:
            tag = f"s{subj:03d}"
            fb3.save(artifact_dir / f"fbcsp_{tag}.joblib")
            net = EEGNetClassifier(EEGNetConfig()).fit(X_tr, y_tr, epochs=epochs)
            net.export_onnx(artifact_dir / f"eegnet_{tag}.onnx")

        # 2-class LEFT (0) vs RIGHT (1)
        lr_tr = [t for t in tr if t.label in (0, 1)]
        lr_te = [t for t in te if t.label in (0, 1)]
        lr_info = {}
        if lr_tr and lr_te:
            X2_tr, y2_tr, _, _ = slice_trials_with_meta(lr_tr, stride_samples=16)
            X2_te, y2_te, tids2_te, _ = slice_trials_with_meta(lr_te, stride_samples=16)
            fb2 = FBCSPDecoder().fit(X2_tr, y2_tr)
            p2 = fb2.predict_proba(X2_te)
            lr_info = _trial_level_scores(p2, y2_te, tids2_te, labels=(0, 1))

        summary[f"S{subj:03d}"] = {
            "3class_fbcsp": _trial_level_scores(p3, y_te, tids_te, labels=(0, 1, 2)),
            "2class_left_vs_right_fbcsp": lr_info,
        }
    return summary


def benchmark_layer1_triggers(sfreq: float = 160.0) -> Dict[str, object]:
    """Benchmark Layer 1 discrete action triggers & artifact-guard specificity (>95% target)."""
    rng = np.random.default_rng(2026)
    n_hop = 4
    correct = 0
    total = 0
    details: Dict[str, Dict[str, int]] = {
        "DOUBLE_BLINK": {"tp": 0, "total": 0},
        "JAW_TAP": {"tp": 0, "total": 0},
        "SINGLE_BLINK_REJECT": {"tn": 0, "total": 0},
        "SUSTAINED_EMG_VETO": {"tp": 0, "total": 0},
        "MOTION_DRIFT_VETO": {"tp": 0, "total": 0},
    }

    def run_seq(sig: np.ndarray):
        pre = CausalEEGPreprocessor(DSPConfig(sfreq=sfreq))
        triggers: List[str] = []
        vetoes: List[str] = []
        for i in range(0, sig.shape[1], n_hop):
            _, _, tel = pre.process_chunk(sig[:, i : i + n_hop])
            if tel.gesture_trigger:
                triggers.append(tel.gesture_trigger)
            if tel.artifact_detected and tel.artifact_reason:
                vetoes.append(tel.artifact_reason)
        return triggers, vetoes

    # 15 Double-Blinks
    t = np.arange(200) / sfreq
    for _ in range(15):
        sig = rng.normal(0.0, 2.5, size=(len(CAP_CHANNELS), 200))
        gap = rng.uniform(0.24, 0.40)
        b1 = 115.0 * np.exp(-((t - 0.25) ** 2) / (2.0 * 0.025 ** 2))
        b2 = 115.0 * np.exp(-((t - (0.25 + gap)) ** 2) / (2.0 * 0.025 ** 2))
        sig[0] += b1 + b2
        sig[1] += b1 + b2
        trigs, _ = run_seq(sig)
        details["DOUBLE_BLINK"]["total"] += 1
        total += 1
        if "DOUBLE_BLINK" in trigs:
            details["DOUBLE_BLINK"]["tp"] += 1
            correct += 1

    # 15 Light Jaw-Taps (140-220 ms burst)
    for _ in range(15):
        sig = rng.normal(0.0, 2.5, size=(len(CAP_CHANNELS), 240))
        dur = int(rng.uniform(0.14, 0.22) * sfreq)
        burst = 32.0 * np.sin(2.0 * np.pi * 55.0 * t[:dur]) + rng.normal(0.0, 15.0, size=dur)
        sig[6, 40 : 40 + dur] += burst
        sig[7, 40 : 40 + dur] += burst
        trigs, _ = run_seq(sig)
        details["JAW_TAP"]["total"] += 1
        total += 1
        if "JAW_TAP" in trigs:
            details["JAW_TAP"]["tp"] += 1
            correct += 1

    # 10 Single Blinks (must NOT fire DOUBLE_BLINK)
    for _ in range(10):
        sig = rng.normal(0.0, 2.5, size=(len(CAP_CHANNELS), 200))
        b1 = 115.0 * np.exp(-((t - 0.35) ** 2) / (2.0 * 0.03 ** 2))
        sig[0] += b1
        sig[1] += b1
        trigs, _ = run_seq(sig)
        details["SINGLE_BLINK_REJECT"]["total"] += 1
        total += 1
        if "DOUBLE_BLINK" not in trigs:
            details["SINGLE_BLINK_REJECT"]["tn"] += 1
            correct += 1

    # 10 Sustained Jaw Clenches (750 ms -> must veto JAW_EMG, must NOT emit JAW_TAP)
    t_long = np.arange(240) / sfreq
    for _ in range(10):
        sig = rng.normal(0.0, 2.5, size=(len(CAP_CHANNELS), 240))
        burst = 36.0 * np.sin(2.0 * np.pi * 55.0 * t_long[20:140]) + rng.normal(0.0, 15.0, size=120)
        sig[6, 20:140] += burst
        sig[7, 20:140] += burst
        trigs, vetoes = run_seq(sig)
        details["SUSTAINED_EMG_VETO"]["total"] += 1
        total += 1
        if "JAW_EMG" in vetoes and "JAW_TAP" not in trigs:
            details["SUSTAINED_EMG_VETO"]["tp"] += 1
            correct += 1

    # 10 Motion Pops (>250 uV step -> must veto MOTION_POP)
    for _ in range(10):
        sig = rng.normal(0.0, 2.5, size=(len(CAP_CHANNELS), 160))
        sig[3, 60:72] += 280.0
        trigs, vetoes = run_seq(sig)
        details["MOTION_DRIFT_VETO"]["total"] += 1
        total += 1
        if "MOTION_POP" in vetoes and not trigs:
            details["MOTION_DRIFT_VETO"]["tp"] += 1
            correct += 1

    return {
        "overall_accuracy": round(correct / max(1, total), 4),
        "total_scenarios": total,
        "breakdown": details,
    }


def run_benchmark(
    subjects: Sequence[int] = (1, 2, 3, 4),
    synthetic: bool = False,
    epochs: int = 30,
    artifact_dir: Path = Path("artifacts"),
) -> Dict[str, object]:
    """Run full Milestone 1 benchmark & export live inference artifacts."""
    artifact_dir.mkdir(parents=True, exist_ok=True)
    if synthetic:
        trials = generate_synthetic_mi_trials(subjects=subjects, trials_per_class=14)
    else:
        trials = load_physionet_trials(subjects=subjects)

    # 1. Within-subject chronological calibration (strictly trial-disjoint)
    tr_chron, te_chron = split_trials_chronological(trials, test_fraction=0.25)
    X_tr, y_tr, tids_tr, sids_tr = slice_trials_with_meta(tr_chron, stride_samples=16)
    X_te, y_te, tids_te, sids_te = slice_trials_with_meta(te_chron, stride_samples=16)
    assert len(set(tids_tr.tolist()) & set(tids_te.tolist())) == 0, "Trial leakage detected!"

    chron_res = _evaluate_split(
        X_tr, y_tr, sids_tr, X_te, y_te, tids_te, sids_te, artifact_dir, tag="calibrated", epochs=epochs
    )
    riem_for_latency: RiemannianDecoder = chron_res.pop("riemann_model")  # type: ignore[assignment]
    fbcsp_for_latency: FBCSPDecoder = chron_res.pop("fbcsp_model")  # type: ignore[assignment]
    onnx_path = Path(str(chron_res["onnx_path"]))

    # 2. Cross-subject zero-shot (when >=2 subjects)
    cross_res = None
    if len(set(t.subject_id for t in trials)) >= 2:
        held_out = [max(set(t.subject_id for t in trials))]
        tr_cs, te_cs = split_trials_by_subject(trials, test_subjects=held_out)
        X_tr_cs, y_tr_cs, _, sids_tr_cs = slice_trials_with_meta(tr_cs, stride_samples=16)
        X_te_cs, y_te_cs, tids_te_cs, sids_te_cs = slice_trials_with_meta(te_cs, stride_samples=16)
        cross_res = _evaluate_split(
            X_tr_cs,
            y_tr_cs,
            sids_tr_cs,
            X_te_cs,
            y_te_cs,
            tids_te_cs,
            sids_te_cs,
            artifact_dir,
            tag="cross_subject",
            epochs=epochs,
        )
        cross_res.pop("riemann_model", None)
        cross_res.pop("fbcsp_model", None)

    # 3. Per-subject 3-class & 2-class calibration + export personalized responder weights
    per_subj = _evaluate_per_subject_summary(trials, artifact_dir=artifact_dir, epochs=min(epochs, 25))

    # 4. Layer 1 Discrete Trigger & Artifact Guard benchmark (>95% accuracy check)
    layer1_bench = benchmark_layer1_triggers()

    # 5. Sub-15ms streaming latency benchmark
    latency = benchmark_streaming_latency(
        onnx_path=onnx_path,
        riemann_model=riem_for_latency,
        fbcsp_model=fbcsp_for_latency,
        n_hops=1000,
    )

    report = {
        "dataset": "synthetic" if synthetic else "physionet_eegbci",
        "subjects": list(subjects),
        "channels": list(CAP_CHANNELS),
        "mi_band_hz": [8.0, 30.0],
        "classes": list(INTENT_CLASSES),
        "n_trials_total": len(trials),
        "layer1_action_triggers": layer1_bench,
        "within_subject_chronological": chron_res,
        "cross_subject_zero_shot": cross_res,
        "per_subject_calibration": per_subj,
        "streaming_latency_1000_hops": latency,
    }
    (artifact_dir / "milestone1_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def run_transfer_experiment(
    pretrain_subjects: Sequence[int],
    target_subject: int = 4,
    pretrain_epochs: int = 25,
    finetune_epochs: int = 20,
    artifact_dir: Path = Path("artifacts"),
) -> Dict[str, object]:
    """Pre-train EEGNet on multiple subjects, then fine-tune & compare vs scratch on target_subject."""
    artifact_dir.mkdir(parents=True, exist_ok=True)
    pre_trials = load_physionet_trials(subjects=pretrain_subjects)
    X_pre, y_pre, _, _ = slice_trials_with_meta(pre_trials, stride_samples=16)

    base_net = EEGNetClassifier(EEGNetConfig()).fit(X_pre, y_pre, epochs=pretrain_epochs)
    base_pt = base_net.save_weights(artifact_dir / "eegnet_pretrained_base.pt")

    tgt_trials = load_physionet_trials(subjects=[target_subject])
    tr, te = split_trials_chronological(tgt_trials, test_fraction=0.25)
    X_tr, y_tr, _, _ = slice_trials_with_meta(tr, stride_samples=16)
    X_te, y_te, tids_te, _ = slice_trials_with_meta(te, stride_samples=16)

    fbcsp = FBCSPDecoder().fit(X_tr, y_tr)
    fb_probs = fbcsp.predict_proba(X_te)

    # 1. Scratch EEGNet on target_subject only
    scratch_net = EEGNetClassifier(EEGNetConfig()).fit(X_tr, y_tr, epochs=finetune_epochs)
    scratch_onnx = scratch_net.export_onnx(artifact_dir / f"eegnet_s{target_subject:03d}_scratch.onnx")
    scratch_probs = OnnxEEGNetRunner(scratch_onnx).predict_proba(X_te)

    # 2. Transfer-learned EEGNet (pre-trained on S005..S016 -> fine-tuned on S004 train)
    xfer_net = EEGNetClassifier(EEGNetConfig()).load_weights(base_pt).fine_tune(X_tr, y_tr, epochs=finetune_epochs)
    xfer_onnx = xfer_net.export_onnx(artifact_dir / f"eegnet_s{target_subject:03d}_transfer.onnx")
    xfer_probs = OnnxEEGNetRunner(xfer_onnx).predict_proba(X_te)

    ens_scratch = 0.5 * fb_probs + 0.5 * scratch_probs
    ens_xfer = 0.5 * fb_probs + 0.5 * xfer_probs

    def score(probs: np.ndarray) -> Dict[str, object]:
        preds = np.argmax(probs, axis=1)
        return {
            "window_accuracy": round(float(accuracy_score(y_te, preds)), 4),
            "window_balanced_accuracy": round(float(balanced_accuracy_score(y_te, preds)), 4),
            **_trial_level_scores(probs, y_te, tids_te, labels=(0, 1, 2)),
        }

    # Update live responder ONNX when transfer improves ensemble or gated accuracy
    s_xfer = score(xfer_probs)
    s_scratch = score(scratch_probs)
    s_ens_xfer = score(ens_xfer)
    s_ens_scratch = score(ens_scratch)
    if float(s_ens_xfer["trial_accuracy"]) >= float(s_ens_scratch["trial_accuracy"]):
        xfer_net.export_onnx(artifact_dir / f"eegnet_s{target_subject:03d}.onnx")

    report = {
        "pretrain_subjects": list(pretrain_subjects),
        "n_pretrain_trials": len(pre_trials),
        "n_pretrain_windows": int(len(y_pre)),
        "target_subject": target_subject,
        "n_target_train_windows": int(len(y_tr)),
        "n_target_test_windows": int(len(y_te)),
        "eegnet_scratch": s_scratch,
        "eegnet_transfer": s_xfer,
        "fbcsp_only": score(fb_probs),
        "ensemble_scratch": s_ens_scratch,
        "ensemble_transfer": s_ens_xfer,
        "base_weights_path": str(base_pt),
    }
    (artifact_dir / f"transfer_s{target_subject:03d}_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="neuro-bridge Milestone 1 benchmark")
    parser.add_argument("--subjects", type=int, nargs="+", default=[1, 2, 3, 4], help="PhysioNet subject IDs")
    parser.add_argument("--pretrain-subjects", type=int, nargs="+", default=None, help="Run transfer learning pre-train subjects")
    parser.add_argument("--target-subject", type=int, default=4, help="Target subject for transfer fine-tuning")
    parser.add_argument("--synthetic", action="store_true", help="Use physics-realistic synthetic EEG instead of PhysioNet")
    parser.add_argument("--epochs", type=int, default=30, help="EEGNet training epochs")
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"), help="Output directory")
    args = parser.parse_args()

    if args.pretrain_subjects:
        report = run_transfer_experiment(
            pretrain_subjects=args.pretrain_subjects,
            target_subject=args.target_subject,
            artifact_dir=args.artifacts,
        )
    else:
        report = run_benchmark(
            subjects=args.subjects,
            synthetic=args.synthetic,
            epochs=args.epochs,
            artifact_dir=args.artifacts,
        )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
