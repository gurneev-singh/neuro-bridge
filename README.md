<div align="center">

<img src="docs/assets/logo.jpg" alt="neuro-bridge logo" width="680" />

# neuro-bridge

**An open-source, ultra-low-latency 8-channel neural decoding & closed-loop feedback engine for wearable smart baseball caps.**

Runs on a laptop today (streaming real human EEG from PhysioNet or synthetic signals) and connects directly to live 8-channel dry-electrode hardware (`UDP :9000` / `LSL`).

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-38bdf8.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/tests-15%20passed-22c55e.svg)](#verified-benchmarks)
[![Latency](https://img.shields.io/badge/p99%20latency-1.50%20ms-f59e0b.svg)](#verified-benchmarks)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

</div>

---

## Live Virtual Cap & 3-Layer Closed-Loop Demo

<div align="center">
  <img src="docs/assets/demo.gif" alt="neuro-bridge live dashboard demo" width="900" />
  <br />
  <sub>Live PhysioNet <code>S004</code> brainwaves steering the closed-loop arena, triggering Layer-1 <code>DOUBLE_BLINK</code> / <code>JAW_TAP</code> target confirmations, engaging <code>ARTIFACT_HOLD</code> during jaw clench EMG, and triggering AI voice guidance. (<a href="docs/assets/demo.mp4">Watch MP4</a> &bull; <a href="docs/assets/dashboard.png">Full Screenshot</a>)</sub>
</div>

---

## Wearable Smart Baseball Cap Montage (8 Channels)

Unlike 64-channel clinical hospital caps, a wearable smart baseball cap places electrodes along the **sweatband** (`Fp1, Fp2, T7, T8`) and a **flexible inner crown bridge** (`Fz, C3, Cz, C4`), paired with temple **bone-conduction transducers**.

<div align="center">
  <img src="docs/assets/smart_cap_schematic.jpg" alt="Smart EEG Baseball Cap 8-Channel Schematic" width="820" />
</div>

See [docs/HARDWARE_CAP_BLUEPRINT.md](docs/HARDWARE_CAP_BLUEPRINT.md) for the full `TI ADS1299` pinout, dry-electrode design, bone-conduction echo isolation, and `UDP :9000` binary/JSON packet specification.

---

## 3-Layer Hybrid Brain-to-World Architecture

```mermaid
flowchart LR
    A["8-Ch Cap Stream (160 Hz)<br/>PhysioNet EDF / UDP :9000 / LSL / Synthetic"] --> B["Causal IIR DSP (sosfilt)<br/>50/60Hz Notch + 1-40Hz + NLMS EOG"]
    B --> L1["Layer 1: Action & Safety<br/>DOUBLE_BLINK / JAW_TAP (100%)<br/>Sustained EMG & Motion -> ARTIFACT_HOLD"]
    B --> L2["Layer 2: Cognitive State<br/>Causal Theta/Alpha/Beta Focus & Load"]
    B --> L3["Layer 3: Motor Imagery (8-30 Hz)<br/>Shared-Scale Norm -> FBCSP + EEGNet-ONNX"]
    L1 --> D["Closed-Loop World & Audio<br/>3D Steering + Target Confirm<br/>Tier-1 <15ms Earcons + Tier-2 Voice Echo Guard"]
    L2 --> D
    L3 --> D
```

### Engineering Highlights
- **Strictly Causal DSP (`0` future lookahead):** Stateful `scipy.signal.sosfilt` (`50/60 Hz` notch + `1–40 Hz` general + `8–30 Hz` MI sub-band) + causal NLMS blink regression (`Fp1, Fp2` $\rightarrow$ `Fz, C3, Cz, C4`).
- **Asymmetry-Preserving Scaling:** Shared cross-channel causal RMS scaling keeps `C3` vs. `C4` hemisphere amplitude asymmetry intact (preventing per-channel z-scoring from erasing motor lateralization).
- **Leakage-Free Evaluation:** Chronological run/trial splits and subject-disjoint splits happen *before* sliding-window slicing.
- **Two-Tier Bone-Conduction Audio:** Tier-1 fires sub-15 ms spatialized stereo Web Audio earcons on intent transitions; Tier-2 fires cooldown-debounced AI voice guidance on sustained focus drops and raises the `AUDIO_ACTIVE` echo guard to prevent `T7/T8` transducer self-interference.

---

## Verified Benchmarks

Measured on real PhysioNet EEGBCI recordings (`S001–S004`, 160 Hz, 8 cap channels, zero window leakage):

<div align="center">
  <img src="docs/assets/benchmark_results.png" alt="PhysioNet S004 Benchmark Results" width="880" />
</div>

| Component / Metric | Result | Notes |
|---|---|---|
| **Layer 1 Action Triggers & Safety Gate** | **`100.0%` (`60/60`)** | `DOUBLE_BLINK` (`15/15`), `JAW_TAP` (`15/15`), single-blink reject (`10/10`), sustained EMG veto (`10/10`), motion pop veto (`10/10`) |
| **Layer 3 `S004` Transfer Ensemble (`12-Subj Pre-train`)** | **`88.24%` (`90.0%` gated)** | Pre-trained on `S005–S016` (`14,544` windows) + fine-tuned on `S004` (`89.17%` balanced; `100%` `EEGNet` gated precision) |
| **Layer 3 `S004` `FBCSP+LDA` Baseline** | **`82.35%` (`86.67%` gated)** | Real human `LEFT / RIGHT / FORWARD` (chance `33.3%`, `80.83%` balanced) |
| **EEGNet (ONNX) E2E Hop Latency** | **`0.889 ms` mean / `1.501 ms` p99** | `< 15 ms` budget over 1,000 live streaming hops |
| **FBCSP + LDA E2E Hop Latency** | **`1.310 ms` mean / `2.106 ms` p99** | `< 15 ms` budget over 1,000 live streaming hops |

---

## Quick Start

```powershell
# 1. Create & activate virtual environment
python -m venv .venv
.venv\Scripts\activate

# 2. Install dependencies
pip install -e ".[dev]"

# 3. Run all 14 unit & integration tests
python -m pytest -v

# 4. Run Milestone 1 benchmark or 12-subject transfer learning on PhysioNet EEG
python -m neuro_bridge.benchmark --subjects 4 --artifacts artifacts/s004_bench
python -m neuro_bridge.benchmark --pretrain-subjects 5 6 7 8 9 10 11 12 13 14 15 16 --target-subject 4

# 5. Launch the live Virtual Smart-Cap Dashboard (http://127.0.0.1:8080)
python -m neuro_bridge.server --physionet --subject 4
```

Or run with **Docker**:

```bash
docker build -t neuro-bridge .
docker run -p 8080:8080 -p 9000:9000/udp neuro-bridge
```

In the dashboard you can:
- Switch decoders live (`Ensemble`, `EEGNet ONNX`, `FBCSP + LDA`, `Riemannian Tangent`)
- Steer with real PhysioNet `S004` / `S002` brainwaves, `Synthetic Virtual Cap`, or live `Hardware Cap (UDP :9000)`
- Run **`Guided Calibration (18s)`** to record and hot-swap personalized `FBCSP + EEGNet-ONNX` weights
- Trigger **`Inject Double-Blink`** / **`Inject Jaw-Tap`** to confirm 3D targets or toggle **`Jaw Clench EMG`** to verify `ARTIFACT_HOLD`

---

## Project Structure

```text
neuro_bridge/
  config.py             # 8-channel cap montage, DSP & latency constants
  dsp.py                # Causal SOS filters, NLMS EOG, Layer 1 triggers & Layer 2 Focus/Load
  dataset.py            # PhysioNet EEGBCI loader + leak-free chronological/subject splitters
  benchmark.py          # Accuracy, Layer 1 trigger & <15ms latency benchmark CLI
  server.py             # FastAPI + WebSocket streaming & control endpoints
  models/
    eegnet.py           # PyTorch EEGNet-8,2 + ONNX Runtime <1.5ms inference
    fbcsp.py            # 4-band Filter Bank CSP + Shrinkage-LDA + Online Euclidean Aligner
    riemannian.py       # SPD Covariance + Tangent Space baseline
    smoothing.py        # EMA smoothing + hysteresis dwell state machine + artifact veto
  stream/
    sources.py          # PhysioNetReplaySource, SyntheticStreamSource, ArtifactInjector
    hardware.py         # Zero-dependency UDP :9000 & optional LSL hardware bridges
    calibration.py      # Live guided calibration & model hot-swapper
    engine.py           # Real-time 3-layer closed-loop engine & 3D pose physics
  static/               # Browser oscilloscope, 3D/2D steering arena, Web Audio earcons & UI
docs/
  HARDWARE_CAP_BLUEPRINT.md
  assets/               # Logo, cap schematic, benchmark chart, screenshot, MP4 & GIF demo
tests/                  # 14 unit & integration tests (causality, leakage, latency, WS, UDP, calibration)
```
