# Smart Baseball Cap Hardware Blueprint & Live Bridge Protocol

This blueprint specifies the physical 8-channel wearable cap hardware designed to drop directly into `neuro-bridge` with zero changes to the DSP or neural decoding pipeline.

## 1. 8-Channel Electrode Montage (10-10 System)

| ADC Ch | Site | Location | Electrode Type | Primary Role |
|---|---|---|---|---|
| 1 | `Fp1` | Left forehead sweatband | Flat Ag/AgCl dry pad | Blink / EOG + `DOUBLE_BLINK` trigger |
| 2 | `Fp2` | Right forehead sweatband | Flat Ag/AgCl dry pad | Blink / EOG + `DOUBLE_BLINK` trigger |
| 3 | `Fz` | Front-crown bridge | Spring-loaded dry comb | Frontal midline theta (`Focus` / `Load`) |
| 4 | `C3` | Left motor crown | Spring-loaded dry comb | Right-hand motor imagery (mu/beta ERD) |
| 5 | `Cz` | Top crown center | Spring-loaded dry comb | Feet / `FORWARD` imagery |
| 6 | `C4` | Right motor crown | Spring-loaded dry comb | Left-hand motor imagery (mu/beta ERD) |
| 7 | `T7` | Left temple sweatband | Flat conductive elastomer | Lateral spatial ref + `JAW_TAP` / EMG guard |
| 8 | `T8` | Right temple sweatband | Flat conductive elastomer | Lateral spatial ref + `JAW_TAP` / EMG guard |
| Ref | `A1/TP9` | Behind left ear / mastoid | Clip or soft mastoid pad | Common reference |
| Bias/DRL | `A2/TP10` | Behind right ear / mastoid | Clip or soft mastoid pad | Active 50/60 Hz common-mode cancellation |

## 2. Core Electronics & Mechanical Isolation

- **Analog Front-End (AFE):** 8-channel 24-bit simultaneous-sampling **TI ADS1299** (or OpenBCI Cyton board), configured at `250 Hz` or `160 Hz` (`PGA gain = 24`, input-referred noise ~1 µVpp).
- **MCU / Wireless Link:** ESP32-S3 or nRF52840 streaming over BLE / local Wi-Fi UDP (`127.0.0.1:9000` or phone bridge).
- **Bone-Conduction Audio Isolation:** Mount temple bone-conduction transducers (`~1–2 cm` anterior/inferior to `T7/T8`) on closed-cell silicone isolation pads with twisted/shielded speaker leads, and sync speech state via `POST /api/audio_state` to engage the `T7/T8` `AUDIO_ACTIVE` echo guard.

## 3. Live Hardware Packet Protocol (`UDP :9000`)

Click **Hardware Cap (UDP :9000)** in the dashboard (or send `{"source_mode": "udp", "udp_port": 9000}` to `/api/control`) and stream **microvolts (`µV`)** in either format:

1. **Binary Packed (`32 * N` bytes, little-endian `float32`):**
   Each sample is 8 consecutive `float32` values in channel order `[Fp1, Fp2, Fz, C3, Cz, C4, T7, T8]`.
2. **JSON:**
   `{"samples": [[fp1, fp2, fz, c3, cz, c4, t7, t8], ...]}` (or `{"uv": [...]}` for single-sample packets).

Alternatively, if using BrainFlow or OpenBCI GUI with Lab Streaming Layer, select `"source_mode": "lsl"` (requires `pip install pylsl`).
