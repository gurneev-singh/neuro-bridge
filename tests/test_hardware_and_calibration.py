"""Tests for UDP hardware packet ingestion and LiveCalibrationManager hot-swap."""

import json
from pathlib import Path
import socket
import struct

from fastapi.testclient import TestClient
import numpy as np

from neuro_bridge.config import CAP_CHANNELS
from neuro_bridge.server import create_app
from neuro_bridge.stream.hardware import UDPStreamSource


def test_udp_stream_source_binary_and_json_packets() -> None:
    # Bind ephemeral port by checking free socket then binding UDPStreamSource
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()

    src = UDPStreamSource(host="127.0.0.1", port=port)
    sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        # 1. Binary 4-sample packed packet (4 * 8 * 4 = 128 bytes)
        vals = np.arange(32, dtype=np.float32)
        pkt_bin = struct.pack("<32f", *vals.tolist())
        sender.sendto(pkt_bin, ("127.0.0.1", port))

        chunk, lbl = src.read_chunk(4)
        assert lbl == "LIVE_HW"
        assert chunk.shape == (len(CAP_CHANNELS), 4)
        np.testing.assert_allclose(chunk[:, 0], np.arange(8, dtype=np.float32))

        # 2. JSON packet
        payload = {"samples": [[1.5] * 8, [2.5] * 8]}
        sender.sendto(json.dumps(payload).encode("utf-8"), ("127.0.0.1", port))
        chunk2, lbl2 = src.read_chunk(2)
        assert lbl2 == "LIVE_HW"
        np.testing.assert_allclose(chunk2[:, 1], 2.5)
    finally:
        sender.close()
        src.close()


def test_live_calibration_records_and_hot_swaps_models(tmp_path: Path) -> None:
    app = create_app(artifact_dir=tmp_path, prefer_physionet=False, stream_chunk_samples=16)
    client = TestClient(app)

    res = client.post("/api/calibrate/start?trials_per_class=2").json()
    assert res["ok"] is True
    assert res["calibration"]["active"] is True
    assert res["calibration"]["total_trials"] == 6

    # Stream 6 * 2.0s = 12.0s -> 120 frames of 16 samples @ 160Hz (100ms per frame)
    completed = False
    with client.websocket_connect("/ws/stream") as ws:
        for _ in range(140):
            frame = ws.receive_json()
            if frame["calibration"]["completed"]:
                completed = True
                break
    assert completed
    assert (tmp_path / "custom" / "eegnet_custom.onnx").exists()
    assert (tmp_path / "custom" / "fbcsp_custom.joblib").exists()
