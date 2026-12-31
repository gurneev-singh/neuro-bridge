"""Tests for FastAPI WebSocket stream, artifact injection, and audio echo-gating."""

from pathlib import Path
from fastapi.testclient import TestClient

from neuro_bridge.config import LATENCY_BUDGET_MS, STATE_ARTIFACT_HOLD
from neuro_bridge.server import create_app


def test_http_endpoints_and_websocket_stream(tmp_path: Path) -> None:
    app = create_app(artifact_dir=tmp_path, prefer_physionet=False)
    client = TestClient(app)

    res = client.get("/")
    assert res.status_code == 200
    assert "neuro-bridge" in res.text

    status = client.get("/api/status").json()
    assert status["source"] == "synthetic_virtual_cap"

    # Test WebSocket telemetry stream
    with client.websocket_connect("/ws/stream") as ws:
        frame = ws.receive_json()
        assert len(frame["channels"]) == 8
        assert len(frame["samples_uv"]) == 8
        assert frame["latency_ms"] < LATENCY_BUDGET_MS
        assert "pose" in frame
        assert "focus_score" in frame["dsp"]

    # Switch decoder to FBCSP and inject Layer 1 DOUBLE_BLINK -> confirms 3D target
    fbcsp_ctrl = client.post("/api/control", json={"decoder_mode": "fbcsp"}).json()
    assert fbcsp_ctrl["decoder_mode"] == "fbcsp"

    client.post("/api/control", json={"inject_event": "double_blink"})
    confirmed = False
    with client.websocket_connect("/ws/stream") as ws:
        for _ in range(30):
            f = ws.receive_json()
            if f["world"]["confirmed_count"] >= 1:
                confirmed = True
                break
    assert confirmed

    # Enable jaw EMG artifact and verify safety veto triggers ARTIFACT_HOLD
    ctrl = client.post("/api/control", json={"jaw_emg": True}).json()
    assert ctrl["ok"] is True

    vetoed = False
    with client.websocket_connect("/ws/stream") as ws:
        for _ in range(15):
            f = ws.receive_json()
            if f["intent"]["state"] == STATE_ARTIFACT_HOLD:
                vetoed = True
                break
    assert vetoed

    # Trigger Tier-2 manual co-pilot and verify bone-conduction echo guard activates
    copilot = client.post("/api/copilot").json()
    assert copilot["ok"] is True
    assert "tier2_voice" in copilot

    audio_res = client.post("/api/audio_state", json={"active": True}).json()
    assert audio_res["audio_guard_active"] is True
