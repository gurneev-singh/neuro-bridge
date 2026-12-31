"""FastAPI + WebSocket streaming server for neuro-bridge virtual cap & closed-loop demo."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import uvicorn

from neuro_bridge.config import HOP_SAMPLES
from neuro_bridge.stream.engine import NeuroBridgeEngine
from neuro_bridge.stream.sources import SyntheticStreamSource

STATIC_DIR = Path(__file__).resolve().parent / "static"


class ControlPayload(BaseModel):
    decoder_mode: Optional[str] = None  # "ensemble" | "eegnet_onnx" | "fbcsp" | "riemannian"
    source_mode: Optional[str] = None  # "synthetic" | "physionet" | "udp" | "lsl"
    subject_id: Optional[int] = None
    udp_port: Optional[int] = None
    forced_intent: Optional[str] = None  # "AUTO" | "LEFT" | "RIGHT" | "FORWARD" | "REST" | "LOW_FOCUS"
    inject_event: Optional[str] = None  # "double_blink" | "jaw_tap"
    blink_burst: Optional[bool] = None
    jaw_emg: Optional[bool] = None
    powerline_60hz: Optional[bool] = None
    motion_drift: Optional[bool] = None


class AudioStatePayload(BaseModel):
    active: bool


def create_app(
    artifact_dir: Path = Path("artifacts"),
    prefer_physionet: bool = False,
    subject_id: int = 4,
    stream_chunk_samples: int = 4,  # 4 samples @ 160 Hz = 25 ms UI frame pace (40 Hz)
) -> FastAPI:
    app = FastAPI(title="neuro-bridge Virtual Cap Server", version="0.1.0")
    engine = NeuroBridgeEngine(
        artifact_dir=artifact_dir,
        prefer_physionet=prefer_physionet,
        subject_id=subject_id,
    )
    app.state.engine = engine

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(str(STATIC_DIR / "index.html"))

    @app.get("/api/status")
    async def status() -> Dict[str, Any]:
        return {
            "source": engine.source.source_name,
            "decoder_mode": engine.decoder_mode,
            "sfreq": engine.source.sfreq,
            "audio_guard_active": engine.audio.is_audio_active,
            "pose": {
                "x": engine.pose.x,
                "z": engine.pose.z,
                "yaw_rad": engine.pose.yaw_rad,
                "speed": engine.pose.speed,
            },
        }

    @app.post("/api/control")
    async def control(payload: ControlPayload) -> Dict[str, Any]:
        if payload.decoder_mode in ("eegnet_onnx", "riemannian", "fbcsp", "ensemble"):
            engine.decoder_mode = payload.decoder_mode

        if payload.source_mode in ("synthetic", "physionet", "udp", "lsl"):
            subj = payload.subject_id or 4
            port = payload.udp_port or 9000
            try:
                engine.switch_source(payload.source_mode, subject_id=subj, udp_port=port)
            except Exception as exc:
                return {"ok": False, "error": str(exc), "source": engine.source.source_name}

        if payload.forced_intent is not None and hasattr(engine.source, "set_forced_intent"):
            engine.source.set_forced_intent(None if payload.forced_intent == "AUTO" else payload.forced_intent)
            engine.fsm.reset()

        if payload.inject_event in ("double_blink", "jaw_tap"):
            engine.injector.trigger_event(payload.inject_event)

        if payload.blink_burst is not None:
            engine.artifact_cfg.blink_burst = payload.blink_burst
        if payload.jaw_emg is not None:
            engine.artifact_cfg.jaw_emg = payload.jaw_emg
        if payload.powerline_60hz is not None:
            engine.artifact_cfg.powerline_60hz = payload.powerline_60hz
        if payload.motion_drift is not None:
            engine.artifact_cfg.motion_drift = payload.motion_drift

        return {"ok": True, "source": engine.source.source_name, "decoder_mode": engine.decoder_mode}

    @app.post("/api/copilot")
    async def trigger_copilot() -> Dict[str, Any]:
        frame = engine.step(HOP_SAMPLES)
        voice = engine.audio.trigger_manual_copilot(frame["intent"]["state"], frame["dsp"]["focus_score"])
        return {"ok": True, "tier2_voice": voice}

    @app.post("/api/calibrate/start")
    async def start_calibration(trials_per_class: int = 3) -> Dict[str, Any]:
        status_dict = engine.start_calibration(trials_per_class=trials_per_class)
        return {"ok": True, "calibration": status_dict}

    @app.post("/api/audio_state")
    async def set_audio_state(payload: AudioStatePayload) -> Dict[str, Any]:
        engine.audio.set_client_audio_active(payload.active)
        return {"ok": True, "audio_guard_active": engine.audio.is_audio_active}

    @app.websocket("/ws/stream")
    async def stream_ws(ws: WebSocket) -> None:
        await ws.accept()
        frame_interval = stream_chunk_samples / engine.source.sfreq
        try:
            while True:
                t_start = asyncio.get_running_loop().time()
                frame = engine.step(n_samples=stream_chunk_samples)
                await ws.send_json(frame)
                elapsed = asyncio.get_running_loop().time() - t_start
                await asyncio.sleep(max(0.001, frame_interval - elapsed))
        except WebSocketDisconnect:
            return

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Run neuro-bridge live WebSocket server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--physionet", action="store_true", help="Start with PhysioNet EDF replay")
    parser.add_argument("--subject", type=int, default=4, help="PhysioNet subject ID (default 4 = calibrated responder)")
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    args = parser.parse_args()

    app = create_app(
        artifact_dir=args.artifacts,
        prefer_physionet=args.physionet,
        subject_id=args.subject,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
