"""Real-time virtual cap streaming sources and closed-loop decoding engine."""

from neuro_bridge.stream.calibration import CalibrationStatus, LiveCalibrationManager
from neuro_bridge.stream.engine import NeuroBridgeEngine
from neuro_bridge.stream.hardware import LSLStreamSource, UDPStreamSource
from neuro_bridge.stream.sources import (
    ArtifactConfig,
    ArtifactInjector,
    EEGSource,
    PhysioNetReplaySource,
    SyntheticStreamSource,
)

__all__ = [
    "ArtifactConfig",
    "ArtifactInjector",
    "CalibrationStatus",
    "EEGSource",
    "LSLStreamSource",
    "LiveCalibrationManager",
    "NeuroBridgeEngine",
    "PhysioNetReplaySource",
    "SyntheticStreamSource",
    "UDPStreamSource",
]
