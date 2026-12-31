"""Neural & Riemannian decoders and temporal decision smoothing for neuro-bridge."""

from neuro_bridge.models.eegnet import EEGNetClassifier, EEGNetConfig, OnnxEEGNetRunner
from neuro_bridge.models.fbcsp import FBCSPDecoder, OnlineEuclideanAligner
from neuro_bridge.models.riemannian import RiemannianDecoder
from neuro_bridge.models.smoothing import IntentDecision, IntentStateMachine

__all__ = [
    "EEGNetClassifier",
    "EEGNetConfig",
    "FBCSPDecoder",
    "OnlineEuclideanAligner",
    "OnnxEEGNetRunner",
    "RiemannianDecoder",
    "IntentDecision",
    "IntentStateMachine",
]
