"""Compact EEGNet-8,2 architecture, PyTorch trainer, and ONNX Runtime <2ms inference."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from neuro_bridge.config import CAP_CHANNELS, INTENT_CLASSES, WINDOW_SAMPLES


@dataclass(frozen=True)
class EEGNetConfig:
    n_channels: int = len(CAP_CHANNELS)
    n_samples: int = WINDOW_SAMPLES
    n_classes: int = len(INTENT_CLASSES)
    f1: int = 16
    d_mult: int = 2
    f2: int = 32
    kernel_length: int = 48  # ~300 ms temporal filter inside 8-30 Hz MI band
    sep_kernel_length: int = 16
    dropout_rate: float = 0.35


class EEGNet(nn.Module):
    """Compact EEGNet (Lawhern et al., 2018) tailored for 8-channel cap streaming."""

    def __init__(self, cfg: Optional[EEGNetConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg or EEGNetConfig()
        c = self.cfg

        self.block1 = nn.Sequential(
            nn.Conv2d(1, c.f1, kernel_size=(1, c.kernel_length), padding=(0, c.kernel_length // 2), bias=False),
            nn.BatchNorm2d(c.f1),
            nn.Conv2d(c.f1, c.f1 * c.d_mult, kernel_size=(c.n_channels, 1), groups=c.f1, bias=False),
            nn.BatchNorm2d(c.f1 * c.d_mult),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 4)),
            nn.Dropout(c.dropout_rate),
        )

        self.block2 = nn.Sequential(
            nn.Conv2d(
                c.f1 * c.d_mult,
                c.f1 * c.d_mult,
                kernel_size=(1, c.sep_kernel_length),
                padding=(0, c.sep_kernel_length // 2),
                groups=c.f1 * c.d_mult,
                bias=False,
            ),
            nn.Conv2d(c.f1 * c.d_mult, c.f2, kernel_size=(1, 1), bias=False),
            nn.BatchNorm2d(c.f2),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 8)),
            nn.Dropout(c.dropout_rate),
        )

        # Infer flattened dimension dynamically once
        with torch.no_grad():
            dummy = torch.zeros(1, 1, c.n_channels, c.n_samples)
            feat_dim = self.block2(self.block1(dummy)).flatten(start_dim=1).shape[1]

        self.classifier = nn.Linear(feat_dim, c.n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Accepts ``(batch, n_channels, n_samples)`` or ``(batch, 1, n_channels, n_samples)``."""
        if x.ndim == 3:
            x = x.unsqueeze(1)
        x = self.block1(x)
        x = self.block2(x)
        x = x.flatten(start_dim=1)
        return self.classifier(x)


class EEGNetClassifier:
    """High-level trainer + ONNX exporter for EEGNet."""

    def __init__(self, cfg: Optional[EEGNetConfig] = None, seed: int = 42) -> None:
        self.cfg = cfg or EEGNetConfig()
        torch.manual_seed(seed)
        self.device = torch.device("cpu")
        self.model = EEGNet(self.cfg).to(self.device)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        epochs: int = 35,
        batch_size: int = 32,
        lr: float = 1.5e-3,
        weight_decay: float = 1e-3,
    ) -> "EEGNetClassifier":
        """Train EEGNet with class-balanced cross-entropy and cosine LR schedule."""
        X_t = torch.from_numpy(np.asarray(X_train, dtype=np.float32))
        y_t = torch.from_numpy(np.asarray(y_train, dtype=np.int64))

        # Handle class imbalance cleanly
        counts = np.bincount(y_train, minlength=self.cfg.n_classes).astype(np.float32)
        counts = np.maximum(counts, 1.0)
        weights = torch.from_numpy(counts.sum() / (self.cfg.n_classes * counts))

        ds = TensorDataset(X_t, y_t)
        loader = DataLoader(ds, batch_size=min(batch_size, len(ds)), shuffle=True)

        criterion = nn.CrossEntropyLoss(weight=weights)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

        self.model.train()
        for _ in range(epochs):
            for xb, yb in loader:
                optimizer.zero_grad()
                # Mild Gaussian jitter prevents memorizing recording-specific noise
                xb_aug = xb + 0.08 * torch.randn_like(xb)
                logits = self.model(xb_aug)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()
            scheduler.step()

        self.model.eval()
        return self

    def fine_tune(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        epochs: int = 20,
        batch_size: int = 32,
        lr: float = 6e-4,
        weight_decay: float = 1e-3,
    ) -> "EEGNetClassifier":
        """Fine-tune a pre-trained EEGNet using differential LRs (protecting early filters)."""
        X_t = torch.from_numpy(np.asarray(X_train, dtype=np.float32))
        y_t = torch.from_numpy(np.asarray(y_train, dtype=np.int64))

        counts = np.bincount(y_train, minlength=self.cfg.n_classes).astype(np.float32)
        counts = np.maximum(counts, 1.0)
        weights = torch.from_numpy(counts.sum() / (self.cfg.n_classes * counts))

        ds = TensorDataset(X_t, y_t)
        loader = DataLoader(ds, batch_size=min(batch_size, len(ds)), shuffle=True)

        criterion = nn.CrossEntropyLoss(weight=weights)
        optimizer = torch.optim.AdamW(
            [
                {"params": self.model.block1.parameters(), "lr": lr * 0.25},
                {"params": self.model.block2.parameters(), "lr": lr * 0.4},
                {"params": self.model.classifier.parameters(), "lr": lr},
            ],
            weight_decay=weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

        self.model.train()
        for _ in range(epochs):
            for xb, yb in loader:
                optimizer.zero_grad()
                xb_aug = xb + 0.06 * torch.randn_like(xb)
                logits = self.model(xb_aug)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()
            scheduler.step()

        self.model.eval()
        return self

    def save_weights(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), str(path))
        return path

    def load_weights(self, path: Path) -> "EEGNetClassifier":
        state = torch.load(str(path), map_location=self.device, weights_only=True)
        self.model.load_state_dict(state)
        self.model.eval()
        return self

    @torch.no_grad()
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self.model.eval()
        X_t = torch.from_numpy(np.asarray(X, dtype=np.float32))
        logits = self.model(X_t)
        probs = torch.softmax(logits, dim=-1)
        return probs.cpu().numpy().astype(np.float32)

    def export_onnx(self, onnx_path: Path) -> Path:
        """Export trained model to ONNX for ultra-low-latency CPU inference."""
        onnx_path.parent.mkdir(parents=True, exist_ok=True)
        self.model.eval()
        dummy = torch.zeros(1, self.cfg.n_channels, self.cfg.n_samples, dtype=torch.float32)
        export_kwargs = dict(
            input_names=["eeg_window"],
            output_names=["logits"],
            dynamic_axes={"eeg_window": {0: "batch"}, "logits": {0: "batch"}},
            opset_version=17,
        )
        try:
            torch.onnx.export(self.model, dummy, str(onnx_path), dynamo=False, **export_kwargs)
        except TypeError:
            torch.onnx.export(self.model, dummy, str(onnx_path), **export_kwargs)
        return onnx_path


class OnnxEEGNetRunner:
    """Single-thread pinned ONNX Runtime inference wrapper (< 2 ms per 8x200 window)."""

    def __init__(self, onnx_path: Path) -> None:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(onnx_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr[None, :, :]
        logits = self.session.run([self.output_name], {self.input_name: arr})[0]
        shifted = logits - np.max(logits, axis=-1, keepdims=True)
        exp_l = np.exp(shifted)
        return (exp_l / np.sum(exp_l, axis=-1, keepdims=True)).astype(np.float32)

    def predict_single(self, window: np.ndarray) -> np.ndarray:
        return self.predict_proba(window[None, :, :])[0]
