"""Hardware-ready stream sources (UDP 8-channel bridge & optional LSL) for neuro-bridge."""

from __future__ import annotations

import json
import socket
import struct
from typing import Optional, Tuple

import numpy as np

from neuro_bridge.config import CAP_CHANNELS, STATE_REST, TARGET_SFREQ


class UDPStreamSource:
    """Zero-dependency 8-channel UDP receiver for ESP32/ADS1299/BrainFlow hardware bridges.

    Accepts either:
    - Raw 32-byte little-endian ``8 x float32`` binary packets (1 sample per packet, or ``N*32`` bytes)
    - JSON packets ``{"samples": [[...8 floats...], ...]}`` or ``{"uv": [...8 floats...]}``
    Falls back cleanly to last-known microvolt hold if no packet arrives within timeout.
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 9000,
        sfreq: float = TARGET_SFREQ,
    ) -> None:
        self.sfreq = sfreq
        self.host = host
        self.port = port
        self.source_name = f"udp_hardware_{port}"
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((host, port))
        self._sock.setblocking(False)
        self._buf = np.zeros((len(CAP_CHANNELS), 0), dtype=np.float32)
        self._last_sample = np.zeros((len(CAP_CHANNELS), 1), dtype=np.float32)
        self._packets_received = 0

    @property
    def packets_received(self) -> int:
        return self._packets_received

    def _drain_socket(self) -> None:
        chunks = []
        while True:
            try:
                data, _ = self._sock.recvfrom(8192)
            except BlockingIOError:
                break
            except OSError:
                break
            if not data:
                continue
            parsed = self._decode_packet(data)
            if parsed is not None:
                chunks.append(parsed)
                self._packets_received += 1
        if chunks:
            new_arr = np.concatenate(chunks, axis=1)
            self._buf = np.concatenate([self._buf, new_arr], axis=1)
            # Keep buffer bounded to 2 seconds so latency never drifts
            max_keep = int(self.sfreq * 2.0)
            if self._buf.shape[1] > max_keep:
                self._buf = self._buf[:, -max_keep:]

    @staticmethod
    def _decode_packet(data: bytes) -> Optional[np.ndarray]:
        n_ch = len(CAP_CHANNELS)
        if data.startswith(b"{"):
            try:
                obj = json.loads(data.decode("utf-8"))
                if "uv" in obj:
                    arr = np.asarray(obj["uv"], dtype=np.float32).reshape(n_ch, 1)
                    return arr
                if "samples" in obj:
                    arr = np.asarray(obj["samples"], dtype=np.float32)
                    if arr.ndim == 2 and arr.shape[0] == n_ch:
                        return arr
                    if arr.ndim == 2 and arr.shape[1] == n_ch:
                        return arr.T
            except Exception:
                return None
            return None

        # Binary float32 packed frames: multiple of 8 * 4 = 32 bytes
        stride = n_ch * 4
        if len(data) >= stride and len(data) % stride == 0:
            n_samp = len(data) // stride
            vals = struct.unpack(f"<{n_ch * n_samp}f", data)
            return np.asarray(vals, dtype=np.float32).reshape(n_samp, n_ch).T
        return None

    def read_chunk(self, n_samples: int) -> Tuple[np.ndarray, str]:
        self._drain_socket()
        if self._buf.shape[1] >= n_samples:
            out = self._buf[:, :n_samples].copy()
            self._buf = self._buf[:, n_samples:]
            self._last_sample = out[:, -1:]
            return out, "LIVE_HW"

        # Pad gracefully when hardware packet rate lags slightly
        have = self._buf.shape[1]
        out = np.repeat(self._last_sample, n_samples, axis=1)
        if have > 0:
            out[:, :have] = self._buf
            self._last_sample = self._buf[:, -1:]
            self._buf = np.zeros((len(CAP_CHANNELS), 0), dtype=np.float32)
        return out.astype(np.float32), STATE_REST

    def close(self) -> None:
        try:
            self._sock.close()
        except OSError:
            pass


class LSLStreamSource:
    """Optional Lab Streaming Layer (pylsl) source for OpenBCI / Muse / research amps."""

    def __init__(self, stream_type: str = "EEG", sfreq: float = TARGET_SFREQ) -> None:
        try:
            import pylsl  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "pylsl is not installed. Install `pylsl` for LSL hardware, or use UDP (:9000)."
            ) from exc

        streams = pylsl.resolve_byprop("type", stream_type, timeout=3.0)
        if not streams:
            raise RuntimeError(f"No active LSL stream of type '{stream_type}' found on network.")
        self._inlet = pylsl.StreamInlet(streams[0])
        info = self._inlet.info()
        self.sfreq = float(info.nominal_srate() or sfreq)
        self.source_name = f"lsl_{info.name()}"
        self._last = np.zeros((len(CAP_CHANNELS), 1), dtype=np.float32)

    def read_chunk(self, n_samples: int) -> Tuple[np.ndarray, str]:
        samples, _ = self._inlet.pull_chunk(timeout=0.0, max_samples=n_samples)
        n_ch = len(CAP_CHANNELS)
        if not samples:
            return np.repeat(self._last, n_samples, axis=1), STATE_REST
        arr = np.asarray(samples, dtype=np.float32).T  # (ch, k)
        if arr.shape[0] < n_ch:
            padded = np.zeros((n_ch, arr.shape[1]), dtype=np.float32)
            padded[: arr.shape[0], :] = arr
            arr = padded
        else:
            arr = arr[:n_ch, :]
        if arr.shape[1] >= n_samples:
            self._last = arr[:, -1:]
            return arr[:, -n_samples:], "LIVE_LSL"
        out = np.repeat(self._last, n_samples, axis=1)
        out[:, : arr.shape[1]] = arr
        self._last = arr[:, -1:]
        return out, "LIVE_LSL"
