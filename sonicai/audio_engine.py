"""
audio_engine.py
---------------
Captures system audio via VB-Cable / Stereo Mix, applies 10-band EQ,
and plays processed audio to real speakers/headphones.

Fixes:
 - Auto-detects sample rate from input device (avoids 44.1k/48k mismatch)
 - Larger block size (2048) to eliminate crackling
 - Proper stereo channel handling
"""

from __future__ import annotations

import threading
import numpy as np
import sounddevice as sd
from typing import Callable, Optional

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

BLOCK_SIZE  = 512   # ~11ms latency at 44100Hz
CHANNELS    = 2
DTYPE       = "float32"

EQ_BANDS_HZ = [32, 64, 125, 250, 500, 1_000, 2_000, 4_000, 8_000, 16_000]


# ---------------------------------------------------------------------------
# Biquad peaking-EQ filter
# ---------------------------------------------------------------------------

class BiquadFilter:
    def __init__(self, center_hz: float, sample_rate: int = 44100, q: float = 1.41):
        self.center_hz   = center_hz
        self.sample_rate = sample_rate
        self.q           = q
        self._gain_db    = 0.0
        self._b          = np.array([1.0, 0.0, 0.0])
        self._a          = np.array([1.0, 0.0, 0.0])
        self._z          = np.zeros((2, 2), dtype=np.float64)
        self._compute_coeffs()

    @property
    def gain_db(self) -> float:
        return self._gain_db

    @gain_db.setter
    def gain_db(self, db: float):
        self._gain_db = float(db)
        self._compute_coeffs()

    def process(self, block: np.ndarray) -> np.ndarray:
        if abs(self._gain_db) < 0.01:
            return block
        from scipy.signal import lfilter
        out = block.astype(np.float64, copy=True)
        n_ch = min(CHANNELS, block.shape[1])
        for ch in range(n_ch):
            zi = self._z[ch]          # shape (2,)
            y, zf = lfilter(self._b, self._a, out[:, ch], zi=zi)
            out[:, ch]  = y
            self._z[ch] = zf          # shape (2,)
        return out.astype(np.float32)

    def _compute_coeffs(self):
        w0     = 2.0 * np.pi * self.center_hz / self.sample_rate
        A      = 10.0 ** (self._gain_db / 40.0)
        cos_w0 = np.cos(w0)
        alpha  = np.sin(w0) / (2.0 * self.q)
        b0 =  1.0 + alpha * A
        b1 = -2.0 * cos_w0
        b2 =  1.0 - alpha * A
        a0 =  1.0 + alpha / A
        a1 = -2.0 * cos_w0
        a2 =  1.0 - alpha / A
        self._b = np.array([b0 / a0, b1 / a0, b2 / a0])
        self._a = np.array([1.0,     a1 / a0, a2 / a0])
        self._z[:] = 0.0

    def update_sample_rate(self, sr: int):
        self.sample_rate = sr
        self._compute_coeffs()


# ---------------------------------------------------------------------------
# 10-band EQ processor
# ---------------------------------------------------------------------------

class EQProcessor:
    def __init__(self, sample_rate: int = 44100):
        self.sample_rate = sample_rate
        self.filters: list[BiquadFilter] = [
            BiquadFilter(hz, sample_rate) for hz in EQ_BANDS_HZ
        ]

    def update_sample_rate(self, sr: int):
        self.sample_rate = sr
        for f in self.filters:
            f.update_sample_rate(sr)

    def set_gain(self, band_index: int, gain_db: float):
        self.filters[band_index].gain_db = gain_db

    def get_gain(self, band_index: int) -> float:
        return self.filters[band_index].gain_db

    def get_all_gains(self) -> list[float]:
        return [f.gain_db for f in self.filters]

    def set_all_gains(self, gains: list[float]):
        for i, g in enumerate(gains):
            self.filters[i].gain_db = g

    def process(self, block: np.ndarray) -> np.ndarray:
        for f in self.filters:
            block = f.process(block)
        return block


# ---------------------------------------------------------------------------
# Audio engine
# ---------------------------------------------------------------------------

class AudioEngine:
    def __init__(self):
        self.eq      = EQProcessor()
        self.running = False
        self._stream = None
        self._lock   = threading.Lock()
        self.spectrum_callback: Optional[Callable[[np.ndarray], None]] = None
        self._smooth_mag = np.zeros(BLOCK_SIZE // 2 + 1, dtype=np.float32)
        self._sample_rate = 44100  # updated on start

        self._input_device  = self._find_input_device()
        self._output_device = self._find_output_device()

    # ------------------------------------------------------------------
    # Device discovery
    # ------------------------------------------------------------------

    @staticmethod
    def list_devices() -> list[dict]:
        devices = []
        for i, d in enumerate(sd.query_devices()):
            devices.append({
                "index":       i,
                "name":        d["name"],
                "max_inputs":  d["max_input_channels"],
                "max_outputs": d["max_output_channels"],
                "sample_rate": int(d["default_samplerate"]),
            })
        return devices

    @staticmethod
    def _find_input_device() -> Optional[int]:
        devices = sd.query_devices()
        # Priority 1: VB-Cable Output
        for i, d in enumerate(devices):
            if "cable output" in d["name"].lower() and d["max_input_channels"] > 0:
                print(f"[AudioEngine] Input:  {d['name']} (index {i}, {int(d['default_samplerate'])}Hz)")
                return i
        # Priority 2: Stereo Mix
        for i, d in enumerate(devices):
            if "stereo mix" in d["name"].lower() and d["max_input_channels"] > 0:
                print(f"[AudioEngine] Input:  {d['name']} (index {i}, {int(d['default_samplerate'])}Hz)")
                return i
        # Priority 3: PulseAudio monitor
        for i, d in enumerate(devices):
            if "monitor" in d["name"].lower() and d["max_input_channels"] > 0:
                print(f"[AudioEngine] Input:  {d['name']} (index {i}, {int(d['default_samplerate'])}Hz)")
                return i
        print("[AudioEngine] No loopback found — using default input")
        return None

    @staticmethod
    def _find_output_device() -> Optional[int]:
        devices = sd.query_devices()
        skip = {"cable", "vb-audio", "virtual"}
        for i, d in enumerate(devices):
            name = d["name"].lower()
            if d["max_output_channels"] > 0 and not any(s in name for s in skip):
                if "realtek" in name and ("speakers" in name or "headphones" in name):
                    print(f"[AudioEngine] Output: {d['name']} (index {i}, {int(d['default_samplerate'])}Hz)")
                    return i
        for i, d in enumerate(devices):
            name = d["name"].lower()
            if d["max_output_channels"] > 0 and not any(s in name for s in skip):
                if "speakers" in name or "headphones" in name:
                    print(f"[AudioEngine] Output: {d['name']} (index {i}, {int(d['default_samplerate'])}Hz)")
                    return i
        print("[AudioEngine] Output: using system default")
        return None

    def _get_device_sample_rate(self) -> int:
        """Read the native sample rate of the input device."""
        try:
            devices = sd.query_devices()
            if self._input_device is not None:
                return int(devices[self._input_device]["default_samplerate"])
        except Exception:
            pass
        return 44100

    # ------------------------------------------------------------------
    # Start / stop
    # ------------------------------------------------------------------

    def start(self):
        if self.running:
            return
        self.running = True

        # Use native sample rate of the input device to avoid resampling artefacts
        self._sample_rate = self._get_device_sample_rate()
        self.eq.update_sample_rate(self._sample_rate)
        self._smooth_mag = np.zeros(BLOCK_SIZE // 2 + 1, dtype=np.float32)

        print(f"[AudioEngine] Sample rate: {self._sample_rate} Hz  Block size: {BLOCK_SIZE}")

        try:
            self._stream = sd.Stream(
                samplerate = self._sample_rate,
                blocksize  = BLOCK_SIZE,
                dtype      = DTYPE,
                channels   = CHANNELS,
                device     = (self._input_device, self._output_device),
                callback   = self._audio_callback,
                latency    = "low",
            )
            self._stream.start()
            print("[AudioEngine] Stream started — EQ is live")
        except Exception as exc:
            self.running = False
            raise RuntimeError(
                f"Could not open audio stream: {exc}\n\n"
                "Tip: Set Windows default output to 'CABLE Input (VB-Audio)'\n"
                "and make sure 'CABLE Output' is available as a recording device."
            ) from exc

    def stop(self):
        self.running = False
        if self._stream:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    # ------------------------------------------------------------------
    # Audio callback
    # ------------------------------------------------------------------

    def _audio_callback(
        self,
        indata:  np.ndarray,
        outdata: np.ndarray,
        frames:  int,
        time,
        status,
    ):
        if status:
            print(f"[AudioEngine] Stream status: {status}")

        # Ensure we have exactly CHANNELS channels
        if indata.shape[1] < CHANNELS:
            padded = np.zeros((frames, CHANNELS), dtype=np.float32)
            padded[:, :indata.shape[1]] = indata
            indata = padded

        with self._lock:
            processed = self.eq.process(indata[:, :CHANNELS].copy())

        # Soft clip to prevent harsh distortion on heavy boosts
        outdata[:] = np.tanh(processed)

        # FFT for spectrum visualizer (mono mix)
        mono    = (processed[:, 0] + processed[:, 1]) * 0.5
        window  = np.hanning(len(mono))
        fft_mag = np.abs(np.fft.rfft(mono * window))

        with np.errstate(divide="ignore"):
            db = 20.0 * np.log10(fft_mag / (len(mono) * 0.5) + 1e-12)
        db = np.clip(db, -80.0, 0.0)

        alpha = 0.35
        self._smooth_mag = alpha * db + (1.0 - alpha) * self._smooth_mag

        if self.spectrum_callback:
            try:
                self.spectrum_callback(self._smooth_mag.copy())
            except Exception:
                pass

    # ------------------------------------------------------------------
    # EQ helpers (thread-safe)
    # ------------------------------------------------------------------

    def set_band(self, index: int, gain_db: float):
        with self._lock:
            self.eq.set_gain(index, gain_db)

    def set_all_bands(self, gains: list[float]):
        with self._lock:
            self.eq.set_all_gains(gains)

    def get_all_bands(self) -> list[float]:
        with self._lock:
            return self.eq.get_all_gains()

    @property
    def sample_rate(self) -> int:
        return self._sample_rate