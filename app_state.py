"""Shared state for the audio + visual threads."""

import threading
import numpy as np


class AppState:
    """Holds the audio ring buffer, the visual pixel buffer, and the
    run/active flags shared between the synth thread, the audio callback
    and the visual loop."""

    def __init__(self, buffer_size: int, width: int, height: int):
        self.buffer_size = buffer_size
        self.width = width
        self.height = height

        self.run = threading.Event()
        self.active = threading.Event()

        # mono float32 ring buffer; write_idx and audio_read_idx are
        # monotonic sample counters (modulo buffer_size when indexing)
        self.ring = np.zeros(buffer_size, dtype=np.float32)
        self._ring_lock = threading.Lock()
        self.write_idx = 0
        self.audio_read_idx = 0

        # RGBA float buffer the visual loop writes to and the main thread reads
        self.pixels = np.zeros((height, width, 4), dtype=np.float32)
        self.pixels_lock = threading.Lock()

    def write_samples(self, samples: np.ndarray) -> None:
        """Append samples produced by the synth into the ring buffer."""
        n = len(samples)
        with self._ring_lock:
            start = self.write_idx % self.buffer_size
            end = start + n
            if end <= self.buffer_size:
                self.ring[start:end] = samples
            else:
                first = self.buffer_size - start
                self.ring[start:] = samples[:first]
                self.ring[: n - first] = samples[first:]
            self.write_idx += n

    def read_latest(self, n: int) -> np.ndarray:
        """Return the most recent `n` samples for the visual FFT,
        zero-padded on the left if fewer have been produced so far."""
        out = np.zeros(n, dtype=np.float32)
        with self._ring_lock:
            w = self.write_idx
            take = min(n, w)
            if take > 0:
                start_pos = w - take
                s = start_pos % self.buffer_size
                e = s + take
                if e <= self.buffer_size:
                    out[n - take:] = self.ring[s:e]
                else:
                    first = self.buffer_size - s
                    out[n - take : n - take + first] = self.ring[s:]
                    out[n - take + first :] = self.ring[: take - first]
        return out

    def read_for_audio(self, n: int) -> np.ndarray:
        """Drain up to `n` samples for the audio callback, padding with
        zeros if the synth hasn't produced enough yet (silence beats a click)."""
        out = np.zeros(n, dtype=np.float32)
        with self._ring_lock:
            available = self.write_idx - self.audio_read_idx
            take = min(n, available)
            if take > 0:
                s = self.audio_read_idx % self.buffer_size
                e = s + take
                if e <= self.buffer_size:
                    out[:take] = self.ring[s:e]
                else:
                    first = self.buffer_size - s
                    out[:first] = self.ring[s:]
                    out[first:take] = self.ring[: take - first]
                self.audio_read_idx += take
        return out
