"""fft-visual entry point.

Spawns a synth thread and a visual thread, opens an audio output stream
through pyaudio, and runs the pygame event loop on the main thread.
"""

import math
import time
import threading

import numpy as np
import pyaudio
import pygame

from app_state import AppState
from sound_draw import fft, gen_rects


BUFFER_SIZE = 1 << 18         # audio ring buffer length in samples
WIDTH, HEIGHT = 1000, 1000

SAMPLE_RATE = 48000
CHANNELS_OUT = 2
SYNTH_CHUNK = 1024
FFT_WINDOW = 4096             # power of two; window for the visual FFT
FPS = 60


# ---------------- synth ----------------
class DreamPad:
    """Evolving ambient synth matching video audio analysis.

    Based on FFT analysis of the source video:
    - Multiple sine tones across 60-3000Hz range
    - Tones appear and fade randomly over time
    - Low frequency base (60-500Hz) with occasional high tones (1000-3000Hz)
    - Starts after ~10 seconds of silence
    """

    # Frequency pools - reorganized by actual frequency bands
    # Bass: 50-200Hz, Low-Mid: 200-500Hz, Mid: 500-1000Hz, High: 1000+Hz
    BASS_FREQS = (85, 95, 110, 120, 150, 170, 185)              # 50-200Hz
    LOWMID_FREQS = (205, 235, 260, 290, 320, 350, 380, 410, 450, 480)  # 200-500Hz
    MID_FREQS = (520, 560, 620, 660, 700, 750, 795, 840, 880, 940)     # 500-1000Hz
    HIGH_FREQS = (1050, 1120, 1305, 1450, 1600, 1800, 2000, 2230, 2500, 2800)  # 1000+Hz

    START_DELAY_SEC = 0.0        # start immediately
    FADE_IN_SEC = 3.0            # fade-in
    TONE_FADE_MS = 60.0          # moderate attack/release

    # Tone scheduling - more irregular pattern like original
    MAX_ACTIVE_TONES = 4
    TONE_SPAWN_INTERVAL_MIN = 0.08   # variable spawn interval
    TONE_SPAWN_INTERVAL_MAX = 0.6    # creates gaps between tones
    # Shorter durations for more variation
    TONE_DURATION_LOW = (0.5, 6.0)     # low freq
    TONE_DURATION_MID = (0.3, 4.0)     # mid freq
    TONE_DURATION_HIGH = (0.2, 2.5)    # high freq

    MASTER_GAIN = 0.08           # louder volume

    def __init__(self, sample_rate: int):
        self.sr = sample_rate
        self.elapsed = 0
        self._rng = np.random.default_rng(0xBEEF)

        # Active tones: list of (start_sample, end_sample, freq, gain)
        self._tones: list = []
        self._next_spawn = int(self.sr * self.START_DELAY_SEC)

        # Phase accumulators for each frequency to avoid clicks
        self._phases: dict = {}

    def _get_phase(self, freq: float) -> float:
        if freq not in self._phases:
            self._phases[freq] = 0.0
        return self._phases[freq]

    def _update_phase(self, freq: float, delta: float) -> None:
        self._phases[freq] = (self._get_phase(freq) + delta) % (2.0 * math.pi)

    def _pick_frequency(self) -> tuple:
        """Pick a frequency and duration - uniform duration, ratio-controlled."""
        # Same duration range for all bands to isolate frequency ratio effect
        duration = self._rng.uniform(0.3, 3.0)

        r = self._rng.random()
        if r < 0.20:  # bass 20%
            freq = float(self._rng.choice(self.BASS_FREQS))
        elif r < 0.55:  # low-mid 35%
            freq = float(self._rng.choice(self.LOWMID_FREQS))
        elif r < 0.80:  # mid 25%
            freq = float(self._rng.choice(self.MID_FREQS))
        else:  # high 20%
            freq = float(self._rng.choice(self.HIGH_FREQS))
        return freq, duration

    def _schedule_tones(self, n: int) -> None:
        """Spawn new tones with irregular intervals."""
        chunk_end = self.elapsed + n

        while self._next_spawn < chunk_end:
            if len(self._tones) < self.MAX_ACTIVE_TONES:
                freq, duration = self._pick_frequency()
                end_sample = self._next_spawn + int(duration * self.sr)
                # Balanced gain across frequency bands
                if freq < 200:      # bass
                    gain = self._rng.uniform(0.26, 0.44)
                elif freq < 500:    # low-mid
                    gain = self._rng.uniform(0.38, 0.58)
                elif freq < 1000:   # mid
                    gain = self._rng.uniform(0.25, 0.45)
                else:               # high
                    gain = self._rng.uniform(0.2, 0.4)
                self._tones.append((self._next_spawn, end_sample, freq, gain))

            # Highly variable spawn interval for irregular pattern
            interval = self._rng.uniform(self.TONE_SPAWN_INTERVAL_MIN,
                                         self.TONE_SPAWN_INTERVAL_MAX)
            self._next_spawn += int(interval * self.sr)

    def _render_tones(self, n: int, out: np.ndarray) -> None:
        """Render all active tones with smooth envelopes."""
        fade_n = max(1, int(self.sr * self.TONE_FADE_MS / 1000.0))
        chunk_start = self.elapsed
        chunk_end = self.elapsed + n

        survivors = []
        for t_start, t_end, freq, gain in self._tones:
            if t_end <= chunk_start:
                continue
            if t_start >= chunk_end:
                survivors.append((t_start, t_end, freq, gain))
                continue

            # Calculate overlap with current chunk
            ov_start = max(t_start, chunk_start)
            ov_end = min(t_end, chunk_end)
            out_off = ov_start - chunk_start
            length = ov_end - ov_start

            if length <= 0:
                survivors.append((t_start, t_end, freq, gain))
                continue

            idx_in_tone = np.arange(length) + (ov_start - t_start)
            tone_len = t_end - t_start

            # Trapezoidal envelope (attack/release)
            env = np.ones(length, dtype=np.float32)
            atk_mask = idx_in_tone < fade_n
            env[atk_mask] = idx_in_tone[atk_mask] / fade_n
            rel_start = tone_len - fade_n
            rel_mask = idx_in_tone >= rel_start
            env[rel_mask] = np.maximum(0.0, (tone_len - idx_in_tone[rel_mask]) / fade_n)

            # Generate sine wave with phase continuity
            phase_start = self._get_phase(freq)
            t_local = np.arange(length, dtype=np.float64) / self.sr
            phases = phase_start + 2.0 * math.pi * freq * t_local
            tone = np.sin(phases).astype(np.float32)

            out[out_off:out_off + length] += tone * env * gain

            # Update phase for next chunk
            self._update_phase(freq, 2.0 * math.pi * freq * length / self.sr)

            if t_end > chunk_end:
                survivors.append((t_start, t_end, freq, gain))

        self._tones = survivors

    def render(self, n: int) -> np.ndarray:
        out = np.zeros(n, dtype=np.float32)

        # Schedule and render tones
        self._schedule_tones(n)
        self._render_tones(n, out)

        # Global fade-in after start delay
        start_sample = int(self.sr * self.START_DELAY_SEC)
        fade_samples = int(self.sr * self.FADE_IN_SEC)
        fade_end = start_sample + fade_samples

        if self.elapsed < start_sample:
            # Before start: silence
            out *= 0.0
        elif self.elapsed < fade_end:
            # During fade-in
            env_start = (self.elapsed - start_sample) / fade_samples
            env_end = min(1.0, (self.elapsed + n - start_sample) / fade_samples)
            env = np.linspace(env_start, env_end, n, dtype=np.float32)
            out *= env

        out *= self.MASTER_GAIN  # match original video volume

        self.elapsed += n
        return out.astype(np.float32)  # no tanh - keep natural dynamics


def synth_loop(state: AppState) -> None:
    """Render DreamPad chunks into the ring buffer, staying ahead of the
    audio callback's read pointer."""
    pad = DreamPad(SAMPLE_RATE)
    while state.run.is_set():
        if not state.active.is_set():
            time.sleep(0.005)
            continue

        ahead = state.write_idx - state.audio_read_idx
        if ahead > BUFFER_SIZE // 4:
            time.sleep(0.001)
            continue

        state.write_samples(pad.render(SYNTH_CHUNK))


# ---------------- visual ----------------
_HANN = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(FFT_WINDOW) / (FFT_WINDOW - 1))


def visual_loop(state: AppState) -> None:
    """Maintain a list of moving rectangles. Each frame: update positions,
    fade alpha, drop dead rects, occasionally spawn new ones from the FFT
    of recent audio, and re-rasterise the whole list into state.pixels."""
    spawn_every = 12          # ~5 spawns per second at 60fps
    alpha_decay = 0.985       # per-frame alpha multiplier
    target_dt = 1.0 / FPS

    rects: list = []
    canvas = np.zeros((HEIGHT, WIDTH, 4), dtype=np.float32)
    frame = 0

    while state.run.is_set():
        t0 = time.perf_counter()
        if not state.active.is_set():
            time.sleep(0.01)
            continue

        if frame % spawn_every == 0:
            samples = state.read_latest(FFT_WINDOW)
            windowed = (samples * _HANN).astype(np.complex128)
            spec = fft(windowed)
            mags = np.abs(spec[: FFT_WINDOW // 2])
            rects.extend(gen_rects(mags, WIDTH, HEIGHT))

        # update + cull
        alive = []
        for r in rects:
            r["x"] += r["vx"]
            r["y"] += r["vy"]
            r["alpha"] *= alpha_decay
            if r["alpha"] >= 0.01:
                alive.append(r)
        rects = alive

        # rasterise: clear + additive solid blocks
        canvas.fill(0.0)
        for r in rects:
            x = int(r["x"]); y = int(r["y"]); s = r["size"]
            x0 = max(0, x); y0 = max(0, y)
            x1 = min(WIDTH, x + s); y1 = min(HEIGHT, y + s)
            if x1 <= x0 or y1 <= y0:
                continue
            col = r["color"]; a = r["alpha"]
            canvas[y0:y1, x0:x1, 0] += col[0] * a
            canvas[y0:y1, x0:x1, 1] += col[1] * a
            canvas[y0:y1, x0:x1, 2] += col[2] * a
            canvas[y0:y1, x0:x1, 3] += a
        np.clip(canvas, 0.0, 1.0, out=canvas)

        with state.pixels_lock:
            np.copyto(state.pixels, canvas)

        frame += 1
        dt = time.perf_counter() - t0
        if dt < target_dt:
            time.sleep(target_dt - dt)


# ---------------- main ----------------
def main() -> None:
    print()
    try:
        n_str = input("Enter execution time (sec, 0-600): ").strip()
        n_seconds = int(n_str) if n_str else 30
    except (ValueError, EOFError):
        n_seconds = 30
    n_seconds = max(1, min(600, n_seconds))

    state = AppState(BUFFER_SIZE, WIDTH, HEIGHT)

    # audio output
    pa = pyaudio.PyAudio()

    def data_cb(in_data, frame_count, time_info, status):
        mono = state.read_for_audio(frame_count)
        stereo = np.empty(frame_count * CHANNELS_OUT, dtype=np.float32)
        stereo[0::2] = mono
        stereo[1::2] = mono
        return (stereo.tobytes(), pyaudio.paContinue)

    stream = pa.open(
        format=pyaudio.paFloat32,
        channels=CHANNELS_OUT,
        rate=SAMPLE_RATE,
        output=True,
        frames_per_buffer=512,
        stream_callback=data_cb,
    )

    # pygame display (must run on the main thread)
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("fft-visual")
    clock = pygame.time.Clock()

    state.run.set()
    state.active.set()

    s_th = threading.Thread(target=synth_loop, args=(state,), daemon=True)
    v_th = threading.Thread(target=visual_loop, args=(state,), daemon=True)
    s_th.start()
    v_th.start()
    stream.start_stream()

    start = time.time()
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                running = False

        if time.time() - start >= n_seconds:
            running = False

        # snapshot the visual buffer and blit (surfarray expects W,H,3)
        with state.pixels_lock:
            rgb = (state.pixels[..., :3] * 255.0).astype(np.uint8)
        pygame.surfarray.blit_array(screen, np.transpose(rgb, (1, 0, 2)))
        pygame.display.flip()
        clock.tick(FPS)

    # shutdown
    state.active.clear()
    state.run.clear()
    s_th.join(timeout=2)
    v_th.join(timeout=2)
    stream.stop_stream()
    stream.close()
    pa.terminate()
    pygame.quit()


if __name__ == "__main__":
    main()
