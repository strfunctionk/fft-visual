"""FFT and rectangle generation for the visualizer."""

import math
import numpy as np


def fft(buf, inv: bool = False):
    """Iterative Cooley-Tukey FFT. `buf` length must be a power of two.
    Set `inv=True` for the inverse transform."""
    out = np.asarray(buf, dtype=np.complex128).copy()
    n = out.size
    if n & (n - 1):
        raise ValueError("fft length must be a power of two")

    # bit reversal permutation
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            out[i], out[j] = out[j], out[i]

    # butterfly stages; the inner j-loop is vectorised across the half block
    length = 2
    while length <= n:
        half = length >> 1
        angle = 2.0 * math.pi / length
        if inv:
            angle = -angle
        Wn = complex(math.cos(angle), math.sin(angle))
        W_arr = Wn ** np.arange(half, dtype=np.complex128)
        for i in range(0, n, length):
            u = out[i : i + half].copy()
            v = out[i + half : i + length] * W_arr
            out[i : i + half] = u + v
            out[i + half : i + length] = u - v
        length <<= 1

    if inv:
        out /= n
    return out


# Dim, desaturated palette for the rectangles.
_PALETTE = np.array(
    [
        (40, 50, 90),     # dark navy
        (70, 35, 95),     # dark purple
        (110, 95, 40),    # olive
        (90, 35, 40),     # dark maroon
        (35, 70, 70),     # dark teal
        (60, 25, 70),     # deep violet
        (100, 70, 30),    # ochre
        (30, 45, 60),     # slate
    ],
    dtype=np.float32,
) / 255.0

# Advances on every gen_rects call so positions keep changing even when
# the spectrum is steady.
_time_counter = 0.0


def gen_rects(magnitudes: np.ndarray, u: int, h: int) -> list:
    """Pick the loudest FFT bins and return a list of rectangle entities.

    Each rectangle is a dict with x/y/vx/vy/size/color/alpha. The visual
    loop owns the entity list and re-draws every frame, so rectangles can
    drift and fade independently after they spawn.
    """
    global _time_counter
    _time_counter += 0.2

    if magnitudes.size < 4:
        return []
    mags = magnitudes[1:]  # skip DC bin
    m_max = float(mags.max())
    if m_max <= 1e-9:
        return []
    norm = mags / m_max

    K = 3  # rectangles spawned per call
    top_idx = np.argsort(norm)[-K:][::-1]

    rng = np.random.default_rng(int(_time_counter * 1000) & 0xFFFFFFFF)
    rects = []
    for bi in top_idx:
        amp = float(norm[bi])
        if amp < 0.25:
            continue
        size = int(80 + amp * 240)
        x = float(rng.integers(-size // 4, max(1, u - size + size // 4)))
        y = float(rng.integers(-size // 4, max(1, h - size + size // 4)))
        col = _PALETTE[int(bi) % len(_PALETTE)]
        alpha = 0.10 + 0.25 * amp
        # gentle drift, ~0.5 px/frame
        vx = float(rng.uniform(-0.6, 0.6))
        vy = float(rng.uniform(-0.6, 0.6))
        rects.append(
            {
                "x": x, "y": y,
                "vx": vx, "vy": vy,
                "size": size,
                "color": col,    # (r,g,b) float in [0,1]
                "alpha": alpha,
            }
        )
    return rects
