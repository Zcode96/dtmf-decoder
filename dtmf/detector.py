"""DTMF detection with the Goertzel algorithm.

A full FFT computes every frequency bin. DTMF only needs 8 frequencies, and the
Goertzel algorithm computes one DFT bin with a simple two-term recursion. That is
why it is the standard method in phones and telephone exchanges with small DSPs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .tones import COL_FREQS, KEYPAD, ROW_FREQS


def goertzel_power(block: np.ndarray, freq: float, fs: int) -> float:
    """Squared magnitude of the DFT of `block` at bin k = round(N * freq / fs).

    Recursion: s[n] = x[n] + 2cos(w) s[n-1] - s[n-2], with w = 2*pi*k/N.
    Power = s[N-1]^2 + s[N-2]^2 - 2cos(w) s[N-1] s[N-2]
    """
    n = len(block)
    k = round(n * freq / fs)
    coeff = 2 * np.cos(2 * np.pi * k / n)
    s_prev = s_prev2 = 0.0
    for x in block:
        s = x + coeff * s_prev - s_prev2
        s_prev2, s_prev = s_prev, s
    return s_prev**2 + s_prev2**2 - coeff * s_prev * s_prev2


def goertzel_powers(block: np.ndarray, freqs: tuple[int, ...], fs: int) -> np.ndarray:
    """Same as goertzel_power for several frequencies, vectorized with NumPy."""
    n = len(block)
    k = np.round(n * np.asarray(freqs) / fs)
    coeff = 2 * np.cos(2 * np.pi * k / n)
    s_prev = np.zeros(len(freqs))
    s_prev2 = np.zeros(len(freqs))
    for x in block:
        s = x + coeff * s_prev - s_prev2
        s_prev2, s_prev = s_prev, s
    return s_prev**2 + s_prev2**2 - coeff * s_prev * s_prev2


@dataclass
class DetectorConfig:
    block_ms: float = 25.625        # 205 samples at 8 kHz, the classic choice: bins land close to all 8 tones
    min_tone_power: float = 0.03    # tone power relative to block energy (rejects silence and noise)
    max_twist_db: float = 8.0       # allowed level difference between the row and column tone
    peak_ratio_db: float = 6.0      # strongest tone must beat the runner-up in its group by this much
    min_blocks: int = 2             # a key must be seen in this many blocks in a row


def classify_block(block: np.ndarray, fs: int, cfg: DetectorConfig) -> str | None:
    energy = float(np.sum(block**2))
    if energy < 1e-6:
        return None
    n = len(block)
    # Normalize so a pure sinusoid of the block's full energy gives about 1.0.
    rows = goertzel_powers(block, ROW_FREQS, fs) / (energy * n / 2)
    cols = goertzel_powers(block, COL_FREQS, fs) / (energy * n / 2)
    r, c = int(np.argmax(rows)), int(np.argmax(cols))
    if rows[r] < cfg.min_tone_power or cols[c] < cfg.min_tone_power:
        return None
    twist = 10 * np.log10(rows[r] / cols[c])
    if abs(twist) > cfg.max_twist_db:
        return None
    for group, best in ((rows, r), (cols, c)):
        others = np.delete(group, best)
        if group[best] < others.max() * 10 ** (cfg.peak_ratio_db / 10):
            return None
    return KEYPAD[r][c]


def decode(signal: np.ndarray, fs: int, cfg: DetectorConfig | None = None) -> str:
    """Return the keys found in the signal.

    A key is reported once when it has been seen in `min_blocks` consecutive blocks.
    It can only be reported again after a block with no key (or a different key), so
    "55" needs a short gap between the two presses, exactly as on a real phone line.
    """
    cfg = cfg or DetectorConfig()
    block_len = int(fs * cfg.block_ms / 1000)
    result = []
    current, run, reported = None, 0, False
    for start in range(0, len(signal) - block_len + 1, block_len):
        key = classify_block(signal[start : start + block_len], fs, cfg)
        if key == current:
            run += 1
        else:
            current, run, reported = key, 1, False
        if key is not None and run >= cfg.min_blocks and not reported:
            result.append(key)
            reported = True
    return "".join(result)


def block_powers(signal: np.ndarray, fs: int, block_ms: float = 25.625) -> tuple[np.ndarray, np.ndarray]:
    """Power at the 8 DTMF frequencies for each block (used for plotting)."""
    block_len = int(fs * block_ms / 1000)
    freqs = ROW_FREQS + COL_FREQS
    starts = range(0, len(signal) - block_len + 1, block_len)
    powers = np.array([goertzel_powers(signal[s : s + block_len], freqs, fs) for s in starts])
    times = np.array(list(starts)) / fs
    return times, powers
