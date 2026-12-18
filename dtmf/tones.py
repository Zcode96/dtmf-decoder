"""DTMF tone table, signal generation and WAV input/output."""

from __future__ import annotations

import wave

import numpy as np

ROW_FREQS = (697, 770, 852, 941)
COL_FREQS = (1209, 1336, 1477, 1633)
KEYPAD = (
    ("1", "2", "3", "A"),
    ("4", "5", "6", "B"),
    ("7", "8", "9", "C"),
    ("*", "0", "#", "D"),
)
KEY_TO_FREQS = {KEYPAD[r][c]: (ROW_FREQS[r], COL_FREQS[c]) for r in range(4) for c in range(4)}


def tone(key: str, duration: float, fs: int, amplitude: float = 0.4) -> np.ndarray:
    low, high = KEY_TO_FREQS[key.upper()]
    t = np.arange(int(duration * fs)) / fs
    return amplitude * (np.sin(2 * np.pi * low * t) + np.sin(2 * np.pi * high * t))


def encode(digits: str, fs: int = 8000, tone_s: float = 0.1, gap_s: float = 0.06) -> np.ndarray:
    """Build the signal for a digit string, e.g. "0911-234-567" (dashes and spaces are skipped)."""
    parts = [np.zeros(int(gap_s * fs))]
    for d in digits:
        if d in " -()":
            continue
        if d.upper() not in KEY_TO_FREQS:
            raise ValueError(f"not a DTMF key: {d!r}")
        parts += [tone(d, tone_s, fs), np.zeros(int(gap_s * fs))]
    return np.concatenate(parts)


def add_noise(signal: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Add white noise so that (power of the tones) / (noise power) = snr_db."""
    active = signal[np.abs(signal) > 0]
    power = np.mean(active**2) if active.size else 1.0
    noise_power = power / 10 ** (snr_db / 10)
    return signal + rng.normal(0, np.sqrt(noise_power), signal.shape)


def write_wav(path: str, signal: np.ndarray, fs: int) -> None:
    peak = np.max(np.abs(signal)) or 1.0
    pcm = np.int16(np.clip(signal / max(peak, 1.0), -1, 1) * 32767)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(fs)
        w.writeframes(pcm.tobytes())


def read_wav(path: str) -> tuple[np.ndarray, int]:
    """Read a 16-bit PCM WAV file. Stereo is mixed down to mono."""
    with wave.open(path, "rb") as w:
        if w.getsampwidth() != 2:
            raise ValueError("only 16-bit PCM WAV files are supported")
        fs, channels = w.getframerate(), w.getnchannels()
        data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float64) / 32768
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    return data, fs
