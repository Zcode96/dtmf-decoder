"""python -m dtmf encode <digits> <out.wav> | decode <in.wav> [--plot out.png]"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from .detector import block_powers, decode
from .tones import COL_FREQS, ROW_FREQS, add_noise, encode, read_wav, write_wav


def plot(signal: np.ndarray, fs: int, path: str, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    times, powers = block_powers(signal, fs)
    freqs = ROW_FREQS + COL_FREQS
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 5), sharex=True, gridspec_kw={"height_ratios": [1, 2]})
    ax1.plot(np.arange(len(signal)) / fs, signal, lw=0.5)
    ax1.set_ylabel("Amplitude")
    ax1.set_title(title)
    db = 10 * np.log10(powers.T / powers.max() + 1e-9)
    im = ax2.imshow(db, aspect="auto", origin="lower", vmin=-40, vmax=0, cmap="viridis",
                    extent=[times[0], times[-1] + (times[1] - times[0] if len(times) > 1 else 0), -0.5, 7.5])
    ax2.set_yticks(range(8), [f"{f} Hz" for f in freqs])
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Goertzel power")
    fig.colorbar(im, ax=ax2, label="dB")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="dtmf", description="Generate and decode DTMF (telephone keypad) tones.")
    sub = p.add_subparsers(dest="command", required=True)
    e = sub.add_parser("encode", help="write a WAV file for a digit string")
    e.add_argument("digits")
    e.add_argument("output")
    e.add_argument("--fs", type=int, default=8000)
    e.add_argument("--snr", type=float, help="add white noise at this SNR in dB")
    e.add_argument("--seed", type=int, default=0)
    d = sub.add_parser("decode", help="find the keys in a WAV file")
    d.add_argument("input")
    d.add_argument("--plot", help="save a chart of the 8 tone powers over time")
    args = p.parse_args(argv)

    if args.command == "encode":
        try:
            signal = encode(args.digits, args.fs)
        except ValueError as err:
            print(f"error: {err}", file=sys.stderr)
            return 1
        if args.snr is not None:
            signal = add_noise(signal, args.snr, np.random.default_rng(args.seed))
        write_wav(args.output, signal, args.fs)
        print(f"Wrote {args.output} ({len(signal) / args.fs:.2f}s at {args.fs} Hz)")
        return 0

    try:
        signal, fs = read_wav(args.input)
    except (OSError, ValueError, EOFError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    keys = decode(signal, fs)
    print(keys if keys else "(no DTMF keys found)")
    if args.plot:
        plot(signal, fs, args.plot, f"Decoded: {keys or '-'}")
    return 0
