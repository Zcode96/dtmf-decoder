# dtmf-decoder

Generates and decodes DTMF tones, the sounds a phone keypad makes. Each key is two sine waves played together, one from a "row" group (697 to 941 Hz) and one from a "column" group (1209 to 1633 Hz). The decoder finds which two are present using the **Goertzel algorithm**, the method used in real telephone equipment.

Written in Python with NumPy. The Goertzel algorithm and the detection logic are implemented from scratch.

![Decoding a phone number](examples/clean.png)

## Why Goertzel instead of an FFT

An FFT of a 205-sample block computes 205 frequency bins. DTMF only needs 8 of them. Goertzel computes a single DFT bin with a short recursion:

```
s[n] = x[n] + 2cos(ω)·s[n−1] − s[n−2]
power = s[N−1]² + s[N−2]² − 2cos(ω)·s[N−1]·s[N−2]
```

That is 8 small loops instead of a full FFT, which is why it suits low-power DSP chips. A test checks that it gives exactly the same value as the matching FFT bin.

## How detection works

The signal is cut into blocks of 205 samples at 8 kHz (about 25.6 ms; the block length scales with the sample rate). That length puts a DFT bin close to all 8 DTMF frequencies. For each block:

1. **Energy check.** The strongest row tone and column tone must each carry a real share of the block's energy, which rejects silence, speech-like noise and hiss.
2. **Twist check.** The row and column tones must be within 8 dB of each other. A real key press has both at similar levels.
3. **Peak check.** In each group the strongest tone must be at least 6 dB above the runner-up, so a block with two row tones is not accepted.
4. **Debounce.** A key must appear in 2 blocks in a row before it is reported, and it is reported once per press. Repeated digits like "555" need a gap between presses, as on a real phone line.

## How to run

Requires Python 3.10+.

```bash
pip install -r requirements.txt

python -m dtmf encode "0911-234-567" number.wav             # dashes and spaces are skipped
python -m dtmf encode "123A456B789C*0#D" noisy.wav --snr 10  # add white noise
python -m dtmf decode number.wav
python -m dtmf decode noisy.wav --plot noisy.png             # chart of the 8 tone powers over time
```

The decoder reads 16-bit PCM WAV files at any sample rate; stereo is mixed to mono. The `examples/` folder has two WAV files and their charts, generated with the commands above.

## Tests

```bash
pip install pytest
pytest -q
```

Tests cover: Goertzel against the FFT, all 16 keys, a full phone number, repeated digits, 10 dB SNR noise, 44.1 kHz audio, short 50 ms tones, rejection of silence, noise, a single tone and too much twist, and a WAV round trip through the CLI.

## Project structure

```
dtmf/tones.py      keypad table, tone generation, noise, WAV read and write
dtmf/detector.py   Goertzel, per-block classification, debounced decoding
dtmf/cli.py        encode and decode commands, plotting
examples/          sample WAV files and charts
```

## Possible next steps

- Decode live from a microphone
- A browser version using the Web Audio API
- Measure detection accuracy against SNR and draw the curve

## License

MIT
