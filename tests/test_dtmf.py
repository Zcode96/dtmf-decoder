import numpy as np
import pytest

from dtmf.cli import main
from dtmf.detector import DetectorConfig, classify_block, decode, goertzel_power, goertzel_powers
from dtmf.tones import KEY_TO_FREQS, add_noise, encode, read_wav, tone, write_wav

FS = 8000


def test_goertzel_equals_fft_bin():
    rng = np.random.default_rng(0)
    block = rng.normal(size=205)
    k = round(205 * 770 / FS)
    fft_power = np.abs(np.fft.fft(block)[k]) ** 2
    assert goertzel_power(block, 770, FS) == pytest.approx(fft_power, rel=1e-9)
    assert goertzel_powers(block, (770, 1336), FS)[0] == pytest.approx(fft_power, rel=1e-9)


@pytest.mark.parametrize("key", list(KEY_TO_FREQS))
def test_every_key_is_classified(key):
    assert classify_block(tone(key, 0.05, FS)[:205], FS, DetectorConfig()) == key


def test_decodes_a_phone_number():
    assert decode(encode("0911-234-567"), FS) == "0911234567"


def test_repeated_digits_need_and_get_separate_presses():
    assert decode(encode("555"), FS) == "555"


def test_decodes_with_noise():
    rng = np.random.default_rng(1)
    noisy = add_noise(encode("123A456B789C*0#D"), snr_db=10, rng=rng)
    assert decode(noisy, FS) == "123A456B789C*0#D"


def test_works_at_44_1_khz():
    assert decode(encode("8642", fs=44100), 44100) == "8642"


def test_short_tones_still_decode():
    # ITU guidance: tones of 40 ms or more should be accepted.
    assert decode(encode("147", tone_s=0.05, gap_s=0.05), FS) == "147"


def test_silence_and_noise_give_nothing():
    rng = np.random.default_rng(2)
    assert decode(np.zeros(FS), FS) == ""
    assert decode(rng.normal(0, 0.3, FS), FS) == ""


def test_single_tone_is_not_a_key():
    t = np.arange(FS) / FS
    assert decode(0.5 * np.sin(2 * np.pi * 697 * t), FS) == ""


def test_too_much_twist_is_rejected():
    t = np.arange(205) / FS
    low, high = KEY_TO_FREQS["5"]
    lopsided = np.sin(2 * np.pi * low * t) + 0.2 * np.sin(2 * np.pi * high * t)  # 14 dB apart
    assert classify_block(lopsided, FS, DetectorConfig()) is None


def test_invalid_key_raises():
    with pytest.raises(ValueError):
        encode("12x")


def test_wav_round_trip_and_cli(tmp_path, capsys):
    path = tmp_path / "num.wav"
    write_wav(str(path), encode("2580"), FS)
    signal, fs = read_wav(str(path))
    assert fs == FS and decode(signal, fs) == "2580"
    assert main(["decode", str(path)]) == 0
    assert capsys.readouterr().out.strip() == "2580"
    assert main(["encode", "99#", str(tmp_path / "b.wav"), "--snr", "15"]) == 0
