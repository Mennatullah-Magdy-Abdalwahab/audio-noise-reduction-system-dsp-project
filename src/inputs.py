#####################################################################################################
# Menna
# Purpose: Handles audio input acquisition (loading `.wav`/audio files, recording from a laptop microphone,
# or streaming from an ESP32) and preprocessing (stereo-to-mono conversion, float32 normalization to [-1.0, 1.0],
# and sample-rate matching/resampling).
#
# Notes:
# - In Python, a `.py` file is a module: you can define functions directly in this file without wrapping them in a class.
# - Read all settings (file paths, target sample rate, recording duration, etc.) from `config.py` instead of hardcoding them.
#   - Not all variables, only configuration/settings variables eg: sample_rate, cutoff_freq_low, cutoff_freq_high
#   - Other variables are in their own modules
# - Keep `requirements.txt` updated: add any third-party Python dependencies you use here to `requirements.txt`
#   (ignoring this will break the whole project for other teammates with `ModuleNotFoundError`).
#####################################################################################################
"""
src/inputs.py
=============
Input stage of the Audio Noise Reduction System.

Responsibilities
----------------
1. Get raw audio from ONE of these sources (chosen in config.py):
      - a local file (.wav / .mp3)
      - the laptop microphone
      - an ESP32 microphone (stub / interface only, for now)
2. Preprocess it: stereo -> mono, float32, normalized to [-1, 1], resampled.
3. Optionally add Gaussian noise at a chosen SNR (in dB).

Every loader returns the SAME format:  (audio_data, sample_rate)
so the rest of the pipeline never needs to know where the audio came from.

Final output of the entry point (`acquire_and_prepare_audio`):
    (clean_audio, noisy_audio, sample_rate)
    - clean_audio / noisy_audio: 1D np.float32 arrays in [-1.0, 1.0]
    - sample_rate: int (Hz)

Dependencies: numpy, scipy, soundfile, sounddevice  (all already in requirements.txt)
NOTE about .mp3: soundfile >= 0.12.0 can read mp3 because its bundled
libsndfile (>= 1.1) supports it. If your version is older, run:
    pip install --upgrade soundfile

Useful links
------------
- NumPy random Generator : https://numpy.org/doc/stable/reference/random/generator.html
- SciPy resample_poly     : https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.resample_poly.html
- python-soundfile        : https://python-soundfile.readthedocs.io/
- python-sounddevice      : https://python-sounddevice.readthedocs.io/
- SNR (Wikipedia)         : https://en.wikipedia.org/wiki/Signal-to-noise_ratio
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import soundfile as sf
import sounddevice as sd
from scipy.signal import resample_poly

import config  # all settings live in config.py (see list at the bottom of this file)


# ---------------------------------------------------------------------------
# Config helper
# ---------------------------------------------------------------------------
# These are ONLY safe fallbacks used when a variable is missing from config.py.
# The real values must be set in config.py. Nothing else in this file hardcodes settings.
_FALLBACKS = {
    "INPUT_SOURCE": "file",         # "file" | "microphone" | "esp32"
    "INPUT_FILE_PATH": None,        # path to .wav / .mp3
    "RECORD_DURATION_SEC": 5.0,     # used by microphone and ESP32 modes
    "SAMPLE_RATE": 44100,           # target sample rate for the whole pipeline
    "ADD_NOISE": True,              # add Gaussian noise to the clean audio?
    "NOISE_SNR_DB": 10.0,           # desired signal-to-noise ratio in dB
    "NOISE_SEED": None,             # int for reproducible noise, None for random
    "MIC_DEVICE": None,             # sounddevice device id/name, None = system default
    "ESP32_URL": None,              # e.g. "http://192.168.1.50/audio" (future use)
    "ESP32_SERIAL_PORT": None,      # e.g. "COM3" or "/dev/ttyUSB0" (future use)
}


def _cfg(name: str):
    """Read a setting from config.py, falling back to a safe default if missing."""
    return getattr(config, name, _FALLBACKS[name])


# ---------------------------------------------------------------------------
# 1) Sources
# ---------------------------------------------------------------------------
def load_audio_file(file_path: str) -> Tuple[np.ndarray, int]:
    """
    Load a .wav or .mp3 file.

    Returns
    -------
    (audio, sample_rate)
        audio has shape (n_samples,) for mono or (n_samples, n_channels) for
        multi-channel files, dtype float32. Mono conversion happens later in
        `preprocess_audio`.
    """
    if not file_path:
        raise ValueError("INPUT_FILE_PATH is not set in config.py.")

    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")

    ext = path.suffix.lower()
    if ext not in (".wav", ".mp3"):
        raise ValueError(f"Unsupported file type '{ext}'. Use .wav or .mp3.")

    try:
        # dtype='float32' makes soundfile scale integer PCM (e.g. int16)
        # to floats in [-1.0, 1.0] automatically.
        audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    except Exception as exc:
        if ext == ".mp3":
            raise RuntimeError(
                "Could not read the .mp3 file. MP3 needs soundfile >= 0.12.0 "
                "(libsndfile >= 1.1). Try: pip install --upgrade soundfile"
            ) from exc
        raise

    return audio, int(sr)


def record_from_microphone(
    duration_sec: float,
    sample_rate: int,
    device: Optional[object] = None,
) -> Tuple[np.ndarray, int]:
    """
    Record audio from the laptop microphone (blocking call).

    Parameters
    ----------
    duration_sec : how long to record, in seconds.
    sample_rate  : recording sample rate in Hz (recorded directly at the
                   target rate, so no resampling is needed afterwards).
    device       : sounddevice input device id/name, or None for the default.
                   Run `python -m sounddevice` to list devices.

    Returns
    -------
    (audio, sample_rate) with audio shaped (n_samples,), float32.
    """
    if duration_sec <= 0:
        raise ValueError("RECORD_DURATION_SEC must be > 0.")

    n_samples = int(round(duration_sec * sample_rate))
    print(f"[inputs] Recording {duration_sec:.1f}s from microphone ... speak now!")

    recording = sd.rec(
        frames=n_samples,
        samplerate=sample_rate,
        channels=1,          # mono directly from the mic
        dtype="float32",
        device=device,
    )
    sd.wait()                # wait until the recording is finished
    print("[inputs] Recording finished.")

    return recording[:, 0], int(sample_rate)


def get_esp32_audio(
    duration_sec: float,
    sample_rate: int,
    url: Optional[str] = None,
    serial_port: Optional[str] = None,
) -> Tuple[np.ndarray, int]:
    """
    PLACEHOLDER: get audio from an ESP32 microphone (e.g. I2S MEMS mic like INMP441).

    Must return the same format as every other source:
        (audio_data, sample_rate)
    where audio_data is a 1D numpy array (any numeric dtype; `preprocess_audio`
    converts it to normalized float32 afterwards) and sample_rate is the
    ESP32's REAL sampling rate in Hz (it will be resampled later if needed).

    Parameters
    ----------
    duration_sec : how many seconds of audio to capture.
    sample_rate  : sample rate the ESP32 is (or should be) configured to use.
    url          : ESP32 HTTP/Wi-Fi endpoint (config.ESP32_URL).
    serial_port  : ESP32 serial port (config.ESP32_SERIAL_PORT).

    TODO (choose ONE transport and implement it here):
      - Wi-Fi / HTTP : request raw PCM bytes (e.g. with urllib.request, from
                       the standard library), then
                       np.frombuffer(data, dtype=np.int16).
      - Serial (UART): read bytes with pyserial (extra package -> add to
                       requirements.txt), then np.frombuffer(...) the same way.
      - Remember: 16-bit PCM from the ESP32 -> divide by 32768.0 to get
        [-1, 1] (or just return int16 and let preprocess_audio do it).
    """
    raise NotImplementedError(
        "ESP32 input is not implemented yet. Implement get_esp32_audio() in "
        "src/inputs.py (Wi-Fi/HTTP or Serial) or set INPUT_SOURCE to "
        "'file' or 'microphone' in config.py."
    )


# ---------------------------------------------------------------------------
# 2) Preprocessing
# ---------------------------------------------------------------------------
def preprocess_audio(
    audio: np.ndarray,
    original_sr: int,
    target_sr: int,
) -> Tuple[np.ndarray, int]:
    """
    Convert raw audio into the format the whole pipeline expects:
        1D, float32, peak-normalized to [-1.0, 1.0], at `target_sr`.

    Steps
    -----
    1. Integer PCM -> float (scaled into [-1, 1]).
    2. Stereo -> mono by averaging the channels.
    3. Resample from `original_sr` to `target_sr` if they differ.
    4. Peak-normalize so the loudest sample is exactly +/-1.0 (prevents
       clipping later and gives every file a consistent level).
    """
    audio = np.asarray(audio)

    # --- 1) Integer -> float ------------------------------------------------
    # e.g. int16 samples range from -32768..32767; dividing by 32768 maps to [-1, 1).
    if np.issubdtype(audio.dtype, np.integer):
        max_val = float(np.iinfo(audio.dtype).max) + 1.0
        audio = audio.astype(np.float32) / max_val
    else:
        audio = audio.astype(np.float32)

    # --- 2) Stereo -> mono --------------------------------------------------
    # Shape (n_samples, n_channels): average across channels (axis=1).
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    elif audio.ndim != 1:
        raise ValueError(f"Unexpected audio shape {audio.shape}; expected 1D or 2D.")

    # --- 3) Resample --------------------------------------------------------
    # resample_poly(x, up, down) changes the rate by the ratio up/down.
    # Dividing both by their GCD keeps the ratio small (e.g. 44100 -> 16000
    # becomes up=160, down=441), which is faster and more accurate.
    if int(original_sr) != int(target_sr):
        g = math.gcd(int(target_sr), int(original_sr))
        audio = resample_poly(audio, int(target_sr) // g, int(original_sr) // g)
        audio = audio.astype(np.float32)

    # --- 4) Peak normalization ---------------------------------------------
    # Divide by the largest absolute value so max |x| == 1.0.
    # The `peak > 0` check avoids dividing by zero for pure silence.
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 0.0:
        audio = audio / peak

    return audio.astype(np.float32), int(target_sr)


# ---------------------------------------------------------------------------
# 3) Noise
# ---------------------------------------------------------------------------
def add_gaussian_noise(
    clean_audio: np.ndarray,
    snr_db: float,
    seed: Optional[int] = None,
) -> np.ndarray:
    """
    Add white Gaussian noise so the result has the requested SNR (in dB).

    SNR math
    --------
        SNR_dB      = 10 * log10(P_signal / P_noise)
        P_noise     = P_signal / 10^(SNR_dB / 10)
        noise std   = sqrt(P_noise)
    where P_signal = mean(x^2) is the average power of the clean signal.
    Lower SNR -> louder noise (0 dB = noise as strong as the signal).

    Note: the returned array is NOT clipped or re-normalized here; the entry
    point scales clean and noisy together afterwards so the SNR stays correct.
    """
    clean = np.asarray(clean_audio, dtype=np.float32)

    signal_power = float(np.mean(clean ** 2))
    if signal_power == 0.0:
        return clean.copy()  # silence: nothing sensible to scale noise against

    noise_power = signal_power / (10.0 ** (snr_db / 10.0))
    noise_std = math.sqrt(noise_power)

    rng = np.random.default_rng(seed)  # seed makes the noise reproducible
    noise = rng.normal(loc=0.0, scale=noise_std, size=clean.shape)

    return (clean + noise).astype(np.float32)


# ---------------------------------------------------------------------------
# 4) Main entry point (called from main.py)
# ---------------------------------------------------------------------------
def acquire_and_prepare_audio() -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Read settings from config.py, get audio from the chosen source,
    preprocess it, and (optionally) add Gaussian noise.

    Returns
    -------
    (clean_audio, noisy_audio, sample_rate)
        Both arrays are 1D np.float32 in [-1.0, 1.0].
        If ADD_NOISE is False, noisy_audio is just a copy of clean_audio.
    """
    source = str(_cfg("INPUT_SOURCE")).lower()
    target_sr = int(_cfg("SAMPLE_RATE"))
    duration = float(_cfg("RECORD_DURATION_SEC"))

    # --- Pick the source ----------------------------------------------------
    if source == "file":
        raw, sr = load_audio_file(_cfg("INPUT_FILE_PATH"))
    elif source == "microphone":
        raw, sr = record_from_microphone(duration, target_sr, _cfg("MIC_DEVICE"))
    elif source == "esp32":
        raw, sr = get_esp32_audio(
            duration, target_sr, _cfg("ESP32_URL"), _cfg("ESP32_SERIAL_PORT")
        )
    else:
        raise ValueError(
            f"Unknown INPUT_SOURCE '{source}'. Use 'file', 'microphone' or 'esp32'."
        )

    # --- Preprocess ---------------------------------------------------------
    clean, sr = preprocess_audio(raw, sr, target_sr)

    # --- Noise --------------------------------------------------------------
    if _cfg("ADD_NOISE"):
        noisy = add_gaussian_noise(clean, float(_cfg("NOISE_SNR_DB")), _cfg("NOISE_SEED"))

        # Adding noise can push samples beyond +/-1. Divide BOTH signals by the
        # same factor: this prevents clipping while keeping the SNR unchanged
        # (a common scale factor cancels out in the power ratio).
        peak = float(np.max(np.abs(noisy))) if noisy.size else 0.0
        if peak > 1.0:
            clean = (clean / peak).astype(np.float32)
            noisy = (noisy / peak).astype(np.float32)
    else:
        noisy = clean.copy()

    print(
        f"[inputs] source={source} | sr={sr} Hz | samples={clean.size} | "
        f"duration={clean.size / sr:.2f}s | noise={'on' if _cfg('ADD_NOISE') else 'off'}"
    )
    return clean, noisy, sr
