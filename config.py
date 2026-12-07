#####################################################################################################
# Purpose: Holds all configuration and settings variables for the entire project in one place
# (such as input source, sample rate, filter cutoff frequencies, IIR order, FIR taps, noise toggle,
# and output/playback options).
#
# - Project rule: All configuration/settings variables MUST be placed in this file only—never hardcode them elsewhere.
#   - Not all variables, only configuration/settings variables eg: sample_rate, cutoff_freq_low, cutoff_freq_high
#   - Other variables are in their own modules
INPUT_SOURCE = "file"          # "file" | "microphone" | "esp32"
INPUT_FILE_PATH = "audio/sample.wav"   # .wav or .mp3 (used when INPUT_SOURCE == "file")
RECORD_DURATION_SEC = 5.0      # microphone / esp32 recording length
SAMPLE_RATE = 44100            # target sample rate for the whole pipeline (Hz)
ADD_NOISE = True               # add Gaussian noise to the clean audio
NOISE_SNR_DB = 10.0            # desired SNR in dB (lower = noisier)
NOISE_SEED = None              # int for reproducible noise, None for random
MIC_DEVICE = None              # sounddevice device id/name, None = default
ESP32_URL = None               # future use, e.g. "http://192.168.1.50/audio"
ESP32_SERIAL_PORT = None       # future use, e.g. "COM3"
#####################################################################################################
