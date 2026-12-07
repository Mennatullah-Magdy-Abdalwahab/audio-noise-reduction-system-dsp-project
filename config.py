#####################################################################################################
# Purpose: Holds all configuration and settings variables for the entire project in one place
# (such as input source, sample rate, filter cutoff frequencies, IIR order, FIR taps, noise toggle,
# and output/playback options).
#
# - Project rule: All configuration/settings variables MUST be placed in this file only—never hardcode them elsewhere.
#   - Not all variables, only configuration/settings variables eg: sample_rate, cutoff_freq_low, cutoff_freq_high
#   - Other variables are in their own modules

#   INPUT_SOURCE         "file" | "microphone" | "esp32"
#   INPUT_FILE_PATH      path to .wav/.mp3 (used when INPUT_SOURCE == "file")
#   RECORD_DURATION_SEC  seconds to record (microphone / esp32)
#   SAMPLE_RATE          target sample rate in Hz for the whole pipeline
#   ADD_NOISE            True/False
#   NOISE_SNR_DB         desired SNR in dB (lower = noisier)
#   NOISE_SEED           int or None (reproducible noise)
#   MIC_DEVICE           sounddevice device id/name or None
#   ESP32_URL            ESP32 HTTP endpoint (future use)
#   ESP32_SERIAL_PORT    ESP32 serial port (future use)

#####################################################################################################
