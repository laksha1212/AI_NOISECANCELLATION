import subprocess
from pathlib import Path

import imageio_ffmpeg
import librosa
import soundfile as sf
import numpy as np


# ============================================================
# FILE LOCATIONS
# ============================================================

speech_file = "data/clean/speech.wav"
noise_mp3 = "data/noise/engine.mp3"

noise_wav = "data/noise/engine_converted.wav"
output_file = "data/mixed/noisy_speech.wav"

sample_rate = 16000


# ============================================================
# STEP 1 — CHECK FILES
# ============================================================

print("Checking files...")

if not Path(speech_file).exists():
    print("❌ Speech file not found:")
    print(speech_file)
    exit()

if not Path(noise_mp3).exists():
    print("❌ Noise file not found:")
    print(noise_mp3)
    exit()

print("✅ Speech file found")
print("✅ Noise MP3 found")


# ============================================================
# STEP 2 — CONVERT MP3 TO WAV
# ============================================================

print("\nConverting helicopter MP3 to WAV...")

ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

command = [
    ffmpeg,
    "-y",
    "-i", noise_mp3,
    "-ar", str(sample_rate),
    "-ac", "1",
    noise_wav
]

subprocess.run(
    command,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL
)

if not Path(noise_wav).exists():
    print("❌ MP3 → WAV conversion failed.")
    exit()

print("✅ Noise converted to WAV")


# ============================================================
# STEP 3 — LOAD SPEECH
# ============================================================

print("\nLoading clean speech...")

speech, _ = librosa.load(
    speech_file,
    sr=sample_rate,
    mono=True
)

print("✅ Speech loaded")


# ============================================================
# STEP 4 — LOAD NOISE
# ============================================================

print("Loading helicopter noise...")

noise, _ = librosa.load(
    noise_wav,
    sr=sample_rate,
    mono=True
)

print("✅ Noise loaded")


# ============================================================
# STEP 5 — MAKE NOISE LONG ENOUGH
# ============================================================

if len(noise) < len(speech):

    repetitions = int(
        np.ceil(len(speech) / len(noise))
    )

    noise = np.tile(
        noise,
        repetitions
    )

noise = noise[:len(speech)]


# ============================================================
# STEP 6 — NORMALIZE
# ============================================================

speech = speech / (
    np.max(np.abs(speech)) + 1e-8
)

noise = noise / (
    np.max(np.abs(noise)) + 1e-8
)


# ============================================================
# STEP 7 — SET SNR
# ============================================================

target_snr_db = 0

speech_power = np.mean(
    speech ** 2
)

noise_power = np.mean(
    noise ** 2
)

target_noise_power = (
    speech_power /
    (10 ** (target_snr_db / 10))
)

noise = noise * np.sqrt(
    target_noise_power /
    (noise_power + 1e-8)
)


# ============================================================
# STEP 8 — MIX SPEECH + NOISE
# ============================================================

print("\nMixing speech + helicopter noise...")

noisy = speech + noise


# ============================================================
# STEP 9 — PREVENT CLIPPING
# ============================================================

max_value = np.max(
    np.abs(noisy)
)

if max_value > 0.99:

    noisy = (
        noisy / max_value
    ) * 0.99


# ============================================================
# STEP 10 — SAVE
# ============================================================

Path("data/mixed").mkdir(
    parents=True,
    exist_ok=True
)

sf.write(
    output_file,
    noisy,
    sample_rate
)


# ============================================================
# DONE
# ============================================================

print()
print("======================================")
print("       ✅ SUCCESS!")
print("======================================")

print(f"Clean speech : {speech_file}")
print(f"Noise        : {noise_mp3}")
print(f"Converted    : {noise_wav}")
print(f"Output       : {output_file}")
print(f"Sample rate  : {sample_rate} Hz")
print(f"SNR          : {target_snr_db} dB")

print("======================================")
print("🎧 Open noisy_speech.wav and listen.")
print("======================================")