import os
import random
import numpy as np
import librosa
import soundfile as sf
import csv

# ============================================================
# SETTINGS
# ============================================================

CLEAN_DIR = "data/clean"
NOISE_DIR = "data/noise"

OUTPUT_DIR = "data/dataset"
NOISY_DIR = os.path.join(OUTPUT_DIR, "noisy")
CLEAN_OUT_DIR = os.path.join(OUTPUT_DIR, "clean")

SAMPLE_RATE = 16000

# SNR levels for training
SNR_LEVELS = [-5, 0, 5, 10, 15, 20]

# Number of different random versions
# for each clean + noise + SNR combination
VARIANTS = 3

# Random seed so results are reproducible
random.seed(42)
np.random.seed(42)


# ============================================================
# CREATE FOLDERS
# ============================================================

os.makedirs(NOISY_DIR, exist_ok=True)
os.makedirs(CLEAN_OUT_DIR, exist_ok=True)


# ============================================================
# RMS FUNCTION
# ============================================================

def rms(signal):
    return np.sqrt(np.mean(signal ** 2) + 1e-10)


# ============================================================
# MIX CLEAN SPEECH + NOISE AT GIVEN SNR
# ============================================================

def mix_at_snr(clean, noise, snr_db):

    # Make noise the same length as speech
    if len(noise) < len(clean):

        # Repeat noise until it is long enough
        repeats = int(np.ceil(len(clean) / len(noise)))

        noise = np.tile(noise, repeats)

    # Random starting point
    max_start = len(noise) - len(clean)

    if max_start > 0:
        start = random.randint(0, max_start)
        noise = noise[start:start + len(clean)]
    else:
        noise = noise[:len(clean)]

    # Calculate RMS
    clean_rms = rms(clean)
    noise_rms = rms(noise)

    # Desired noise RMS according to SNR
    desired_noise_rms = clean_rms / (10 ** (snr_db / 20))

    # Scale noise
    noise = noise * (desired_noise_rms / (noise_rms + 1e-10))

    # Mix
    noisy = clean + noise

    # Prevent clipping
    max_value = np.max(np.abs(noisy))

    if max_value > 0.99:
        noisy = noisy / max_value * 0.99

    return noisy.astype(np.float32)


# ============================================================
# GET WAV FILES
# ============================================================

clean_files = [
    f for f in os.listdir(CLEAN_DIR)
    if f.lower().endswith(".wav")
]

noise_files = [
    f for f in os.listdir(NOISE_DIR)
    if f.lower().endswith(".wav")
]

clean_files.sort()
noise_files.sort()


print()
print("========================================")
print("      AI NOISE CANCELLATION DATASET")
print("========================================")
print()

print("Clean speech files:", len(clean_files))
print("Noise files:", len(noise_files))
print("SNR levels:", SNR_LEVELS)
print("Variants:", VARIANTS)

print()


# ============================================================
# METADATA FILE
# ============================================================

metadata_path = os.path.join(OUTPUT_DIR, "metadata.csv")

csv_file = open(
    metadata_path,
    "w",
    newline="",
    encoding="utf-8"
)

writer = csv.writer(csv_file)

writer.writerow([
    "id",
    "clean_file",
    "noise_file",
    "snr_db",
    "noisy_file",
    "clean_target"
])


# ============================================================
# GENERATE DATASET
# ============================================================

counter = 0

for clean_name in clean_files:

    clean_path = os.path.join(
        CLEAN_DIR,
        clean_name
    )

    # Load clean speech
    clean, _ = librosa.load(
        clean_path,
        sr=SAMPLE_RATE,
        mono=True
    )

    # Remove very small signals
    if len(clean) < SAMPLE_RATE:
        print("Skipping short file:", clean_name)
        continue

    print()
    print("----------------------------------------")
    print("Processing:", clean_name)
    print("----------------------------------------")

    for noise_name in noise_files:

        noise_path = os.path.join(
            NOISE_DIR,
            noise_name
        )

        # Load noise
        noise, _ = librosa.load(
            noise_path,
            sr=SAMPLE_RATE,
            mono=True
        )

        if len(noise) == 0:
            continue

        for snr in SNR_LEVELS:

            for variant in range(VARIANTS):

                counter += 1

                # Generate noisy audio
                noisy = mix_at_snr(
                    clean,
                    noise,
                    snr
                )

                # File names
                noisy_filename = (
                    f"sample_{counter:05d}_"
                    f"{os.path.splitext(clean_name)[0]}_"
                    f"{os.path.splitext(noise_name)[0]}_"
                    f"{snr}dB_v{variant + 1}.wav"
                )

                clean_filename = (
                    f"sample_{counter:05d}_"
                    f"clean.wav"
                )

                noisy_path = os.path.join(
                    NOISY_DIR,
                    noisy_filename
                )

                clean_output_path = os.path.join(
                    CLEAN_OUT_DIR,
                    clean_filename
                )

                # Save noisy audio
                sf.write(
                    noisy_path,
                    noisy,
                    SAMPLE_RATE
                )

                # Save corresponding clean audio
                sf.write(
                    clean_output_path,
                    clean,
                    SAMPLE_RATE
                )

                # Save metadata
                writer.writerow([
                    counter,
                    clean_name,
                    noise_name,
                    snr,
                    noisy_filename,
                    clean_filename
                ])

                print(
                    f"Created {counter:04d}: "
                    f"{clean_name} + "
                    f"{noise_name} "
                    f"@ {snr} dB"
                )


csv_file.close()


# ============================================================
# SUMMARY
# ============================================================

print()
print("========================================")
print("       DATASET GENERATION COMPLETE")
print("========================================")
print()

print("Total samples created:", counter)

print()
print("Noisy data:")
print(NOISY_DIR)

print()
print("Clean targets:")
print(CLEAN_OUT_DIR)

print()
print("Metadata:")
print(metadata_path)

print()
print("========================================")