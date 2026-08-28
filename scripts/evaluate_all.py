import numpy as np
import librosa
import os
from pathlib import Path


# ============================================================
# SETTINGS
# ============================================================

SAMPLE_RATE = 16000

CLEAN_DIR = "data/dataset_split/test/clean"
NOISY_DIR = "data/dataset_split/test/noisy"
ENHANCED_DIR = "output/enhanced_test"


# ============================================================
# SNR FUNCTION
# ============================================================

def calculate_snr(clean, signal):

    # Make both signals same length
    length = min(len(clean), len(signal))

    clean = clean[:length]
    signal = signal[:length]

    # Error / noise
    noise = clean - signal

    signal_power = np.mean(clean ** 2)
    noise_power = np.mean(noise ** 2)

    if noise_power < 1e-12:
        return 100.0

    snr = 10 * np.log10(
        signal_power / noise_power
    )

    return snr


# ============================================================
# RMSE FUNCTION
# ============================================================

def calculate_rmse(clean, signal):

    length = min(len(clean), len(signal))

    clean = clean[:length]
    signal = signal[:length]

    error = clean - signal

    rmse = np.sqrt(
        np.mean(error ** 2)
    )

    return rmse


# ============================================================
# LOAD FILE LIST
# ============================================================

clean_files = sorted([
    f for f in os.listdir(CLEAN_DIR)
    if f.lower().endswith(".wav")
])


print()
print("====================================================")
print("        AI SPEECH ENHANCEMENT EVALUATION")
print("====================================================")

print()
print("Clean files:", len(clean_files))


# ============================================================
# STORAGE
# ============================================================

noisy_snr_values = []
enhanced_snr_values = []

noisy_rmse_values = []
enhanced_rmse_values = []


successful = 0


# ============================================================
# PROCESS EVERY TEST FILE
# ============================================================

for i, filename in enumerate(clean_files, start=1):

    clean_path = os.path.join(
        CLEAN_DIR,
        filename
    )

    noisy_path = os.path.join(
        NOISY_DIR,
        filename
    )

    enhanced_filename = "enhanced_" + filename

    enhanced_path = os.path.join(
        ENHANCED_DIR,
        enhanced_filename
    )


    # --------------------------------------------------------
    # CHECK FILES
    # --------------------------------------------------------

    if not os.path.exists(noisy_path):

        print(
            f"[{i}] Missing noisy file: {filename}"
        )

        continue


    if not os.path.exists(enhanced_path):

        print(
            f"[{i}] Missing enhanced file: "
            f"{enhanced_filename}"
        )

        continue


    try:

        # ----------------------------------------------------
        # LOAD AUDIO
        # ----------------------------------------------------

        clean, _ = librosa.load(
            clean_path,
            sr=SAMPLE_RATE,
            mono=True
        )

        noisy, _ = librosa.load(
            noisy_path,
            sr=SAMPLE_RATE,
            mono=True
        )

        enhanced, _ = librosa.load(
            enhanced_path,
            sr=SAMPLE_RATE,
            mono=True
        )


        # ----------------------------------------------------
        # CALCULATE SNR
        # ----------------------------------------------------

        noisy_snr = calculate_snr(
            clean,
            noisy
        )

        enhanced_snr = calculate_snr(
            clean,
            enhanced
        )


        # ----------------------------------------------------
        # CALCULATE RMSE
        # ----------------------------------------------------

        noisy_rmse = calculate_rmse(
            clean,
            noisy
        )

        enhanced_rmse = calculate_rmse(
            clean,
            enhanced
        )


        # ----------------------------------------------------
        # STORE RESULTS
        # ----------------------------------------------------

        noisy_snr_values.append(
            noisy_snr
        )

        enhanced_snr_values.append(
            enhanced_snr
        )

        noisy_rmse_values.append(
            noisy_rmse
        )

        enhanced_rmse_values.append(
            enhanced_rmse
        )


        successful += 1


        print(
            f"[{i}/{len(clean_files)}] "
            f"{filename}"
        )

        print(
            f"      Noisy SNR    : "
            f"{noisy_snr:.2f} dB"
        )

        print(
            f"      Enhanced SNR : "
            f"{enhanced_snr:.2f} dB"
        )

        print(
            f"      Improvement  : "
            f"{enhanced_snr - noisy_snr:.2f} dB"
        )


    except Exception as e:

        print(
            f"[{i}] ERROR: {e}"
        )


# ============================================================
# FINAL RESULTS
# ============================================================

print()
print("====================================================")
print("                 FINAL RESULTS")
print("====================================================")


if successful > 0:

    average_noisy_snr = np.mean(
        noisy_snr_values
    )

    average_enhanced_snr = np.mean(
        enhanced_snr_values
    )

    average_improvement = (
        average_enhanced_snr -
        average_noisy_snr
    )

    average_noisy_rmse = np.mean(
        noisy_rmse_values
    )

    average_enhanced_rmse = np.mean(
        enhanced_rmse_values
    )


    print()
    print(
        f"Test samples evaluated : {successful}"
    )

    print()
    print("---------------- SNR ----------------")

    print(
        f"Average Noisy SNR      : "
        f"{average_noisy_snr:.2f} dB"
    )

    print(
        f"Average Enhanced SNR   : "
        f"{average_enhanced_snr:.2f} dB"
    )

    print(
        f"SNR Improvement       : "
        f"{average_improvement:.2f} dB"
    )

    print()
    print("---------------- RMSE ----------------")

    print(
        f"Average Noisy RMSE     : "
        f"{average_noisy_rmse:.6f}"
    )

    print(
        f"Average Enhanced RMSE  : "
        f"{average_enhanced_rmse:.6f}"
    )


    print()
    print("====================================================")
    print("              EVALUATION COMPLETE")
    print("====================================================")


else:

    print()
    print("No files could be evaluated.")


print()