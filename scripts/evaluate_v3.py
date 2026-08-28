import os
import numpy as np
import librosa


# ============================================================
# SETTINGS
# ============================================================

SAMPLE_RATE = 16000

NOISY_DIR = "data/dataset_split/test/noisy"
CLEAN_DIR = "data/dataset_split/test/clean"
ENHANCED_DIR = "output/v3_test"


# ============================================================
# SNR FUNCTION
# ============================================================

def calculate_snr(clean, estimate):

    length = min(len(clean), len(estimate))

    clean = clean[:length]
    estimate = estimate[:length]

    error = clean - estimate

    signal_power = np.mean(clean ** 2)
    error_power = np.mean(error ** 2)

    if error_power < 1e-12:
        return 100.0

    return 10 * np.log10(
        (signal_power + 1e-12) /
        (error_power + 1e-12)
    )


# ============================================================
# FIND CLEAN FILE
# ============================================================

def get_clean_filename(noisy_filename):

    parts = noisy_filename.split("_")

    if len(parts) < 2:
        return None

    sample_id = parts[1]

    return f"sample_{sample_id}_clean.wav"


# ============================================================
# START
# ============================================================

print()
print("==============================================")
print("           V3 OBJECTIVE EVALUATION")
print("==============================================")
print()


noisy_files = sorted([
    f for f in os.listdir(NOISY_DIR)
    if f.lower().endswith(".wav")
])


print("Test noisy files:", len(noisy_files))
print()


noisy_snrs = []
enhanced_snrs = []

processed = 0
skipped = 0


# ============================================================
# EVALUATE
# ============================================================

for filename in noisy_files:

    clean_filename = get_clean_filename(
        filename
    )

    if clean_filename is None:

        skipped += 1
        continue


    noisy_path = os.path.join(
        NOISY_DIR,
        filename
    )

    clean_path = os.path.join(
        CLEAN_DIR,
        clean_filename
    )

    enhanced_filename = (
        "v3_enhanced_" +
        filename
    )

    enhanced_path = os.path.join(
        ENHANCED_DIR,
        enhanced_filename
    )


    if not os.path.exists(clean_path):

        skipped += 1
        continue


    if not os.path.exists(enhanced_path):

        skipped += 1
        continue


    try:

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
        # Noisy SNR
        # ----------------------------------------------------

        noisy_snr = calculate_snr(
            clean,
            noisy
        )


        # ----------------------------------------------------
        # Enhanced SNR
        # ----------------------------------------------------

        enhanced_snr = calculate_snr(
            clean,
            enhanced
        )


        noisy_snrs.append(
            noisy_snr
        )

        enhanced_snrs.append(
            enhanced_snr
        )


        processed += 1


        if processed % 20 == 0:

            print(
                f"Processed "
                f"{processed} files..."
            )


    except Exception as e:

        print(
            "ERROR:",
            filename,
            e
        )

        skipped += 1


# ============================================================
# RESULTS
# ============================================================

if processed == 0:

    raise RuntimeError(
        "No files could be evaluated."
    )


average_noisy_snr = np.mean(
    noisy_snrs
)

average_enhanced_snr = np.mean(
    enhanced_snrs
)


snr_improvement = (
    average_enhanced_snr -
    average_noisy_snr
)


# ============================================================
# MEDIAN
# ============================================================

median_noisy_snr = np.median(
    noisy_snrs
)

median_enhanced_snr = np.median(
    enhanced_snrs
)


# ============================================================
# RESULTS
# ============================================================

print()
print("==============================================")
print("              V3 RESULTS")
print("==============================================")
print()

print(
    f"Files evaluated       : {processed}"
)

print(
    f"Files skipped         : {skipped}"
)

print()

print(
    f"Average noisy SNR     : "
    f"{average_noisy_snr:.2f} dB"
)

print(
    f"Average enhanced SNR  : "
    f"{average_enhanced_snr:.2f} dB"
)

print()

print(
    f"AVERAGE SNR IMPROVEMENT: "
    f"{snr_improvement:+.2f} dB"
)

print()

print(
    f"Median noisy SNR      : "
    f"{median_noisy_snr:.2f} dB"
)

print(
    f"Median enhanced SNR   : "
    f"{median_enhanced_snr:.2f} dB"
)

print()

print("==============================================")
print("             INTERPRETATION")
print("==============================================")
print()


if snr_improvement >= 5:

    print(
        "✓ EXCELLENT improvement"
    )

elif snr_improvement >= 3:

    print(
        "✓ GOOD improvement"
    )

elif snr_improvement >= 1:

    print(
        "✓ SOME improvement"
    )

elif snr_improvement > 0:

    print(
        "⚠ Small improvement"
    )

else:

    print(
        "✗ V3 is not improving average SNR"
    )


print()
print("==============================================")