import numpy as np
import librosa
import matplotlib.pyplot as plt
from pathlib import Path
import re


# ============================================================
# SETTINGS
# ============================================================

SAMPLE_RATE = 16000

CLEAN_DIR = Path("data/dataset_split/test/clean")
NOISY_DIR = Path("data/dataset_split/test/noisy")
ENHANCED_DIR = Path("output/enhanced_test")

OUTPUT_DIR = Path("output/evaluation")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# FIND SAMPLE NUMBER
# ============================================================

def get_sample_id(filename):

    match = re.search(r"sample_(\d+)", filename)

    if match:
        return match.group(1)

    return None


# ============================================================
# LOAD AUDIO
# ============================================================

def load_audio(path):

    audio, _ = librosa.load(
        path,
        sr=SAMPLE_RATE,
        mono=True
    )

    return audio


# ============================================================
# MATCH FILES
# ============================================================

print()
print("====================================================")
print("       AI SPEECH ENHANCEMENT EVALUATION")
print("====================================================")

print()
print("Searching for matching files...")


clean_files = sorted(
    CLEAN_DIR.glob("*.wav")
)

noisy_files = sorted(
    NOISY_DIR.glob("*.wav")
)

enhanced_files = sorted(
    ENHANCED_DIR.glob("*.wav")
)


print()
print("Clean files    :", len(clean_files))
print("Noisy files    :", len(noisy_files))
print("Enhanced files :", len(enhanced_files))


# ============================================================
# CREATE LOOKUP TABLES
# ============================================================

noisy_lookup = {}

for file in noisy_files:

    sample_id = get_sample_id(file.name)

    if sample_id:

        noisy_lookup[sample_id] = file


enhanced_lookup = {}

for file in enhanced_files:

    sample_id = get_sample_id(file.name)

    if sample_id:

        enhanced_lookup[sample_id] = file


# ============================================================
# METRIC FUNCTIONS
# ============================================================

def calculate_snr(clean, test):

    min_len = min(
        len(clean),
        len(test)
    )

    clean = clean[:min_len]
    test = test[:min_len]

    noise = clean - test

    signal_power = np.mean(clean ** 2)

    noise_power = np.mean(noise ** 2)

    if noise_power == 0:

        return 100.0

    snr = 10 * np.log10(
        signal_power /
        (noise_power + 1e-12)
    )

    return snr


def calculate_rmse(clean, test):

    min_len = min(
        len(clean),
        len(test)
    )

    clean = clean[:min_len]
    test = test[:min_len]

    error = clean - test

    rmse = np.sqrt(
        np.mean(error ** 2)
    )

    return rmse


def calculate_correlation(clean, test):

    min_len = min(
        len(clean),
        len(test)
    )

    clean = clean[:min_len]
    test = test[:min_len]

    if np.std(clean) == 0 or np.std(test) == 0:

        return 0

    correlation = np.corrcoef(
        clean,
        test
    )[0, 1]

    return correlation


# ============================================================
# EVALUATION
# ============================================================

noisy_snr_values = []
enhanced_snr_values = []

noisy_rmse_values = []
enhanced_rmse_values = []

noisy_corr_values = []
enhanced_corr_values = []


results = []


print()
print("====================================================")
print("              EVALUATING TEST DATA")
print("====================================================")


for i, clean_file in enumerate(
    clean_files,
    start=1
):

    sample_id = get_sample_id(
        clean_file.name
    )

    print()
    print(
        f"[{i}/{len(clean_files)}] "
        f"Sample {sample_id}"
    )


    # --------------------------------------------------------
    # FIND NOISY FILE
    # --------------------------------------------------------

    noisy_file = noisy_lookup.get(
        sample_id
    )


    if noisy_file is None:

        print(
            "   ✗ No noisy file found"
        )

        continue


    # --------------------------------------------------------
    # FIND ENHANCED FILE
    # --------------------------------------------------------

    enhanced_file = enhanced_lookup.get(
        sample_id
    )


    if enhanced_file is None:

        print(
            "   ✗ No enhanced file found"
        )

        continue


    print(
        "   Clean   :",
        clean_file.name
    )

    print(
        "   Noisy   :",
        noisy_file.name
    )

    print(
        "   Enhanced:",
        enhanced_file.name
    )


    # --------------------------------------------------------
    # LOAD AUDIO
    # --------------------------------------------------------

    clean = load_audio(
        clean_file
    )

    noisy = load_audio(
        noisy_file
    )

    enhanced = load_audio(
        enhanced_file
    )


    # --------------------------------------------------------
    # SNR
    # --------------------------------------------------------

    noisy_snr = calculate_snr(
        clean,
        noisy
    )

    enhanced_snr = calculate_snr(
        clean,
        enhanced
    )


    improvement = (
        enhanced_snr -
        noisy_snr
    )


    # --------------------------------------------------------
    # RMSE
    # --------------------------------------------------------

    noisy_rmse = calculate_rmse(
        clean,
        noisy
    )

    enhanced_rmse = calculate_rmse(
        clean,
        enhanced
    )


    # --------------------------------------------------------
    # CORRELATION
    # --------------------------------------------------------

    noisy_corr = calculate_correlation(
        clean,
        noisy
    )

    enhanced_corr = calculate_correlation(
        clean,
        enhanced
    )


    print(
        f"   Noisy SNR     : {noisy_snr:.2f} dB"
    )

    print(
        f"   Enhanced SNR  : {enhanced_snr:.2f} dB"
    )

    print(
        f"   Improvement   : {improvement:.2f} dB"
    )


    # --------------------------------------------------------
    # STORE
    # --------------------------------------------------------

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

    noisy_corr_values.append(
        noisy_corr
    )

    enhanced_corr_values.append(
        enhanced_corr
    )


    results.append({

        "sample": sample_id,

        "noisy_snr": noisy_snr,

        "enhanced_snr": enhanced_snr,

        "snr_improvement": improvement,

        "noisy_rmse": noisy_rmse,

        "enhanced_rmse": enhanced_rmse,

        "noisy_correlation": noisy_corr,

        "enhanced_correlation": enhanced_corr

    })


# ============================================================
# FINAL RESULTS
# ============================================================

print()
print()
print("====================================================")
print("                 FINAL RESULTS")
print("====================================================")


if len(results) == 0:

    print()
    print("❌ No files could be evaluated.")
    print()
    print("Check dataset paths:")
    print(CLEAN_DIR)
    print(NOISY_DIR)
    print(ENHANCED_DIR)

    raise SystemExit


# ============================================================
# AVERAGES
# ============================================================

avg_noisy_snr = np.mean(
    noisy_snr_values
)

avg_enhanced_snr = np.mean(
    enhanced_snr_values
)

avg_improvement = (
    avg_enhanced_snr -
    avg_noisy_snr
)


avg_noisy_rmse = np.mean(
    noisy_rmse_values
)

avg_enhanced_rmse = np.mean(
    enhanced_rmse_values
)


avg_noisy_corr = np.mean(
    noisy_corr_values
)

avg_enhanced_corr = np.mean(
    enhanced_corr_values
)


# ============================================================
# DISPLAY
# ============================================================

print()
print("Number of evaluated files:",
      len(results))

print()

print("--------------------------------------------")
print("SNR")
print("--------------------------------------------")

print(
    f"Noisy SNR     : {avg_noisy_snr:.2f} dB"
)

print(
    f"Enhanced SNR  : {avg_enhanced_snr:.2f} dB"
)

print(
    f"SNR Improvement: {avg_improvement:.2f} dB"
)


print()

print("--------------------------------------------")
print("RMSE")
print("--------------------------------------------")

print(
    f"Noisy RMSE    : {avg_noisy_rmse:.6f}"
)

print(
    f"Enhanced RMSE : {avg_enhanced_rmse:.6f}"
)


print()

print("--------------------------------------------")
print("CORRELATION")
print("--------------------------------------------")

print(
    f"Noisy         : {avg_noisy_corr:.4f}"
)

print(
    f"Enhanced      : {avg_enhanced_corr:.4f}"
)


# ============================================================
# SAVE RESULTS
# ============================================================

with open(
    OUTPUT_DIR / "evaluation_results.txt",
    "w"
) as f:

    f.write(
        "AI SPEECH ENHANCEMENT EVALUATION\n"
    )

    f.write(
        "====================================\n\n"
    )

    f.write(
        f"Evaluated files: {len(results)}\n\n"
    )

    f.write(
        f"Noisy SNR: {avg_noisy_snr:.2f} dB\n"
    )

    f.write(
        f"Enhanced SNR: {avg_enhanced_snr:.2f} dB\n"
    )

    f.write(
        f"SNR Improvement: {avg_improvement:.2f} dB\n"
    )

    f.write(
        f"Noisy RMSE: {avg_noisy_rmse:.6f}\n"
    )

    f.write(
        f"Enhanced RMSE: {avg_enhanced_rmse:.6f}\n"
    )

    f.write(
        f"Noisy Correlation: {avg_noisy_corr:.4f}\n"
    )

    f.write(
        f"Enhanced Correlation: {avg_enhanced_corr:.4f}\n"
    )


print()
print("Results saved to:")

print(
    OUTPUT_DIR /
    "evaluation_results.txt"
)

print()
print("====================================================")
print("                  EVALUATION DONE")
print("====================================================")