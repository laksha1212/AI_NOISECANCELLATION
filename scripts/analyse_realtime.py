import numpy as np
import soundfile as sf
from pathlib import Path


# ============================================================
# FILES
# ============================================================

NOISY_FILE = Path("output/realtime_test/noisy_live.wav")
ENHANCED_FILE = Path("output/realtime_test/enhanced_live.wav")

SAMPLE_RATE = 16000


# ============================================================
# LOAD
# ============================================================

noisy, sr1 = sf.read(NOISY_FILE)
enhanced, sr2 = sf.read(ENHANCED_FILE)

if sr1 != SAMPLE_RATE or sr2 != SAMPLE_RATE:
    raise ValueError("Unexpected sample rate")

# Convert stereo to mono if necessary
if noisy.ndim > 1:
    noisy = np.mean(noisy, axis=1)

if enhanced.ndim > 1:
    enhanced = np.mean(enhanced, axis=1)


# Make same length
length = min(len(noisy), len(enhanced))

noisy = noisy[:length]
enhanced = enhanced[:length]


# ============================================================
# RMS FUNCTION
# ============================================================

def rms(x):
    return np.sqrt(np.mean(x ** 2) + 1e-12)


# ============================================================
# TEST SEGMENTS
# ============================================================

# 10–15 seconds = noise only
noise_start = int(10 * SAMPLE_RATE)
noise_end = int(15 * SAMPLE_RATE)

noise_noisy = noisy[noise_start:noise_end]
noise_enhanced = enhanced[noise_start:noise_end]


# Speech + noise sections
speech_noisy = np.concatenate([
    noisy[0:int(10 * SAMPLE_RATE)],
    noisy[int(15 * SAMPLE_RATE):]
])

speech_enhanced = np.concatenate([
    enhanced[0:int(10 * SAMPLE_RATE)],
    enhanced[int(15 * SAMPLE_RATE):]
])


# ============================================================
# RMS VALUES
# ============================================================

input_total_rms = rms(speech_noisy)
output_total_rms = rms(speech_enhanced)

input_noise_rms = rms(noise_noisy)
output_noise_rms = rms(noise_enhanced)


# ============================================================
# ESTIMATE SPEECH RMS
# ============================================================

# Approximate speech component:
# total signal power - noise power

input_speech_power = max(
    input_total_rms ** 2 -
    input_noise_rms ** 2,
    1e-12
)

output_speech_power = max(
    output_total_rms ** 2 -
    output_noise_rms ** 2,
    1e-12
)


# ============================================================
# SNR
# ============================================================

input_snr = 10 * np.log10(
    input_speech_power /
    (input_noise_rms ** 2)
)

output_snr = 10 * np.log10(
    output_speech_power /
    (output_noise_rms ** 2)
)


snr_improvement = output_snr - input_snr


# ============================================================
# NOISE REDUCTION
# ============================================================

noise_reduction = (
    1 -
    output_noise_rms /
    input_noise_rms
) * 100


# ============================================================
# RESULTS
# ============================================================

print()
print("==============================================")
print("       REAL-TIME AUDIO ANALYSIS")
print("==============================================")

print()

print("INPUT / NOISY AUDIO")
print("----------------------------------------------")

print(
    f"Speech+noise RMS : {input_total_rms:.6f}"
)

print(
    f"Noise RMS        : {input_noise_rms:.6f}"
)

print(
    f"Estimated SNR    : {input_snr:.2f} dB"
)


print()

print("OUTPUT / ENHANCED AUDIO")
print("----------------------------------------------")

print(
    f"Speech+noise RMS : {output_total_rms:.6f}"
)

print(
    f"Noise RMS        : {output_noise_rms:.6f}"
)

print(
    f"Estimated SNR    : {output_snr:.2f} dB"
)


print()

print("IMPROVEMENT")
print("----------------------------------------------")

print(
    f"SNR improvement  : {snr_improvement:+.2f} dB"
)

print(
    f"Noise reduction  : {noise_reduction:.2f} %"
)


print()
print("==============================================")
print("              INTERPRETATION")
print("==============================================")

if snr_improvement < 1:

    print("⚠ Very little SNR improvement.")

elif snr_improvement < 3:

    print("🟡 Mild improvement.")

elif snr_improvement < 6:

    print("🟢 Good improvement.")

else:

    print("🟢 Strong improvement.")

print()

