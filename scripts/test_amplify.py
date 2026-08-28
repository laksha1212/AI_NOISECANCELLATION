import soundfile as sf
import numpy as np

input_file = "output/realtime_test/enhanced_live.wav"
output_file = "output/realtime_test/enhanced_amplified.wav"

audio, sr = sf.read(input_file)

print("Original:")
print("Min:", audio.min())
print("Max:", audio.max())
print("RMS:", np.sqrt(np.mean(audio ** 2)))

# Convert stereo to mono if necessary
if audio.ndim > 1:
    audio = np.mean(audio, axis=1)

# Normalize safely
peak = np.max(np.abs(audio))

if peak > 0:
    audio = audio / peak

# Reduce slightly from maximum to avoid clipping
audio = audio * 0.8

sf.write(output_file, audio, sr)

print("\nAmplified file created:")
print(output_file)
print("New peak:", np.max(np.abs(audio)))
print("New RMS:", np.sqrt(np.mean(audio ** 2)))