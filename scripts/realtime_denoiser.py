import sounddevice as sd
import numpy as np

RATE = 16000
DURATION = 5
MIC_DEVICE = 1

print("Speak normally into your laptop microphone...")
print("Recording for 5 seconds...")

audio = sd.rec(
    int(RATE * DURATION),
    samplerate=RATE,
    channels=1,
    dtype="float32",
    device=MIC_DEVICE
)

sd.wait()

audio = audio.flatten()

rms = np.sqrt(np.mean(audio ** 2))
peak = np.max(np.abs(audio))

print("\n========== MICROPHONE TEST ==========")
print("Samples :", len(audio))
print("RMS     :", rms)
print("Peak    :", peak)
print("====================================")