import torch
import torch.nn as nn
import librosa
import numpy as np

MODEL_FILE = "output/denoiser.pth"

AUDIO_FILE = "output/realtime_test/noisy_live.wav"

SAMPLE_RATE = 16000


class Denoiser(nn.Module):

    def __init__(self, features):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(features, 256),
            nn.ReLU(),

            nn.Linear(256, 256),
            nn.ReLU(),

            nn.Linear(256, features),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.network(x)


# ============================================================
# LOAD MODEL
# ============================================================

checkpoint = torch.load(
    MODEL_FILE,
    map_location="cpu",
    weights_only=False
)

features = checkpoint["features"]
x_max = checkpoint["x_max"]

N_FFT = checkpoint.get("n_fft", 512)
HOP_LENGTH = checkpoint.get("hop_length", 256)

model = Denoiser(features)

model.load_state_dict(
    checkpoint["model_state"]
)

model.eval()


# ============================================================
# LOAD AUDIO
# ============================================================

audio, sr = librosa.load(
    AUDIO_FILE,
    sr=SAMPLE_RATE,
    mono=True
)


# ============================================================
# STFT
# ============================================================

stft = librosa.stft(
    audio,
    n_fft=N_FFT,
    hop_length=HOP_LENGTH
)

magnitude = np.abs(stft)


# ============================================================
# MODEL INPUT
# ============================================================

X = magnitude.T

X = torch.tensor(
    X,
    dtype=torch.float32
)

X = X / (x_max + 1e-8)


# ============================================================
# PREDICT MASK
# ============================================================

with torch.no_grad():

    mask = model(X).numpy()


# ============================================================
# MASK STATISTICS
# ============================================================

print()
print("==============================================")
print("           AI MASK DIAGNOSTIC")
print("==============================================")
print()

print("Mask shape:", mask.shape)

print()

print("Minimum mask :", np.min(mask))

print("Maximum mask :", np.max(mask))

print("Mean mask    :", np.mean(mask))

print("Median mask  :", np.median(mask))

print()

print("Percentage mask > 0.90 :",
      np.mean(mask > 0.90) * 100,
      "%")

print("Percentage mask > 0.75 :",
      np.mean(mask > 0.75) * 100,
      "%")

print("Percentage mask < 0.50 :",
      np.mean(mask < 0.50) * 100,
      "%")

print("Percentage mask < 0.25 :",
      np.mean(mask < 0.25) * 100,
      "%")

print()

print("==============================================")
print("             INTERPRETATION")
print("==============================================")

mean_mask = np.mean(mask)

if mean_mask > 0.95:

    print("❌ Model is almost passing everything through.")
    print("   Mask is extremely close to 1.")

elif mean_mask > 0.85:

    print("⚠ Model is suppressing very little noise.")

elif mean_mask > 0.65:

    print("🟡 Model is performing moderate suppression.")

else:

    print("🟢 Model is applying substantial suppression.")

print()