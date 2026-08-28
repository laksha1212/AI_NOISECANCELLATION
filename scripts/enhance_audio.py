import torch
import torch.nn as nn
import librosa
import soundfile as sf
import numpy as np
from pathlib import Path
import os


# ============================================================
# SETTINGS
# ============================================================

SAMPLE_RATE = 16000

# UNSEEN TEST DATA
INPUT_DIR = "data/dataset_split/test/noisy"

# TRAINED AI MODEL
MODEL_FILE = "output/denoiser.pth"

# OUTPUT DIRECTORY
OUTPUT_DIR = "output/enhanced_test"

N_FFT = 512
HOP_LENGTH = 256


# ============================================================
# SAME MODEL ARCHITECTURE USED DURING TRAINING
# ============================================================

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
# LOAD TRAINED MODEL
# ============================================================

print()
print("==============================================")
print("       LOADING TRAINED AI MODEL")
print("==============================================")

checkpoint = torch.load(
    MODEL_FILE,
    map_location="cpu",
    weights_only=False
)

features = checkpoint["features"]
x_max = checkpoint["x_max"]

# Use the same STFT settings saved during training
if "n_fft" in checkpoint:
    N_FFT = checkpoint["n_fft"]

if "hop_length" in checkpoint:
    HOP_LENGTH = checkpoint["hop_length"]


model = Denoiser(features)

model.load_state_dict(
    checkpoint["model_state"]
)

model.eval()

print("AI model loaded successfully")
print("Features:", features)
print("X max:", x_max)
print("N_FFT:", N_FFT)
print("HOP_LENGTH:", HOP_LENGTH)


# ============================================================
# CREATE OUTPUT DIRECTORY
# ============================================================

Path(OUTPUT_DIR).mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# FIND TEST WAV FILES
# ============================================================

test_files = sorted(
    [
        f for f in os.listdir(INPUT_DIR)
        if f.lower().endswith(".wav")
    ]
)


print()
print("==============================================")
print("           TEST DATASET")
print("==============================================")

print("Test files found:", len(test_files))

if len(test_files) == 0:

    print()
    print("ERROR: No WAV files found!")
    print("Check this folder:")
    print(INPUT_DIR)

    raise SystemExit


# ============================================================
# FUNCTION TO ENHANCE ONE FILE
# ============================================================

def enhance_audio(input_file, output_file):

    # --------------------------------------------------------
    # LOAD AUDIO
    # --------------------------------------------------------

    noisy, _ = librosa.load(
        input_file,
        sr=SAMPLE_RATE,
        mono=True
    )


    # --------------------------------------------------------
    # STFT
    # --------------------------------------------------------

    noisy_stft = librosa.stft(
        noisy,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )

    noisy_mag = np.abs(
        noisy_stft
    )

    phase = np.angle(
        noisy_stft
    )


    # --------------------------------------------------------
    # PREPARE INPUT
    # --------------------------------------------------------

    X = noisy_mag.T

    X = torch.tensor(
        X,
        dtype=torch.float32
    )

    X = X / (
        x_max + 1e-8
    )


    # --------------------------------------------------------
    # AI PREDICTION
    # --------------------------------------------------------

    with torch.no_grad():

        predicted_mask = model(X)


    # --------------------------------------------------------
    # APPLY MASK
    # --------------------------------------------------------

    mask = predicted_mask.numpy().T

    enhanced_mag = (
        noisy_mag * mask
    )


    # --------------------------------------------------------
    # RECONSTRUCT AUDIO
    # --------------------------------------------------------

    enhanced_stft = (
        enhanced_mag *
        np.exp(1j * phase)
    )

    enhanced_audio = librosa.istft(
        enhanced_stft,
        hop_length=HOP_LENGTH
    )


    # --------------------------------------------------------
    # NORMALIZE
    # --------------------------------------------------------

    max_value = np.max(
        np.abs(enhanced_audio)
    )

    if max_value > 0.99:

        enhanced_audio = (
            enhanced_audio /
            max_value
        ) * 0.99


    # --------------------------------------------------------
    # SAVE
    # --------------------------------------------------------

    sf.write(
        output_file,
        enhanced_audio,
        SAMPLE_RATE
    )


# ============================================================
# PROCESS ALL TEST FILES
# ============================================================

print()
print("==============================================")
print("       STARTING AI ENHANCEMENT")
print("==============================================")
print()


successful = 0


for i, filename in enumerate(test_files, start=1):

    input_path = os.path.join(
        INPUT_DIR,
        filename
    )

    # Keep original filename
    output_filename = (
        "enhanced_" + filename
    )

    output_path = os.path.join(
        OUTPUT_DIR,
        output_filename
    )


    print(
        f"[{i}/{len(test_files)}] "
        f"Enhancing: {filename}"
    )


    try:

        enhance_audio(
            input_path,
            output_path
        )

        successful += 1

        print(
            "       ✓ Saved:",
            output_filename
        )

    except Exception as e:

        print(
            "       ✗ ERROR:",
            e
        )


# ============================================================
# COMPLETE
# ============================================================

print()
print("==============================================")
print("       AI ENHANCEMENT COMPLETE")
print("==============================================")

print()
print(
    "Total test files:",
    len(test_files)
)

print(
    "Successfully enhanced:",
    successful
)

print()
print(
    "Enhanced files are located at:"
)

print(
    OUTPUT_DIR
)

print()
print("==============================================")