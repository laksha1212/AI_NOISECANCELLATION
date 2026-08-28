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

MODEL_FILE = "output/denoiser_v3.pth"

INPUT_DIR = "data/dataset_split/test/noisy"

OUTPUT_DIR = "output/v3_test"

N_FFT = 512
HOP_LENGTH = 256


# ============================================================
# V3 MODEL
# ============================================================

class TemporalDenoiser(nn.Module):

    def __init__(self, features):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(features * 3, 512),

            nn.ReLU(),

            nn.Linear(512, 256),

            nn.ReLU(),

            nn.Linear(256, features),

            nn.Sigmoid()
        )

    def forward(self, x):

        return self.network(x)


# ============================================================
# LOAD MODEL
# ============================================================

print()
print("==============================================")
print("          LOADING V3 DENOISER")
print("==============================================")

checkpoint = torch.load(
    MODEL_FILE,
    map_location="cpu",
    weights_only=False
)

features = checkpoint["features"]
x_max = checkpoint["x_max"]

if "n_fft" in checkpoint:
    N_FFT = checkpoint["n_fft"]

if "hop_length" in checkpoint:
    HOP_LENGTH = checkpoint["hop_length"]


model = TemporalDenoiser(
    features
)

model.load_state_dict(
    checkpoint["model_state"]
)

model.eval()


print("✓ V3 model loaded")
print("Features :", features)
print("X max    :", x_max)
print("N FFT    :", N_FFT)
print("Hop      :", HOP_LENGTH)


# ============================================================
# OUTPUT DIRECTORY
# ============================================================

Path(OUTPUT_DIR).mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# ENHANCE ONE FILE
# ============================================================

def enhance_audio(input_path, output_path):

    print()
    print("Processing:")
    print(input_path)


    # --------------------------------------------------------
    # LOAD AUDIO
    # --------------------------------------------------------

    audio, _ = librosa.load(
        input_path,
        sr=SAMPLE_RATE,
        mono=True
    )


    # --------------------------------------------------------
    # STFT
    # --------------------------------------------------------

    stft = librosa.stft(
        audio,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )

    magnitude = np.abs(stft)

    phase = np.angle(stft)


    # --------------------------------------------------------
    # TIME × FREQUENCY
    # --------------------------------------------------------

    X = magnitude.T.astype(
        np.float32
    )


    # --------------------------------------------------------
    # NORMALIZE
    # --------------------------------------------------------

    X_norm = X / (
        x_max + 1e-8
    )


    # --------------------------------------------------------
    # CREATE TEMPORAL WINDOWS
    #
    # previous + current + next
    # --------------------------------------------------------

    if len(X_norm) < 3:

        raise RuntimeError(
            "Audio is too short for V3."
        )


    windows = []

    for i in range(
        1,
        len(X_norm) - 1
    ):

        previous_frame = X_norm[i - 1]

        current_frame = X_norm[i]

        next_frame = X_norm[i + 1]


        combined = np.concatenate(
            [
                previous_frame,
                current_frame,
                next_frame
            ]
        )


        windows.append(
            combined
        )


    X_windows = np.asarray(
        windows,
        dtype=np.float32
    )


    # --------------------------------------------------------
    # AI PREDICTION
    # --------------------------------------------------------

    X_tensor = torch.tensor(
        X_windows,
        dtype=torch.float32
    )


    with torch.no_grad():

        predicted_masks = model(
            X_tensor
        ).numpy()


    # --------------------------------------------------------
    # BUILD FULL MASK
    #
    # First and last frames use mask = 1
    # --------------------------------------------------------

    mask = np.ones_like(
        X,
        dtype=np.float32
    )


    mask[1:-1] = predicted_masks


    # --------------------------------------------------------
    # APPLY MASK
    # --------------------------------------------------------

    enhanced_magnitude = (
        magnitude * mask.T
    )


    # --------------------------------------------------------
    # RECONSTRUCT
    # --------------------------------------------------------

    enhanced_stft = (
        enhanced_magnitude *
        np.exp(1j * phase)
    )


    enhanced_audio = librosa.istft(
        enhanced_stft,
        hop_length=HOP_LENGTH,
        length=len(audio)
    )


    # --------------------------------------------------------
    # NORMALIZE SAFELY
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
        output_path,
        enhanced_audio,
        SAMPLE_RATE
    )


    # --------------------------------------------------------
    # DIAGNOSTICS
    # --------------------------------------------------------

    input_rms = np.sqrt(
        np.mean(
            audio ** 2
        )
    )

    output_rms = np.sqrt(
        np.mean(
            enhanced_audio ** 2
        )
    )

    mean_mask = np.mean(mask)

    suppressed = np.mean(
        mask < 0.75
    ) * 100


    print()
    print("----------------------------------------------")
    print("RESULT")
    print("----------------------------------------------")

    print(
        f"Input RMS      : {input_rms:.6f}"
    )

    print(
        f"Output RMS     : {output_rms:.6f}"
    )

    print(
        f"Mean AI mask   : {mean_mask:.4f}"
    )

    print(
        f"Mask < 0.75    : {suppressed:.2f}%"
    )

    print(
        "Saved          :",
        output_path
    )


# ============================================================
# FIND TEST FILES
# ============================================================

test_files = sorted([
    f
    for f in os.listdir(INPUT_DIR)
    if f.lower().endswith(".wav")
])


print()
print("----------------------------------------------")
print("Test files found:", len(test_files))
print("----------------------------------------------")


if len(test_files) == 0:

    raise RuntimeError(
        "No WAV files found in:\n"
        + INPUT_DIR
    )


# ============================================================
# PROCESS TEST FILES
# ============================================================

for i, filename in enumerate(
    test_files,
    start=1
):

    input_path = os.path.join(
        INPUT_DIR,
        filename
    )

    output_filename = (
        "v3_enhanced_" +
        filename
    )

    output_path = os.path.join(
        OUTPUT_DIR,
        output_filename
    )


    print()
    print(
        f"[{i}/{len(test_files)}]"
    )


    try:

        enhance_audio(
            input_path,
            output_path
        )

    except Exception as e:

        print(
            "ERROR:",
            e
        )


# ============================================================
# COMPLETE
# ============================================================

print()
print("==============================================")
print("        V3 AUDIO TEST COMPLETE")
print("==============================================")

print()
print("Enhanced files:")
print(OUTPUT_DIR)
print()