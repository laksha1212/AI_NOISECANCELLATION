import torch
import torch.nn as nn
import librosa
import sounddevice as sd
import soundfile as sf
import numpy as np
import time
from pathlib import Path


# ============================================================
# SETTINGS
# ============================================================

SAMPLE_RATE = 16000

DURATION = 20                 # seconds
CHUNK_DURATION = 0.5          # seconds
CHUNK_SIZE = int(SAMPLE_RATE * CHUNK_DURATION)

MODEL_FILE = "output/denoiser.pth"

OUTPUT_DIR = Path("output/realtime_test")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

NOISY_FILE = OUTPUT_DIR / "noisy_live.wav"
ENHANCED_FILE = OUTPUT_DIR / "enhanced_live.wav"


# ============================================================
# MODEL SETTINGS
# ============================================================

N_FFT = 512
HOP_LENGTH = 256


# ============================================================
# SAME MODEL ARCHITECTURE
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
# LOAD MODEL
# ============================================================

print()
print("==============================================")
print("       REAL-TIME RECORDING TEST")
print("==============================================")

print("\nLoading trained model...")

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


model = Denoiser(features)

model.load_state_dict(
    checkpoint["model_state"]
)

model.eval()


print("Model loaded successfully!")
print("Features    :", features)
print("X max       :", x_max)
print("N FFT       :", N_FFT)
print("Hop length  :", HOP_LENGTH)
print()


# ============================================================
# ENHANCEMENT FUNCTION
# ============================================================

def enhance_chunk(noisy_audio):

    noisy_audio = np.asarray(
        noisy_audio,
        dtype=np.float32
    ).flatten()


    # STFT
    noisy_stft = librosa.stft(
        noisy_audio,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )

    noisy_mag = np.abs(noisy_stft)

    phase = np.angle(noisy_stft)


    # Model input
    X = noisy_mag.T

    X = torch.tensor(
        X,
        dtype=torch.float32
    )

    X = X / (
        x_max + 1e-8
    )


    # AI inference
    with torch.no_grad():

        predicted_mask = model(X)


    # Apply mask
    mask = predicted_mask.numpy().T

    enhanced_mag = noisy_mag * mask


    # Reconstruct
    enhanced_stft = (
        enhanced_mag *
        np.exp(1j * phase)
    )

    enhanced_audio = librosa.istft(
        enhanced_stft,
        hop_length=HOP_LENGTH,
        length=len(noisy_audio)
    )


    # Prevent clipping
    enhanced_audio = np.clip(
        enhanced_audio,
        -0.99,
        0.99
    )


    return enhanced_audio.astype(
        np.float32
    )


# ============================================================
# START RECORDING
# ============================================================

print("==============================================")
print("       RECORDING CONFIGURATION")
print("==============================================")

print()
print("Duration :", DURATION, "seconds")
print("Chunk    :", CHUNK_DURATION, "seconds")
print("Sample rate:", SAMPLE_RATE)
print()

print("Use your earbuds/headphones for OUTPUT.")
print()
print("TEST SEQUENCE:")
print()
print("0 - 5 sec   : Speech + noise")
print("5 - 10 sec  : Speech + noise")
print("10 - 15 sec : Noise ONLY")
print("15 - 20 sec : Speech + noise")
print()

input("Press ENTER when you are ready...")

print()
print("Starting in 3...")
time.sleep(1)

print("2...")
time.sleep(1)

print("1...")
time.sleep(1)

print()
print("🔴 RECORDING STARTED")
print()


# ============================================================
# STORAGE
# ============================================================

all_noisy = []
all_enhanced = []

processing_times = []


# ============================================================
# AUDIO STREAM
# ============================================================

try:

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        blocksize=CHUNK_SIZE
    ) as input_stream:

        with sd.OutputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=CHUNK_SIZE
        ) as output_stream:


            start_time = time.time()

            chunk_number = 0


            while time.time() - start_time < DURATION:

                # ------------------------------------------------
                # Capture microphone
                # ------------------------------------------------

                noisy_chunk, overflowed = input_stream.read(
                    CHUNK_SIZE
                )

                noisy_chunk = noisy_chunk[:, 0]


                # ------------------------------------------------
                # Save noisy input
                # ------------------------------------------------

                all_noisy.append(
                    noisy_chunk.copy()
                )


                # ------------------------------------------------
                # AI enhancement
                # ------------------------------------------------

                inference_start = time.perf_counter()

                enhanced_chunk = enhance_chunk(
                    noisy_chunk
                )

                inference_time = (
                    time.perf_counter()
                    - inference_start
                ) * 1000


                processing_times.append(
                    inference_time
                )


                # ------------------------------------------------
                # Save enhanced output
                # ------------------------------------------------

                all_enhanced.append(
                    enhanced_chunk.copy()
                )


                # ------------------------------------------------
                # Play enhanced speech
                # ------------------------------------------------

                output_stream.write(
                    enhanced_chunk.reshape(-1, 1)
                )


                # ------------------------------------------------
                # Display information
                # ------------------------------------------------

                input_rms = np.sqrt(
                    np.mean(noisy_chunk ** 2)
                )

                output_rms = np.sqrt(
                    np.mean(enhanced_chunk ** 2)
                )


                elapsed = time.time() - start_time

                chunk_number += 1


                print(
                    f"\r"
                    f"Time: {elapsed:5.1f}s / {DURATION}s | "
                    f"Input RMS: {input_rms:.4f} | "
                    f"Output RMS: {output_rms:.4f} | "
                    f"AI: {inference_time:.1f} ms",
                    end=""
                )


except KeyboardInterrupt:

    print()
    print("\nRecording stopped manually.")


# ============================================================
# COMBINE AUDIO
# ============================================================

print()
print()
print("Saving recordings...")


noisy_audio = np.concatenate(
    all_noisy
)

enhanced_audio = np.concatenate(
    all_enhanced
)


# ============================================================
# SAVE WAV FILES
# ============================================================

sf.write(
    NOISY_FILE,
    noisy_audio,
    SAMPLE_RATE
)

sf.write(
    ENHANCED_FILE,
    enhanced_audio,
    SAMPLE_RATE
)


# ============================================================
# FINAL INFORMATION
# ============================================================

average_processing = np.mean(
    processing_times
)

print()
print("==============================================")
print("          RECORDING COMPLETE")
print("==============================================")

print()
print("Noisy recording:")
print(NOISY_FILE)

print()
print("Enhanced recording:")
print(ENHANCED_FILE)

print()
print(
    f"Average AI processing: "
    f"{average_processing:.2f} ms"
)

print()
print("==============================================")