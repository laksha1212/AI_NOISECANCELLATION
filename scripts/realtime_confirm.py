import torch
import torch.nn as nn
import librosa
import sounddevice as sd
import soundfile as sf
import numpy as np
from pathlib import Path
import time


# ============================================================
#                 PROJECT SETTINGS
# ============================================================

SAMPLE_RATE = 16000

# Total recording time
DURATION = 20

# Audio processing chunk
CHUNK_DURATION = 0.5
CHUNK_SIZE = int(SAMPLE_RATE * CHUNK_DURATION)

# YOUR TRAINED MODEL
MODEL_FILE = "output/denoiser.pth"

# OUTPUT FOLDER
OUTPUT_DIR = Path("output/realtime_test")

# OUTPUT FILES
NOISY_FILE = OUTPUT_DIR / "noisy_live.wav"
ENHANCED_FILE = OUTPUT_DIR / "enhanced_live.wav"

# STFT SETTINGS
N_FFT = 512
HOP_LENGTH = 256


# ============================================================
#                 CREATE OUTPUT FOLDER
# ============================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
#                 MODEL ARCHITECTURE
#       SAME ARCHITECTURE USED IN enhance_audio.py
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
#                 FIND AUDIO DEVICES
# ============================================================

def find_audio_devices():

    devices = sd.query_devices()

    input_device = None
    output_device = None

    print()
    print("==============================================")
    print("              AUDIO DEVICES")
    print("==============================================")

    for i, device in enumerate(devices):

        print(
            f"[{i}] {device['name']} | "
            f"Input: {device['max_input_channels']} | "
            f"Output: {device['max_output_channels']}"
        )

        name = device["name"].lower()

        # Laptop microphone
        if (
            input_device is None
            and device["max_input_channels"] > 0
            and (
                "microphone array" in name
                or "microphone" in name
                or "mic" in name
            )
        ):
            input_device = i

        # AirPods / earbuds
        if (
            output_device is None
            and device["max_output_channels"] > 0
            and (
                "airpods" in name
                or "airpods pro" in name
                or "airdopes" in name
                or "headphones" in name
            )
        ):
            output_device = i

    print()

    # Fallback to Windows default devices
    if input_device is None:

        input_device = sd.default.device[0]

    if output_device is None:

        output_device = sd.default.device[1]

    print("Selected INPUT device:")
    print(
        f"[{input_device}] "
        f"{devices[input_device]['name']}"
    )

    print()

    print("Selected OUTPUT device:")
    print(
        f"[{output_device}] "
        f"{devices[output_device]['name']}"
    )

    print()

    return input_device, output_device


# ============================================================
#                 LOAD TRAINED MODEL
# ============================================================

print()
print("==============================================")
print("       REAL-TIME AI MODEL CONFIRMATION")
print("==============================================")
print()

print("Loading trained model:")
print(MODEL_FILE)
print()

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


print("✓ MODEL LOADED SUCCESSFULLY")
print()
print("Features    :", features)
print("X max       :", x_max)
print("N FFT       :", N_FFT)
print("Hop length  :", HOP_LENGTH)
print()


# ============================================================
#                 ENHANCEMENT FUNCTION
# ============================================================

def enhance_audio_chunk(noisy_audio):

    noisy_audio = np.asarray(
        noisy_audio,
        dtype=np.float32
    ).flatten()


    # --------------------------------------------------------
    # STFT
    # --------------------------------------------------------

    noisy_stft = librosa.stft(
        noisy_audio,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )


    # Magnitude
    noisy_mag = np.abs(
        noisy_stft
    )


    # Phase
    phase = np.angle(
        noisy_stft
    )


    # --------------------------------------------------------
    # PREPARE MODEL INPUT
    # --------------------------------------------------------

    X = noisy_mag.T

    X = torch.tensor(
        X,
        dtype=torch.float32
    )


    # SAME NORMALIZATION USED DURING TRAINING
    X = X / (
        x_max + 1e-8
    )


    # --------------------------------------------------------
    # AI PREDICTION
    # --------------------------------------------------------

    with torch.no_grad():

        predicted_mask = model(X)


    # --------------------------------------------------------
    # APPLY AI MASK
    # --------------------------------------------------------

    mask = predicted_mask.numpy().T

    enhanced_mag = (
        noisy_mag * mask
    )


    # --------------------------------------------------------
    # RECONSTRUCT AUDIO
    # --------------------------------------------------------

    enhanced_stft = (
        enhanced_mag
        * np.exp(1j * phase)
    )


    enhanced_audio = librosa.istft(
        enhanced_stft,
        hop_length=HOP_LENGTH,
        length=len(noisy_audio)
    )


    # --------------------------------------------------------
    # SAFETY LIMIT
    # --------------------------------------------------------

    enhanced_audio = np.clip(
        enhanced_audio,
        -0.99,
        0.99
    )


    return enhanced_audio.astype(
        np.float32
    )


# ============================================================
#                 SELECT AUDIO DEVICES
# ============================================================

INPUT_DEVICE, OUTPUT_DEVICE = find_audio_devices()


# ============================================================
#                 TEST INSTRUCTIONS
# ============================================================

print()
print("==============================================")
print("                 TEST PLAN")
print("==============================================")
print()

print("INPUT  : Laptop microphone")
print("OUTPUT : Your AirPods / Earbuds")
print()

print("20 SECOND TEST")
print()

print("  0 - 5 sec")
print("  → Start background noise")
print("  → Speak normally")
print()

print("  5 - 10 sec")
print("  → Keep background noise")
print("  → Continue speaking")
print()

print("  10 - 15 sec")
print("  → STOP SPEAKING")
print("  → Keep ONLY the noise")
print()

print("  15 - 20 sec")
print("  → Continue background noise")
print("  → Speak normally again")
print()

print("IMPORTANT:")
print("Use AirPods/Earphones to prevent acoustic feedback.")
print()

print("Example speech:")
print()
print('"This is a real time speech enhancement test."')
print()
print('"Artificial intelligence is reducing background noise')
print('while keeping my speech clear."')
print()

input("Press ENTER to start the test...")


# ============================================================
#                 COUNTDOWN
# ============================================================

print()
print("Starting...")
time.sleep(1)

print("3")
time.sleep(1)

print("2")
time.sleep(1)

print("1")
time.sleep(1)

print()
print("🔴 RECORDING STARTED")
print()


# ============================================================
#                 STORAGE
# ============================================================

noisy_chunks = []

enhanced_chunks = []

processing_times = []


# ============================================================
#                 START REAL-TIME AUDIO
# ============================================================

start_time = time.time()

try:

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        blocksize=CHUNK_SIZE,
        device=INPUT_DEVICE
    ) as input_stream:

        with sd.OutputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=CHUNK_SIZE,
            device=OUTPUT_DEVICE
        ) as output_stream:


            while True:

                elapsed = (
                    time.time()
                    - start_time
                )


                # ------------------------------------------------
                # STOP AFTER DURATION
                # ------------------------------------------------

                if elapsed >= DURATION:

                    break


                # ------------------------------------------------
                # READ MICROPHONE
                # ------------------------------------------------

                noisy_chunk, overflowed = (
                    input_stream.read(
                        CHUNK_SIZE
                    )
                )


                noisy_chunk = (
                    noisy_chunk[:, 0]
                    .copy()
                )


                # ------------------------------------------------
                # STORE ORIGINAL MICROPHONE SIGNAL
                # ------------------------------------------------

                noisy_chunks.append(
                    noisy_chunk.copy()
                )


                # ------------------------------------------------
                # AI PROCESSING
                # ------------------------------------------------

                processing_start = (
                    time.perf_counter()
                )


                enhanced_chunk = (
                    enhance_audio_chunk(
                        noisy_chunk
                    )
                )


                processing_time = (
                    time.perf_counter()
                    - processing_start
                ) * 1000


                processing_times.append(
                    processing_time
                )


                # ------------------------------------------------
                # STORE ENHANCED SIGNAL
                # ------------------------------------------------

                enhanced_chunks.append(
                    enhanced_chunk.copy()
                )


                # ------------------------------------------------
                # PLAY THROUGH AIRPODS
                # ------------------------------------------------

                output_stream.write(
                    enhanced_chunk.reshape(
                        -1,
                        1
                    )
                )


                # ------------------------------------------------
                # RMS CALCULATION
                # ------------------------------------------------

                input_rms = np.sqrt(
                    np.mean(
                        noisy_chunk ** 2
                    )
                )


                output_rms = np.sqrt(
                    np.mean(
                        enhanced_chunk ** 2
                    )
                )


                # ------------------------------------------------
                # DISPLAY
                # ------------------------------------------------

                print(
                    f"\r"
                    f"Time: "
                    f"{elapsed:5.1f}/{DURATION}s | "
                    f"Input RMS: "
                    f"{input_rms:.4f} | "
                    f"Output RMS: "
                    f"{output_rms:.4f} | "
                    f"AI: "
                    f"{processing_time:.2f} ms",
                    end="",
                    flush=True
                )


except KeyboardInterrupt:

    print()
    print()
    print("Recording stopped manually.")


except Exception as error:

    print()
    print()
    print("❌ AUDIO ERROR")
    print()
    print(error)
    print()

    raise SystemExit


# ============================================================
#                 COMBINE AUDIO
# ============================================================

print()
print()
print("Processing recorded data...")


if len(noisy_chunks) == 0:

    print()
    print("❌ No microphone data was captured.")

    raise SystemExit


noisy_audio = np.concatenate(
    noisy_chunks
)


enhanced_audio = np.concatenate(
    enhanced_chunks
)


# ============================================================
#                 SAME LENGTH
# ============================================================

length = min(
    len(noisy_audio),
    len(enhanced_audio)
)


noisy_audio = noisy_audio[
    :length
]


enhanced_audio = enhanced_audio[
    :length
]


# ============================================================
#                 FINAL RMS
# ============================================================

final_input_rms = np.sqrt(
    np.mean(
        noisy_audio ** 2
    )
)


final_output_rms = np.sqrt(
    np.mean(
        enhanced_audio ** 2
    )
)


# ============================================================
#                 SAVE NOISY RECORDING
# ============================================================

sf.write(
    str(NOISY_FILE),
    noisy_audio,
    SAMPLE_RATE
)


# ============================================================
#                 SAVE ENHANCED RECORDING
# ============================================================

sf.write(
    str(ENHANCED_FILE),
    enhanced_audio,
    SAMPLE_RATE
)


# ============================================================
#                 FINAL RESULTS
# ============================================================

average_processing = np.mean(
    processing_times
)


actual_duration = (
    length / SAMPLE_RATE
)


print()
print("==============================================")
print("             TEST COMPLETE")
print("==============================================")
print()

print("🎤 ORIGINAL MICROPHONE AUDIO")
print()
print(
    "Saved to:"
)
print(
    f"  {NOISY_FILE}"
)
print(
    f"RMS: {final_input_rms:.6f}"
)

print()

print("🧠 AI ENHANCED AUDIO")
print()
print(
    "Saved to:"
)
print(
    f"  {ENHANCED_FILE}"
)
print(
    f"RMS: {final_output_rms:.6f}"
)

print()

print("Audio duration:")
print(
    f"  {actual_duration:.2f} seconds"
)

print()

print("Average AI processing:")
print(
    f"  {average_processing:.2f} ms"
)

print()

print("==============================================")
print("              FILES CREATED")
print("==============================================")
print()

print(
    "1. output/realtime_test/noisy_live.wav"
)

print(
    "2. output/realtime_test/enhanced_live.wav"
)

print()

print("✓ Test finished successfully.")
print()