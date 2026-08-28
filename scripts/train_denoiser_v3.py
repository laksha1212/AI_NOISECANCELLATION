import torch
import torch.nn as nn
import librosa
import numpy as np
from pathlib import Path
import os


# ============================================================
# SETTINGS
# ============================================================

SAMPLE_RATE = 16000

TRAIN_NOISY = "data/dataset_split/train/noisy"
TRAIN_CLEAN = "data/dataset_split/train/clean"

VAL_NOISY = "data/dataset_split/validation/noisy"
VAL_CLEAN = "data/dataset_split/validation/clean"

MODEL_FILE = "output/denoiser_v3.pth"

EPOCHS = 30
LEARNING_RATE = 0.0005
BATCH_SIZE = 512

N_FFT = 512
HOP_LENGTH = 256

EPS = 1e-8


# ============================================================
# DEVICE
# ============================================================

if torch.cuda.is_available():

    DEVICE = torch.device("cuda")

    print("GPU detected!")
    print("Using:", torch.cuda.get_device_name(0))

else:

    DEVICE = torch.device("cpu")

    print("GPU not detected.")
    print("Using CPU.")


# ============================================================
# TEMPORAL DENOISER V3
# ============================================================

class TemporalDenoiser(nn.Module):

    def __init__(self, features):

        super().__init__()

        # Previous + current + next frame
        input_features = features * 3

        self.network = nn.Sequential(

            nn.Linear(input_features, 512),

            nn.ReLU(),

            nn.Linear(512, 256),

            nn.ReLU(),

            nn.Linear(256, features),

            nn.Sigmoid()
        )

    def forward(self, x):

        return self.network(x)


# ============================================================
# GET WAV FILES
# ============================================================

def get_files(folder):

    return sorted([
        f for f in os.listdir(folder)
        if f.lower().endswith(".wav")
    ])


train_files = get_files(TRAIN_NOISY)
val_files = get_files(VAL_NOISY)


print()
print("==============================================")
print("          TEMPORAL AI DENOISER V3")
print("==============================================")

print()
print("Training noisy files   :", len(train_files))
print("Validation noisy files :", len(val_files))
print()


# ============================================================
# IMPORTANT:
# FIND CORRESPONDING CLEAN FILE
#
# Example:
#
# noisy:
# sample_00002_clean_speech1_bomb_-5dB_v2.wav
#
# clean:
# sample_00002_clean.wav
# ============================================================

def get_clean_filename(noisy_filename):

    parts = noisy_filename.split("_")

    if len(parts) < 2:

        return None

    sample_id = parts[1]

    return f"sample_{sample_id}_clean.wav"


# ============================================================
# CHECK DATASET PAIRING
# ============================================================

print("Checking dataset pairing...")
print()

train_valid_pairs = 0
train_missing_pairs = 0

for filename in train_files:

    clean_filename = get_clean_filename(filename)

    if clean_filename is None:

        train_missing_pairs += 1
        continue

    clean_path = os.path.join(
        TRAIN_CLEAN,
        clean_filename
    )

    if os.path.exists(clean_path):

        train_valid_pairs += 1

    else:

        train_missing_pairs += 1


val_valid_pairs = 0
val_missing_pairs = 0

for filename in val_files:

    clean_filename = get_clean_filename(filename)

    if clean_filename is None:

        val_missing_pairs += 1
        continue

    clean_path = os.path.join(
        VAL_CLEAN,
        clean_filename
    )

    if os.path.exists(clean_path):

        val_valid_pairs += 1

    else:

        val_missing_pairs += 1


print("Training valid pairs   :", train_valid_pairs)
print("Training missing pairs :", train_missing_pairs)

print()

print("Validation valid pairs   :", val_valid_pairs)
print("Validation missing pairs :", val_missing_pairs)

print()


if train_valid_pairs == 0:

    raise RuntimeError(
        "ERROR: ZERO training pairs found. "
        "Check filenames."
    )


if val_valid_pairs == 0:

    raise RuntimeError(
        "ERROR: ZERO validation pairs found. "
        "Check filenames."
    )


# ============================================================
# LOAD ONE CLEAN + NOISY PAIR
# ============================================================

def load_pair(noisy_path, clean_path):

    noisy, _ = librosa.load(
        noisy_path,
        sr=SAMPLE_RATE,
        mono=True
    )

    clean, _ = librosa.load(
        clean_path,
        sr=SAMPLE_RATE,
        mono=True
    )

    # Equal length
    length = min(
        len(noisy),
        len(clean)
    )

    noisy = noisy[:length]

    clean = clean[:length]


    # --------------------------------------------------------
    # STFT
    # --------------------------------------------------------

    noisy_stft = librosa.stft(
        noisy,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )

    clean_stft = librosa.stft(
        clean,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )


    # --------------------------------------------------------
    # Magnitude
    # --------------------------------------------------------

    noisy_mag = np.abs(
        noisy_stft
    )

    clean_mag = np.abs(
        clean_stft
    )


    # --------------------------------------------------------
    # Ideal Ratio Mask
    # --------------------------------------------------------

    target_mask = (
        clean_mag /
        (
            noisy_mag +
            EPS
        )
    )


    target_mask = np.clip(
        target_mask,
        0.0,
        1.0
    )


    # Frequency × time
    # →
    # Time × frequency

    X = noisy_mag.T

    Y = target_mask.T


    return (
        X.astype(np.float32),
        Y.astype(np.float32)
    )


# ============================================================
# CREATE TEMPORAL WINDOWS
# ============================================================

def create_windows(X, Y):

    windows = []

    targets = []

    for i in range(
        1,
        len(X) - 1
    ):

        previous_frame = X[i - 1]

        current_frame = X[i]

        next_frame = X[i + 1]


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

        targets.append(
            Y[i]
        )


    return (
        np.asarray(
            windows,
            dtype=np.float32
        ),

        np.asarray(
            targets,
            dtype=np.float32
        )
    )


# ============================================================
# FIND FEATURE SIZE
# ============================================================

first_noisy = train_files[0]

first_noisy_path = os.path.join(
    TRAIN_NOISY,
    first_noisy
)

first_clean_filename = get_clean_filename(
    first_noisy
)

first_clean_path = os.path.join(
    TRAIN_CLEAN,
    first_clean_filename
)


print("Testing first pair:")
print()

print("Noisy :", first_noisy)

print("Clean :", first_clean_filename)

print()


X_first, Y_first = load_pair(
    first_noisy_path,
    first_clean_path
)


features = X_first.shape[1]


print("STFT frequency features :", features)

print(
    "Temporal input features :",
    features * 3
)

print()


# ============================================================
# FIND GLOBAL NORMALIZATION
# ============================================================

print("==============================================")
print("       FINDING NORMALIZATION VALUE")
print("==============================================")
print()

X_MAX = 0.0


for i, noisy_filename in enumerate(
    train_files
):

    clean_filename = get_clean_filename(
        noisy_filename
    )

    if clean_filename is None:

        continue


    noisy_path = os.path.join(
        TRAIN_NOISY,
        noisy_filename
    )

    clean_path = os.path.join(
        TRAIN_CLEAN,
        clean_filename
    )


    if not os.path.exists(
        clean_path
    ):

        continue


    X, Y = load_pair(
        noisy_path,
        clean_path
    )


    current_max = float(
        np.max(X)
    )


    if current_max > X_MAX:

        X_MAX = current_max


    if (i + 1) % 100 == 0:

        print(
            f"Checked "
            f"{i + 1}/"
            f"{len(train_files)} files"
        )


print()

print("Global X max:", X_MAX)

print()


# ============================================================
# SAFETY CHECK
# ============================================================

if X_MAX <= 0:

    raise RuntimeError(
        "ERROR: X_MAX is zero. "
        "No valid audio data was loaded."
    )


# ============================================================
# CREATE MODEL
# ============================================================

model = TemporalDenoiser(
    features
).to(DEVICE)


# ============================================================
# LOSS
# ============================================================

criterion = nn.SmoothL1Loss()


optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# ============================================================
# TRAINING
# ============================================================

print("==============================================")
print("             STARTING V3 TRAINING")
print("==============================================")
print()


best_val_loss = float("inf")


for epoch in range(
    EPOCHS
):


    # ========================================================
    # TRAIN
    # ========================================================

    model.train()

    total_train_loss = 0.0

    train_batches = 0


    np.random.shuffle(
        train_files
    )


    for noisy_filename in train_files:


        clean_filename = get_clean_filename(
            noisy_filename
        )


        if clean_filename is None:

            continue


        noisy_path = os.path.join(
            TRAIN_NOISY,
            noisy_filename
        )

        clean_path = os.path.join(
            TRAIN_CLEAN,
            clean_filename
        )


        if not os.path.exists(
            clean_path
        ):

            continue


        # Load audio

        X, Y = load_pair(
            noisy_path,
            clean_path
        )


        # Normalize input

        X = X / (
            X_MAX +
            EPS
        )


        # Temporal windows

        X_windows, Y_targets = create_windows(
            X,
            Y
        )


        # Shuffle frames

        indices = np.random.permutation(
            len(X_windows)
        )


        X_windows = X_windows[
            indices
        ]

        Y_targets = Y_targets[
            indices
        ]


        # ----------------------------------------------------
        # MINI-BATCH TRAINING
        # ----------------------------------------------------

        for start in range(
            0,
            len(X_windows),
            BATCH_SIZE
        ):

            end = start + BATCH_SIZE


            batch_X = torch.tensor(
                X_windows[start:end],
                dtype=torch.float32,
                device=DEVICE
            )


            batch_Y = torch.tensor(
                Y_targets[start:end],
                dtype=torch.float32,
                device=DEVICE
            )


            optimizer.zero_grad()


            prediction = model(
                batch_X
            )


            loss = criterion(
                prediction,
                batch_Y
            )


            loss.backward()


            optimizer.step()


            total_train_loss += (
                loss.item()
            )

            train_batches += 1


    train_loss = (
        total_train_loss /
        max(
            train_batches,
            1
        )
    )


    # ========================================================
    # VALIDATION
    # ========================================================

    model.eval()

    total_val_loss = 0.0

    val_batches = 0


    with torch.no_grad():


        for noisy_filename in val_files:


            clean_filename = get_clean_filename(
                noisy_filename
            )


            if clean_filename is None:

                continue


            noisy_path = os.path.join(
                VAL_NOISY,
                noisy_filename
            )

            clean_path = os.path.join(
                VAL_CLEAN,
                clean_filename
            )


            if not os.path.exists(
                clean_path
            ):

                continue


            X, Y = load_pair(
                noisy_path,
                clean_path
            )


            X = X / (
                X_MAX +
                EPS
            )


            X_windows, Y_targets = create_windows(
                X,
                Y
            )


            for start in range(
                0,
                len(X_windows),
                BATCH_SIZE
            ):

                end = start + BATCH_SIZE


                batch_X = torch.tensor(
                    X_windows[start:end],
                    dtype=torch.float32,
                    device=DEVICE
                )


                batch_Y = torch.tensor(
                    Y_targets[start:end],
                    dtype=torch.float32,
                    device=DEVICE
                )


                prediction = model(
                    batch_X
                )


                loss = criterion(
                    prediction,
                    batch_Y
                )


                total_val_loss += (
                    loss.item()
                )

                val_batches += 1


    val_loss = (
        total_val_loss /
        max(
            val_batches,
            1
        )
    )


    # ========================================================
    # PRINT
    # ========================================================

    print(
        f"Epoch "
        f"{epoch + 1:02d}/"
        f"{EPOCHS} | "
        f"Train Loss: "
        f"{train_loss:.6f} | "
        f"Val Loss: "
        f"{val_loss:.6f}"
    )


    # ========================================================
    # SAVE BEST MODEL
    # ========================================================

    if val_loss < best_val_loss:

        best_val_loss = val_loss


        Path(
            "output"
        ).mkdir(
            exist_ok=True
        )


        torch.save(
            {

                "model_state":
                    model.state_dict(),

                "features":
                    features,

                "x_max":
                    X_MAX,

                "n_fft":
                    N_FFT,

                "hop_length":
                    HOP_LENGTH

            },

            MODEL_FILE
        )


        print(
            "       ✓ "
            "BEST V3 MODEL SAVED"
        )


# ============================================================
# COMPLETE
# ============================================================

print()
print("==============================================")
print("          V3 TRAINING COMPLETE")
print("==============================================")
print()

print(
    "Best validation loss:",
    best_val_loss
)

print()

print(
    "Model saved to:",
    MODEL_FILE
)

print()