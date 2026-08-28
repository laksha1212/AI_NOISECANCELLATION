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

TRAIN_NOISY_DIR = "data/dataset_split/train/noisy"
TRAIN_CLEAN_DIR = "data/dataset_split/train/clean"

VAL_NOISY_DIR = "data/dataset_split/validation/noisy"
VAL_CLEAN_DIR = "data/dataset_split/validation/clean"

MODEL_FILE = "output/denoiser_v2.pth"

EPOCHS = 20
LEARNING_RATE = 0.0005
BATCH_SIZE = 256

N_FFT = 512
HOP_LENGTH = 256

# Number of neighbouring frames
CONTEXT = 1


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
# TEMPORAL DENOISER
# ============================================================

class TemporalDenoiser(nn.Module):

    def __init__(self, features):

        super().__init__()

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
# FIND FILES
# ============================================================

def get_files(folder):

    files = [
        f for f in os.listdir(folder)
        if f.lower().endswith(".wav")
    ]

    files.sort()

    return files


train_files = get_files(TRAIN_NOISY_DIR)
val_files = get_files(VAL_NOISY_DIR)


print()
print("==========================================")
print("       TEMPORAL AI MODEL V2")
print("==========================================")

print("Training files   :", len(train_files))
print("Validation files :", len(val_files))
print()


# ============================================================
# LOAD AUDIO PAIR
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

    length = min(
        len(noisy),
        len(clean)
    )

    noisy = noisy[:length]
    clean = clean[:length]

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

    noisy_mag = np.abs(noisy_stft)
    clean_mag = np.abs(clean_stft)

    # --------------------------------------------------------
    # Better Ideal Ratio Mask
    # --------------------------------------------------------

    noise = noisy_mag - clean_mag

    noise_power = noise ** 2
    clean_power = clean_mag ** 2

    target_mask = np.sqrt(
        clean_power /
        (
            clean_power +
            noise_power +
            1e-8
        )
    )

    target_mask = np.clip(
        target_mask,
        0,
        1
    )

    X = noisy_mag.T
    Y = target_mask.T

    return (
        X.astype(np.float32),
        Y.astype(np.float32)
    )


# ============================================================
# GET FEATURE SIZE
# ============================================================

first_noisy = os.path.join(
    TRAIN_NOISY_DIR,
    train_files[0]
)

sample_id = train_files[0].split("_")[1]

first_clean = os.path.join(
    TRAIN_CLEAN_DIR,
    f"sample_{sample_id}_clean.wav"
)

X_first, Y_first = load_pair(
    first_noisy,
    first_clean
)

features = X_first.shape[1]

print("Frequency features:", features)
print("Temporal input:", features * 3)
print()


# ============================================================
# FIND NORMALIZATION
# ============================================================

print("Finding normalization value...")

X_max = 0.0

for i, noisy_file in enumerate(train_files):

    noisy_path = os.path.join(
        TRAIN_NOISY_DIR,
        noisy_file
    )

    sample_id = noisy_file.split("_")[1]

    clean_file = (
        f"sample_{sample_id}_clean.wav"
    )

    clean_path = os.path.join(
        TRAIN_CLEAN_DIR,
        clean_file
    )

    if not os.path.exists(clean_path):

        continue

    X, Y = load_pair(
        noisy_path,
        clean_path
    )

    current_max = np.max(X)

    if current_max > X_max:

        X_max = current_max

    if (i + 1) % 100 == 0:

        print(
            f"Checked {i + 1}/{len(train_files)}"
        )


print()
print("Global X max:", X_max)
print()


# ============================================================
# CREATE MODEL
# ============================================================

model = TemporalDenoiser(
    features
).to(DEVICE)


# ============================================================
# LOSS
# ============================================================

criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# ============================================================
# CREATE TEMPORAL WINDOWS
# ============================================================

def create_windows(X, Y):

    # X shape:
    # time × frequency

    windows = []
    targets = []

    for i in range(1, len(X) - 1):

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

        windows.append(combined)

        targets.append(Y[i])

    return (
        np.asarray(windows, dtype=np.float32),
        np.asarray(targets, dtype=np.float32)
    )


# ============================================================
# TRAINING
# ============================================================

best_val_loss = float("inf")


for epoch in range(EPOCHS):

    model.train()

    total_train_loss = 0
    train_batches = 0

    np.random.shuffle(train_files)

    for noisy_file in train_files:

        noisy_path = os.path.join(
            TRAIN_NOISY_DIR,
            noisy_file
        )

        sample_id = noisy_file.split("_")[1]

        clean_file = (
            f"sample_{sample_id}_clean.wav"
        )

        clean_path = os.path.join(
            TRAIN_CLEAN_DIR,
            clean_file
        )

        if not os.path.exists(clean_path):

            continue

        X, Y = load_pair(
            noisy_path,
            clean_path
        )

        X = X / (X_max + 1e-8)

        X_windows, Y_targets = create_windows(
            X,
            Y
        )

        # Convert to tensors

        X_tensor = torch.tensor(
            X_windows,
            dtype=torch.float32
        )

        Y_tensor = torch.tensor(
            Y_targets,
            dtype=torch.float32
        )

        # Shuffle frames

        indices = torch.randperm(
            len(X_tensor)
        )

        X_tensor = X_tensor[indices]
        Y_tensor = Y_tensor[indices]

        # Mini batches

        for start in range(
            0,
            len(X_tensor),
            BATCH_SIZE
        ):

            end = start + BATCH_SIZE

            batch_X = X_tensor[start:end].to(DEVICE)

            batch_Y = Y_tensor[start:end].to(DEVICE)

            optimizer.zero_grad()

            prediction = model(batch_X)

            loss = criterion(
                prediction,
                batch_Y
            )

            loss.backward()

            optimizer.step()

            total_train_loss += loss.item()

            train_batches += 1


    train_loss = (
        total_train_loss /
        max(train_batches, 1)
    )


    # ========================================================
    # VALIDATION
    # ========================================================

    model.eval()

    total_val_loss = 0
    val_batches = 0

    with torch.no_grad():

        for noisy_file in val_files:

            noisy_path = os.path.join(
                VAL_NOISY_DIR,
                noisy_file
            )

            sample_id = noisy_file.split("_")[1]

            clean_file = (
                f"sample_{sample_id}_clean.wav"
            )

            clean_path = os.path.join(
                VAL_CLEAN_DIR,
                clean_file
            )

            if not os.path.exists(clean_path):

                continue

            X, Y = load_pair(
                noisy_path,
                clean_path
            )

            X = X / (X_max + 1e-8)

            X_windows, Y_targets = create_windows(
                X,
                Y
            )

            X_tensor = torch.tensor(
                X_windows,
                dtype=torch.float32
            )

            Y_tensor = torch.tensor(
                Y_targets,
                dtype=torch.float32
            )

            for start in range(
                0,
                len(X_tensor),
                BATCH_SIZE
            ):

                end = start + BATCH_SIZE

                batch_X = X_tensor[start:end].to(DEVICE)

                batch_Y = Y_tensor[start:end].to(DEVICE)

                prediction = model(batch_X)

                loss = criterion(
                    prediction,
                    batch_Y
                )

                total_val_loss += loss.item()

                val_batches += 1


    val_loss = (
        total_val_loss /
        max(val_batches, 1)
    )


    print(
        f"Epoch {epoch + 1:02d}/{EPOCHS} | "
        f"Train Loss: {train_loss:.6f} | "
        f"Val Loss: {val_loss:.6f}"
    )


    # ========================================================
    # SAVE BEST MODEL
    # ========================================================

    if val_loss < best_val_loss:

        best_val_loss = val_loss

        Path("output").mkdir(
            exist_ok=True
        )

        torch.save(
            {
                "model_state": model.state_dict(),
                "features": features,
                "x_max": X_max,
                "n_fft": N_FFT,
                "hop_length": HOP_LENGTH
            },
            MODEL_FILE
        )

        print("   ✓ Best V2 model saved!")


print()
print("==========================================")
print("       MODEL V2 TRAINING COMPLETE")
print("==========================================")

print()
print("Best validation loss:", best_val_loss)

print()
print("Model saved to:")
print(MODEL_FILE)