import torch
import torch.nn as nn
import librosa
import numpy as np
from pathlib import Path
from torch.utils.data import DataLoader, TensorDataset
import os

# ============================================================
# SETTINGS
# ============================================================

SAMPLE_RATE = 16000

# New dataset locations
TRAIN_NOISY_DIR = "data/dataset_split/train/noisy"
TRAIN_CLEAN_DIR = "data/dataset_split/train/clean"

VAL_NOISY_DIR = "data/dataset_split/validation/noisy"
VAL_CLEAN_DIR = "data/dataset_split/validation/clean"

MODEL_FILE = "output/denoiser.pth"

EPOCHS = 30
LEARNING_RATE = 0.001

BATCH_SIZE = 512

N_FFT = 512
HOP_LENGTH = 256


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
# NEURAL NETWORK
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
# FIND DATASET FILES
# ============================================================

def get_files(noisy_dir):

    files = [
        f for f in os.listdir(noisy_dir)
        if f.lower().endswith(".wav")
    ]

    files.sort()

    return files


train_files = get_files(TRAIN_NOISY_DIR)
val_files = get_files(VAL_NOISY_DIR)


print()
print("==========================================")
print("       MULTI-DATASET AI TRAINING")
print("==========================================")

print()
print("Training files   :", len(train_files))
print("Validation files :", len(val_files))

print()


# ============================================================
# FUNCTION TO LOAD ONE AUDIO PAIR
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

    # Make equal length
    length = min(
        len(noisy),
        len(clean)
    )

    noisy = noisy[:length]
    clean = clean[:length]

    # STFT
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

    # Magnitude
    noisy_mag = np.abs(noisy_stft)
    clean_mag = np.abs(clean_stft)

    # Target mask
    target_mask = (
        clean_mag /
        (noisy_mag + 1e-8)
    )

    # Limit mask between 0 and 1
    target_mask = np.clip(
        target_mask,
        0,
        1
    )

    # Frequency × time
    # →
    # Time × frequency

    X = noisy_mag.T
    Y = target_mask.T

    return X.astype(np.float32), Y.astype(np.float32)


# ============================================================
# FIND INPUT SIZE
# ============================================================

first_noisy = os.path.join(
    TRAIN_NOISY_DIR,
    train_files[0]
)

first_clean = os.path.join(
    TRAIN_CLEAN_DIR,
    f"sample_{train_files[0].split('_')[1]}_clean.wav"
)

X_first, Y_first = load_pair(
    first_noisy,
    first_clean
)

features = X_first.shape[1]

print("STFT features:", features)

print()


# ============================================================
# FIND GLOBAL NORMALIZATION VALUE
# ============================================================

print("Finding input normalization value...")

X_max = 0.0

for i, noisy_file in enumerate(train_files):

    noisy_path = os.path.join(
        TRAIN_NOISY_DIR,
        noisy_file
    )

    sample_id = noisy_file.split("_")[1]

    clean_file = f"sample_{sample_id}_clean.wav"

    clean_path = os.path.join(
        TRAIN_CLEAN_DIR,
        clean_file
    )

    if not os.path.exists(clean_path):

        print(
            "WARNING: Missing clean file:",
            clean_file
        )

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
            f"Checked {i + 1}/{len(train_files)} files"
        )


print()
print("Global X max:", X_max)
print()


# ============================================================
# CREATE MODEL
# ============================================================

model = Denoiser(
    features
).to(DEVICE)


# ============================================================
# LOSS + OPTIMIZER
# ============================================================

criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# ============================================================
# TRAINING
# ============================================================

print("==========================================")
print("           STARTING TRAINING")
print("==========================================")
print()

best_val_loss = float("inf")


for epoch in range(EPOCHS):

    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    model.train()

    total_train_loss = 0.0
    total_train_batches = 0

    # Shuffle files every epoch
    np.random.shuffle(train_files)

    for file_index, noisy_file in enumerate(train_files):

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

        # Load pair
        X, Y = load_pair(
            noisy_path,
            clean_path
        )

        # Normalize
        X = X / (X_max + 1e-8)

        # Convert to tensors
        X = torch.tensor(
            X,
            dtype=torch.float32
        )

        Y = torch.tensor(
            Y,
            dtype=torch.float32
        )

        # Dataset
        dataset = TensorDataset(
            X,
            Y
        )

        loader = DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=True
        )

        # Train on batches
        for batch_X, batch_Y in loader:

            batch_X = batch_X.to(DEVICE)
            batch_Y = batch_Y.to(DEVICE)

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

            total_train_loss += loss.item()

            total_train_batches += 1


    # --------------------------------------------------------
    # TRAINING LOSS
    # --------------------------------------------------------

    train_loss = (
        total_train_loss /
        max(total_train_batches, 1)
    )


    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    model.eval()

    total_val_loss = 0.0
    total_val_batches = 0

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

            X = torch.tensor(
                X,
                dtype=torch.float32
            )

            Y = torch.tensor(
                Y,
                dtype=torch.float32
            )

            dataset = TensorDataset(
                X,
                Y
            )

            loader = DataLoader(
                dataset,
                batch_size=BATCH_SIZE,
                shuffle=False
            )

            for batch_X, batch_Y in loader:

                batch_X = batch_X.to(DEVICE)
                batch_Y = batch_Y.to(DEVICE)

                prediction = model(
                    batch_X
                )

                loss = criterion(
                    prediction,
                    batch_Y
                )

                total_val_loss += loss.item()

                total_val_batches += 1


    val_loss = (
        total_val_loss /
        max(total_val_batches, 1)
    )


    # --------------------------------------------------------
    # PRINT RESULTS
    # --------------------------------------------------------

    print(
        f"Epoch {epoch + 1:02d}/{EPOCHS} | "
        f"Train Loss: {train_loss:.6f} | "
        f"Val Loss: {val_loss:.6f}"
    )


    # --------------------------------------------------------
    # SAVE BEST MODEL
    # --------------------------------------------------------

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

        print(
            "   ✓ Best model saved!"
        )


# ============================================================
# COMPLETE
# ============================================================

print()
print("==========================================")
print("       AI TRAINING COMPLETE")
print("==========================================")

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