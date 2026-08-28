import os
import shutil
import random

# ============================================================
# PATHS
# ============================================================

SOURCE_NOISY = "data/dataset/noisy"
SOURCE_CLEAN = "data/dataset/clean"

OUTPUT = "data/dataset_split"

# ============================================================
# SETTINGS
# ============================================================

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

random.seed(42)

# ============================================================
# CREATE FOLDERS
# ============================================================

for split in ["train", "validation", "test"]:
    os.makedirs(
        os.path.join(OUTPUT, split, "noisy"),
        exist_ok=True
    )

    os.makedirs(
        os.path.join(OUTPUT, split, "clean"),
        exist_ok=True
    )

# ============================================================
# GET NOISY FILES
# ============================================================

noisy_files = [
    f for f in os.listdir(SOURCE_NOISY)
    if f.lower().endswith(".wav")
]

# Shuffle
random.shuffle(noisy_files)

total = len(noisy_files)

train_end = int(total * TRAIN_RATIO)
val_end = train_end + int(total * VAL_RATIO)

train_files = noisy_files[:train_end]
val_files = noisy_files[train_end:val_end]
test_files = noisy_files[val_end:]

# ============================================================
# COPY FILES
# ============================================================

def copy_dataset(files, split):

    for noisy_file in files:

        # Corresponding clean file
        # Example:
        # sample_00001_xxx.wav
        # ->
        # sample_00001_clean.wav

        sample_id = noisy_file.split("_")[1]

        clean_file = f"sample_{sample_id}_clean.wav"

        noisy_source = os.path.join(
            SOURCE_NOISY,
            noisy_file
        )

        clean_source = os.path.join(
            SOURCE_CLEAN,
            clean_file
        )

        if not os.path.exists(clean_source):

            print(
                "WARNING: Clean file missing:",
                clean_file
            )

            continue

        noisy_destination = os.path.join(
            OUTPUT,
            split,
            "noisy",
            noisy_file
        )

        clean_destination = os.path.join(
            OUTPUT,
            split,
            "clean",
            clean_file
        )

        shutil.copy2(
            noisy_source,
            noisy_destination
        )

        shutil.copy2(
            clean_source,
            clean_destination
        )


# ============================================================
# SPLIT
# ============================================================

print()
print("========================================")
print("       SPLITTING DATASET")
print("========================================")

print("Total:", total)
print("Training:", len(train_files))
print("Validation:", len(val_files))
print("Testing:", len(test_files))

print()

copy_dataset(train_files, "train")
copy_dataset(val_files, "validation")
copy_dataset(test_files, "test")

print()
print("========================================")
print("       SPLIT COMPLETE")
print("========================================")
print()

print("Training data:")
print("data/dataset_split/train/")

print()
print("Validation data:")
print("data/dataset_split/validation/")

print()
print("Testing data:")
print("data/dataset_split/test/")