"""
ZENTRIX AI Audio Intelligence - Sample Library Manager
Manages curated defence noise audio demonstration presets for SIH Round 2 evaluations.
"""

import os
import shutil
import glob

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLES_DIR = os.path.join(BASE_DIR, "frontend", "samples")
DATASET_TEST_DIR = os.path.join(BASE_DIR, "data", "dataset_split", "test")

os.makedirs(SAMPLES_DIR, exist_ok=True)

# Curated Presets
CURATED_PRESETS = [
    {
        "id": "gunshot_artillery",
        "title": "Gunshot & Explosion Fire",
        "category": "Defence Impulsive Noise",
        "noisy_pattern": "*explosion_gun*5dB*.wav",
        "description": "Tactical gunfire and impulse blasts with voice communication at +5 dB SNR.",
        "icon": "crosshair"
    },
    {
        "id": "helicopter_rotor",
        "title": "Helicopter Rotor Flight",
        "category": "Aviation Harmonic Noise",
        "noisy_pattern": "*helicopter*0dB*.wav",
        "description": "Low-frequency heavy rotor blade modulation at 0 dB SNR.",
        "icon": "wind"
    },
    {
        "id": "military_engine",
        "title": "Military Vehicle / Tank Engine",
        "category": "Armoured Vehicle Noise",
        "noisy_pattern": "*engine_converted*5dB*.wav",
        "description": "Diesel armoured vehicle engine rumble and track vibrations at +5 dB SNR.",
        "icon": "truck"
    },
    {
        "id": "battlefield_warfare",
        "title": "Heavy Battlefield Warfare",
        "category": "Combat Environmental Noise",
        "noisy_pattern": "*warefare*-5dB*.wav",
        "description": "High-intensity combined combat zone warfare at severe -5 dB SNR.",
        "icon": "shield-alert"
    },
    {
        "id": "rocket_missile",
        "title": "Missile / Rocket Propulsion",
        "category": "Propulsion Noise",
        "noisy_pattern": "*rocket*5dB*.wav",
        "description": "Continuous high-thrust propulsion noise during tactical launch.",
        "icon": "zap"
    },
    {
        "id": "bomb_artillery",
        "title": "Artillery Bomb Strike",
        "category": "Heavy Ballistic Noise",
        "noisy_pattern": "*bomb*5dB*.wav",
        "description": "High-energy shockwave artillery detonation near communication radio.",
        "icon": "bomb"
    }
]


def ensure_samples_populated():
    """Populates the sample directory with noisy and clean pairs from the test dataset."""
    noisy_dir = os.path.join(DATASET_TEST_DIR, "noisy")
    clean_dir = os.path.join(DATASET_TEST_DIR, "clean")

    if not os.path.exists(noisy_dir):
        return

    for preset in CURATED_PRESETS:
        pid = preset["id"]
        pattern = preset["noisy_pattern"]
        matched_noisy = glob.glob(os.path.join(noisy_dir, pattern))

        if matched_noisy:
            src_noisy = matched_noisy[0]
            fname = os.path.basename(src_noisy)
            sample_id = fname.split("_")[1]
            src_clean = os.path.join(clean_dir, f"sample_{sample_id}_clean.wav")

            dst_noisy = os.path.join(SAMPLES_DIR, f"{pid}_noisy.wav")
            dst_clean = os.path.join(SAMPLES_DIR, f"{pid}_clean.wav")

            if not os.path.exists(dst_noisy):
                shutil.copy2(src_noisy, dst_noisy)
            if os.path.exists(src_clean) and not os.path.exists(dst_clean):
                shutil.copy2(src_clean, dst_clean)


def get_available_samples() -> list:
    """Returns metadata for all available demonstration samples."""
    ensure_samples_populated()
    results = []

    for p in CURATED_PRESETS:
        pid = p["id"]
        noisy_rel = f"/samples/{pid}_noisy.wav"
        clean_rel = f"/samples/{pid}_clean.wav"
        noisy_path = os.path.join(SAMPLES_DIR, f"{pid}_noisy.wav")
        clean_path = os.path.join(SAMPLES_DIR, f"{pid}_clean.wav")

        if os.path.exists(noisy_path):
            results.append({
                "id": pid,
                "title": p["title"],
                "category": p["category"],
                "description": p["description"],
                "icon": p["icon"],
                "noisy_url": noisy_rel,
                "clean_url": clean_rel if os.path.exists(clean_path) else None,
                "noisy_file_path": noisy_path,
                "clean_file_path": clean_path if os.path.exists(clean_path) else None
            })

    return results
