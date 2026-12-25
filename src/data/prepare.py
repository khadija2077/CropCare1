

import random
import shutil
from pathlib import Path

SOURCE_DIR = Path("data/raw")
DEST_DIR = Path("data/processed")

RANDOM_SEED = 42

random.seed(RANDOM_SEED)

# Supprimer les anciens résultats
if DEST_DIR.exists():
    shutil.rmtree(DEST_DIR)

for class_dir in SOURCE_DIR.iterdir():

    if not class_dir.is_dir():
        continue

    images = [
        image for image in class_dir.iterdir()
        if image.is_file()
    ]

    random.shuffle(images)

    total = len(images)

    train_end = int(total * 0.70)
    val_end = int(total * 0.85)

    splits = {
        "train": images[:train_end],
        "validation": images[train_end:val_end],
        "test": images[val_end:]
    }

    for split_name, split_images in splits.items():

        output_dir = DEST_DIR / split_name / class_dir.name
        output_dir.mkdir(parents=True, exist_ok=True)

        for image in split_images:
            shutil.copy2(image, output_dir / image.name)

        print(f"{class_dir.name} - {split_name}: {len(split_images)} images")

print("Dataset preparation completed!")
