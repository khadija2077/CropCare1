
import random
import shutil
from pathlib import Path

# Chemin du dataset original Kaggle
SOURCE_DIR = Path(r"C:\Users\khadi\Downloads\PlantVillage\color")

# Destination dans notre projet CropCare
DEST_DIR = Path("data/raw")

# Nombre d'images par classe
IMAGES_PER_CLASS = 400

# Graine aléatoire pour reproduire la sélection
RANDOM_SEED = 42

# Classes choisies
CLASSES = {
    "Tomato___Bacterial_spot": "Bacterial_Spot",
    "Tomato___Early_blight": "Early_Blight",
    "Tomato___healthy": "Healthy",
    "Tomato___Late_blight": "Late_Blight"
}

# Extensions des images acceptées
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

random.seed(RANDOM_SEED)

# Vérifier que la source existe
if not SOURCE_DIR.exists():
    raise FileNotFoundError(f"Dataset introuvable : {SOURCE_DIR}")

# Éviter d'écraser un dataset déjà préparé
if DEST_DIR.exists() and any(DEST_DIR.iterdir()):
    raise FileExistsError(
        "Le dossier data/raw n'est pas vide. "
        "Vérifie son contenu avant de relancer."
    )

total = 0

for original_class, new_class in CLASSES.items():

    source_class = SOURCE_DIR / original_class

    if not source_class.exists():
        raise FileNotFoundError(f"Classe introuvable : {source_class}")

    images = [
        file for file in source_class.iterdir()
        if file.is_file() and file.suffix.lower() in EXTENSIONS
    ]

    if len(images) < IMAGES_PER_CLASS:
        raise ValueError(f"Pas assez d'images dans {original_class}")

    # Sélection aléatoire reproductible
    selected_images = random.sample(images, IMAGES_PER_CLASS)

    # Créer le dossier de destination
    destination_class = DEST_DIR / new_class
    destination_class.mkdir(parents=True, exist_ok=True)

    # Copier les images sélectionnées
    for image in selected_images:
        shutil.copy2(image, destination_class / image.name)

    total += len(selected_images)

    print(f"{new_class}: {len(selected_images)} images copiées")

print("--------------------------------")
print(f"Total des images sélectionnées : {total}")
print("Préparation du dataset terminée !")
