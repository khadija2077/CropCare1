
import json
from pathlib import Path

import tensorflow as tf
from tensorflow.keras import layers, models

# Configuration
IMAGE_SIZE = (128, 128)
BATCH_SIZE = 16
EPOCHS = 5
SEED = 42

TRAIN_DIR = "data/processed/train"
VAL_DIR = "data/processed/validation"

# Charger les données d'entraînement
train_dataset = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    seed=SEED
)

# Charger les données de validation
val_dataset = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    seed=SEED
)

class_names = train_dataset.class_names
print("Classes :", class_names)

# Normalisation des images
normalization_layer = layers.Rescaling(1./255)

train_dataset = train_dataset.map(
    lambda x, y: (normalization_layer(x), y)
)

val_dataset = val_dataset.map(
    lambda x, y: (normalization_layer(x), y)
)

# Création du modèle CNN
model = models.Sequential([
    layers.Input(shape=(128, 128, 3)),

    layers.Conv2D(32, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dense(len(class_names), activation="softmax")
])

# Compilation
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Entraînement
history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=EPOCHS
)

# Sauvegarder le modèle
Path("models").mkdir(parents=True, exist_ok=True)
model.save("models/cropcare.keras")

# Sauvegarder les métriques
Path("reports").mkdir(parents=True, exist_ok=True)

metrics = {
    "train_accuracy": float(history.history["accuracy"][-1]),
    "validation_accuracy": float(history.history["val_accuracy"][-1]),
    "train_loss": float(history.history["loss"][-1]),
    "validation_loss": float(history.history["val_loss"][-1])
}

with open("reports/metrics.json", "w") as file:
    json.dump(metrics, file, indent=4)

print("Entraînement terminé !")
print("Modèle sauvegardé dans models/cropcare.keras")
print("Métriques sauvegardées dans reports/metrics.json")
