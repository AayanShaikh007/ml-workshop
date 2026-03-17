"""
=============================================================
  Driver Drowsiness Detection — Training Script
  IEEE ML Workshop
=============================================================
  Dataset: ismailnasri20/driver-drowsiness-dataset-ddd
  Model  : MobileNetV2 (Transfer Learning)
  Output : models/drowsiness_model.keras
=============================================================
"""

import os
import sys
import pathlib
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

# ─────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────
IMG_SIZE    = (227, 227)
BATCH_SIZE  = 32
EPOCHS      = 15
LEARNING_RATE = 1e-4
DATASET_DIR = pathlib.Path("data/driver-drowsiness-dataset-ddd")
MODEL_PATH  = pathlib.Path("models/drowsiness_model.keras")

# ─────────────────────────────────────────────
#  STEP 1 — Download Dataset
# ─────────────────────────────────────────────
def download_dataset():
    """Download the DDD dataset from Kaggle using kagglehub."""
    print("\n📦 Downloading dataset from Kaggle...")
    try:
        import kagglehub
        path = kagglehub.dataset_download("ismailnasri20/driver-drowsiness-dataset-ddd")
        print(f"   Dataset downloaded to: {path}")
        return pathlib.Path(path)
    except Exception as e:
        print(f"\n❌ Failed to download dataset: {e}")
        print("   Make sure your Kaggle credentials (~/.kaggle/kaggle.json) are set up.")
        print("   See README.md for instructions.")
        sys.exit(1)


def find_data_root(base: pathlib.Path) -> pathlib.Path:
    """Recursively find the folder containing Drowsy/ and Non Drowsy/ directories."""
    for root, dirs, _ in os.walk(base):
        normalized = [d.lower() for d in dirs]
        if "drowsy" in normalized and any("non" in d for d in normalized):
            return pathlib.Path(root)
    raise FileNotFoundError(
        f"Could not find 'Drowsy' and 'Non Drowsy' folders inside {base}.\n"
        "Check the dataset structure manually."
    )


# ─────────────────────────────────────────────
#  STEP 2 — Data Generators
# ─────────────────────────────────────────────
def build_generators(data_root: pathlib.Path):
    """Create train/val/test image data generators with augmentation."""

    print(f"\n📂 Loading images from: {data_root}")

    # Training augmentation
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        validation_split=0.2,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        brightness_range=[0.7, 1.3],
        zoom_range=0.1,
    )

    val_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        validation_split=0.2,
    )

    train_gen = train_datagen.flow_from_directory(
        data_root,
        target_size=IMG_SIZE,
        color_mode="rgb",
        class_mode="binary",
        batch_size=BATCH_SIZE,
        subset="training",
        shuffle=True,
        seed=42,
    )

    val_gen = val_datagen.flow_from_directory(
        data_root,
        target_size=IMG_SIZE,
        color_mode="rgb",
        class_mode="binary",
        batch_size=BATCH_SIZE,
        subset="validation",
        shuffle=False,
        seed=42,
    )

    print(f"   Classes: {train_gen.class_indices}")
    print(f"   Training samples  : {train_gen.samples}")
    print(f"   Validation samples: {val_gen.samples}")

    return train_gen, val_gen


# ─────────────────────────────────────────────
#  STEP 3 — Build Model
# ─────────────────────────────────────────────
def build_model() -> Model:
    """Construct a MobileNetV2-based binary classifier."""

    print("\n🧠 Building model (MobileNetV2 + custom head)...")

    base = MobileNetV2(
        input_shape=(*IMG_SIZE, 3),
        include_top=False,
        weights="imagenet",
    )
    base.trainable = False  # Freeze pretrained weights initially

    inputs = tf.keras.Input(shape=(*IMG_SIZE, 3))
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = Model(inputs, outputs, name="drowsiness_detector")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    model.summary()
    return model


# ─────────────────────────────────────────────
#  STEP 4 — Train
# ─────────────────────────────────────────────
def train(model: Model, train_gen, val_gen):
    """Train the model with callbacks."""

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    callbacks = [
        ModelCheckpoint(
            filepath=str(MODEL_PATH),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            verbose=1,
        ),
    ]

    print(f"\n🚂 Starting training for up to {EPOCHS} epochs...")

    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
        callbacks=callbacks,
    )

    return history


# ─────────────────────────────────────────────
#  STEP 5 — Fine-tune (optional)
# ─────────────────────────────────────────────
def fine_tune(model: Model, train_gen, val_gen):
    """Unfreeze the top layers of MobileNetV2 for fine-tuning."""

    print("\n🔧 Fine-tuning: unfreezing top 30 layers of base model...")
    base = model.layers[1]  # MobileNetV2 layer
    base.trainable = True

    # Freeze all except the last 30 layers
    for layer in base.layers[:-30]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    callbacks = [
        ModelCheckpoint(
            filepath=str(MODEL_PATH),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
    ]

    history_ft = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=5,
        callbacks=callbacks,
    )

    return history_ft


# ─────────────────────────────────────────────
#  STEP 6 — Plot Results
# ─────────────────────────────────────────────
def plot_history(history, title="Training Results"):
    """Plot accuracy and loss curves."""

    acc     = history.history["accuracy"]
    val_acc = history.history["val_accuracy"]
    loss    = history.history["loss"]
    val_loss= history.history["val_loss"]
    epochs  = range(1, len(acc) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(title, fontsize=14, fontweight="bold")

    ax1.plot(epochs, acc, "b-o", label="Train Accuracy")
    ax1.plot(epochs, val_acc, "r-o", label="Val Accuracy")
    ax1.set_title("Accuracy")
    ax1.set_xlabel("Epoch")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, loss, "b-o", label="Train Loss")
    ax2.plot(epochs, val_loss, "r-o", label="Val Loss")
    ax2.set_title("Loss")
    ax2.set_xlabel("Epoch")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = "models/training_curves.png"
    plt.savefig(plot_path, dpi=150)
    print(f"\n📊 Training curves saved to {plot_path}")
    plt.show()


# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("  🚗 Drowsiness Detection — Model Training")
    print("=" * 55)

    # 1. Download or locate dataset
    if not DATASET_DIR.exists():
        kaggle_path = download_dataset()
        data_root = find_data_root(kaggle_path)
    else:
        data_root = find_data_root(DATASET_DIR)

    # 2. Data generators
    train_gen, val_gen = build_generators(data_root)

    # 3. Build model
    model = build_model()

    # 4. Train
    history = train(model, train_gen, val_gen)

    # 5. Fine-tune (optional, comment out if training is slow)
    # history_ft = fine_tune(model, train_gen, val_gen)

    # 6. Plot
    plot_history(history, title="MobileNetV2 — Drowsiness Detection")

    print(f"\n✅ Done! Model saved to: {MODEL_PATH}")
    print("   Run 'python src/detect.py' to test with your webcam.")
