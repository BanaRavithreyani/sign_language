from __future__ import annotations

import argparse
from pathlib import Path
import sys
import tensorflow as tf

from detection import DATA_DIR, DEFAULT_LABELS_PATH, DEFAULT_MODEL_PATH, MODEL_DIR


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def validate_dataset(data_dir: Path) -> dict[str, int]:
    """Validate that Data/ exists and contains at least two non-empty class folders."""
    if not data_dir.exists():
        raise FileNotFoundError(
            f"Dataset folder not found at '{data_dir}'. "
            "Create subfolders per gesture (e.g., 'backend/Data/Hello/') and add images, "
            "or run 'python data_processing.py'."
        )

    class_counts = {}
    for subdir in sorted(data_dir.iterdir()):
        if not subdir.is_dir():
            continue
        images = [p for p in subdir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
        if images:
            class_counts[subdir.name] = len(images)

    if len(class_counts) < 2:
        raise ValueError(
            f"At least 2 gesture folders with images are required in '{data_dir}'. "
            f"Found {len(class_counts)} valid class folder(s): {list(class_counts.keys())}."
        )

    return class_counts


def build_cnn_model(num_classes: int, input_size: int = 224) -> tf.keras.Model:
    """Build a lightweight CNN classifier for cropped hand images."""
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(input_size, input_size, 3)),
            tf.keras.layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dense(num_classes, activation="softmax"),
        ]
    )
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def normalize_batch(images: tf.Tensor, labels: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
    """Scale pixel values from [0, 255] to [-1, 1] for model training."""
    return (tf.cast(images, tf.float32) / 127.5) - 1.0, labels


def train(
    data_dir: Path = DATA_DIR,
    model_path: Path = DEFAULT_MODEL_PATH,
    labels_path: Path = DEFAULT_LABELS_PATH,
    epochs: int = 15,
    batch_size: int = 16,
    input_size: int = 224,
) -> None:
    """Train the gesture classification model and save keras_model.h5 and labels.txt."""
    if epochs < 1 or batch_size < 1:
        raise ValueError("Both --epochs and --batch-size must be at least 1.")

    class_counts = validate_dataset(data_dir)
    valid_class_names = sorted(class_counts.keys())
    total_images = sum(class_counts.values())
    print("Dataset classes found:")
    for name, count in class_counts.items():
        print(f"  - {name}: {count} images")

    use_validation = total_images >= 10 and all(count >= 2 for count in class_counts.values())

    if use_validation:
        train_ds = tf.keras.utils.image_dataset_from_directory(
            str(data_dir),
            class_names=valid_class_names,
            validation_split=0.2,
            subset="training",
            seed=42,
            image_size=(input_size, input_size),
            batch_size=batch_size,
        )
        val_ds = tf.keras.utils.image_dataset_from_directory(
            str(data_dir),
            class_names=valid_class_names,
            validation_split=0.2,
            subset="validation",
            seed=42,
            image_size=(input_size, input_size),
            batch_size=batch_size,
        )
        class_names = train_ds.class_names
        train_ds = train_ds.map(normalize_batch).prefetch(tf.data.AUTOTUNE)
        val_ds = val_ds.map(normalize_batch).prefetch(tf.data.AUTOTUNE)
    else:
        print("Warning: Very small dataset detected; training without a validation split.")
        train_ds = tf.keras.utils.image_dataset_from_directory(
            str(data_dir),
            class_names=valid_class_names,
            seed=42,
            image_size=(input_size, input_size),
            batch_size=batch_size,
        )
        class_names = train_ds.class_names
        train_ds = train_ds.map(normalize_batch).prefetch(tf.data.AUTOTUNE)
        val_ds = None

    model = build_cnn_model(num_classes=len(class_names), input_size=input_size)
    history = model.fit(train_ds, validation_data=val_ds, epochs=epochs)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save(str(model_path))

    label_lines = [f"{idx} {name}" for idx, name in enumerate(class_names)]
    labels_path.write_text("\n".join(label_lines) + "\n", encoding="utf-8")

    acc_history = history.history.get("accuracy") or history.history.get("acc") or [0.0]
    final_acc = acc_history[-1]
    print(f"\nTraining complete. Final training accuracy: {final_acc:.4f}")
    print(f"Saved model to: {model_path}")
    print(f"Saved labels to: {labels_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Sign Language Detection Keras model.")
    parser.add_argument("--epochs", type=int, default=15, help="Number of training epochs (default: 15)")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size (default: 16)")
    args = parser.parse_args()

    try:
        train(epochs=args.epochs, batch_size=args.batch_size)
    except Exception as exc:
        print(f"Training failed: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
