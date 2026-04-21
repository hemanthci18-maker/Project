"""Training, evaluation plotting, and prediction entrypoint for banana ripeness CNN."""

import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from model import build_model


DATASET_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "dataset")
MODEL_OUTPUT_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "banana_model.h5")
CLASS_NAMES = ["raw", "semi_ripe", "ripe", "over_ripe"]


def load_data(dataset_dir=DATASET_DIR):
    """Load training and validation data from the dataset directory."""
    datagen = ImageDataGenerator(rescale=1.0 / 255.0, validation_split=0.2)

    train_data = datagen.flow_from_directory(
        dataset_dir,
        target_size=(128, 128),
        batch_size=32,
        class_mode="categorical",
        subset="training",
        shuffle=True,
    )

    val_data = datagen.flow_from_directory(
        dataset_dir,
        target_size=(128, 128),
        batch_size=32,
        class_mode="categorical",
        subset="validation",
        shuffle=False,
    )

    return train_data, val_data


def plot_accuracy(history):
    """Plot training and validation accuracy across epochs."""
    plt.figure(figsize=(8, 5))
    plt.plot(history.history["accuracy"], label="Training Accuracy")
    plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
    plt.title("Training vs Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.show()


def advisory(stage):
    """Return advisory text based on predicted banana ripeness stage."""
    if stage == "raw":
        return "Keep in warm place. Not ready to eat."
    if stage == "semi_ripe":
        return "Will ripen soon. Good for storage."
    if stage == "ripe":
        return "Ready to eat. Best taste now!"
    if stage == "over_ripe":
        return "Use for smoothies or baking."
    return "No advisory available."


def predict_image(image_path, model):
    """Predict banana ripeness class for a single image and print stage/confidence."""
    image = Image.open(image_path).convert("RGB")
    image = image.resize((128, 128))
    image_array = np.array(image, dtype=np.float32) / 255.0
    image_array = np.expand_dims(image_array, axis=0)

    prediction = model.predict(image_array, verbose=0)
    class_index = int(np.argmax(prediction))
    confidence = float(np.max(prediction))

    stage = CLASS_NAMES[class_index]

    print("\nPrediction Result")
    print("Stage      :", stage)
    print("Confidence : {:.2f}%".format(confidence * 100))

    return stage, confidence


def train_and_save_model():
    """Train CNN model, plot accuracy, and save model artifact."""
    train_data, val_data = load_data()
    model = build_model()

    history = model.fit(
        train_data,
        validation_data=val_data,
        epochs=10,
    )

    plot_accuracy(history)

    model.save(MODEL_OUTPUT_PATH)
    print(f"\nModel saved to: {MODEL_OUTPUT_PATH}")

    return model


def main():
    """Run end-to-end training and interactive prediction with advisory."""
    # Ensure required dataset class folders exist before training.
    for class_name in CLASS_NAMES:
        class_path = os.path.join(DATASET_DIR, class_name)
        if not os.path.isdir(class_path):
            raise FileNotFoundError(
                f"Missing dataset class folder: {class_path}. "
                "Expected folders: raw, semi_ripe, ripe, over_ripe"
            )

    model = train_and_save_model()

    image_path = input("\nEnter test image path: ").strip()

    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    stage, _ = predict_image(image_path, model)
    print("Advice     :", advisory(stage))


if __name__ == "__main__":
    main()
