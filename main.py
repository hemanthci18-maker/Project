# ================================
# Banana Ripeness Classification
# Google Colab End-to-End Script
# ================================

# 1) Install required libraries
import subprocess
import sys

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "tensorflow", "numpy", "matplotlib", "pillow"])


# 2) Imports
import os
import zipfile
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from google.colab import files
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array


# 3) Upload dataset.zip (must contain: dataset/raw, dataset/semi_ripe, dataset/ripe, dataset/over_ripe)
print("Upload dataset.zip now...")
uploaded_dataset = files.upload()

if "dataset.zip" not in uploaded_dataset:
    raise FileNotFoundError("Please upload a file named 'dataset.zip'.")


# 4) Extract dataset.zip into data folder
os.makedirs("data", exist_ok=True)
with zipfile.ZipFile("dataset.zip", "r") as zip_ref:
    zip_ref.extractall("data")

dataset_dir = "data/dataset"

required_classes = ["raw", "semi_ripe", "ripe", "over_ripe"]
missing_folders = [cls for cls in required_classes if not os.path.isdir(os.path.join(dataset_dir, cls))]

if missing_folders:
    raise FileNotFoundError(
        "Dataset structure is invalid. Missing folders inside data/dataset: " + ", ".join(missing_folders)
    )

print("Dataset extracted and verified successfully.")


# 5) Data generators
# validation_split=0.2 reserves 20% images from each class for validation.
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


# 6) Build CNN model
model = models.Sequential(
    [
        layers.Input(shape=(128, 128, 3)),
        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(128, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(4, activation="softmax"),
    ]
)


# 7) Compile model
model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])


# 8) Train model
history = model.fit(train_data, validation_data=val_data, epochs=10)


# 9) Plot training accuracy vs validation accuracy
plt.figure(figsize=(8, 5))
plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.title("Training vs Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.4)
plt.show()


# 10) Save model
model.save("banana_model.h5")
print("Model saved as banana_model.h5")


# 11) Class names
class_names = ["raw", "semi_ripe", "ripe", "over_ripe"]


# 12) Advisory system
def advisory(stage):
    if stage == "raw":
        return "Keep in warm place. Not ready to eat."
    if stage == "semi_ripe":
        return "Will ripen soon. Good for storage."
    if stage == "ripe":
        return "Ready to eat. Best taste now!"
    if stage == "over_ripe":
        return "Use for smoothies or baking."
    return "No advisory available."


# 13) Prediction system
def predict_image(img_path):
    img = load_img(img_path, target_size=(128, 128))
    img_array = img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    pred = model.predict(img_array, verbose=0)
    class_index = int(np.argmax(pred))
    confidence = float(np.max(pred))

    stage = class_names[class_index]
    advice = advisory(stage)

    print("\nPrediction Result")
    print("Stage      :", stage)
    print("Confidence : {:.2f}%".format(confidence * 100))
    print("Advice     :", advice)

    return stage, confidence, advice


# 14) Upload test image and predict
print("\nUpload a test banana image...")
uploaded_test = files.upload()

for img_file in uploaded_test.keys():
    predict_image(img_file)
