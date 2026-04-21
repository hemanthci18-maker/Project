# Install dependencies
import subprocess
import sys

subprocess.check_call([
    sys.executable,
    "-m",
    "pip",
    "install",
    "tensorflow",
    "pillow",
    "numpy",
    "matplotlib",
])

# Imports
import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
import matplotlib.pyplot as plt
import zipfile
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array

# Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')

# Dataset path
zip_path = "/content/drive/MyDrive/dataset.zip"

# Unzip dataset
with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    zip_ref.extractall("data")

train_dir = "data/dataset"

# Data preprocessing
datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

train_data = datagen.flow_from_directory(
    train_dir,
    target_size=(128,128),
    batch_size=32,
    class_mode='categorical',
    subset='training'
)

val_data = datagen.flow_from_directory(
    train_dir,
    target_size=(128,128),
    batch_size=32,
    class_mode='categorical',
    subset='validation'
)

# CNN Model
model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(128,128,3)),
    layers.MaxPooling2D(2,2),

    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),

    layers.Conv2D(128, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),

    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(4, activation='softmax')
])

# Compile model
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Train model
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=10
)

# Plot accuracy
plt.plot(history.history['accuracy'], label='train acc')
plt.plot(history.history['val_accuracy'], label='val acc')
plt.legend()
plt.show()

# Save model
model.save("/content/drive/MyDrive/banana_model.h5")


# Class labels used by the model output (index -> class name)
class_names = ['raw', 'semi_ripe', 'ripe', 'over_ripe']


# Advisory function
def advisory(stage):
    if stage == "raw":
        print("Characteristics: Firm, hard, and predominantly green. High in resistant starch, low in sugar.")
        print("Uses: Ideal for savory dishes, boiling, frying, or making banana chips.")

    elif stage == "semi_ripe":
        print("Characteristics: Green tips with a yellow body or fully yellow but firm. Starch is converting to sugar.")
        print("Uses: Good for stir-fries, light snacks, or eating fresh if a less sweet texture is preferred.")

    elif stage == "ripe":
        print("Characteristics: Fully yellow with brown sugar spots. Soft texture, high sugar content, aromatic.")
        print("Uses: Best for eating fresh as a snack, in fruit salads, or smoothies.")

    elif stage == "over_ripe":
        print("Characteristics: Almost entirely brown/dark brown. Extremely soft and very sweet.")
        print("Uses: Excellent for baking (banana bread, muffins) and blending into smoothies or pancakes.")


# Prediction function
def predict_image(img_path):
    img = load_img(img_path, target_size=(128,128))
    img_array = img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    pred = model.predict(img_array)
    idx = np.argmax(pred)
    confidence = np.max(pred)

    stage = class_names[idx]

    print("Stage:", stage)
    print("Confidence:", round(float(confidence), 3))
    print("Advice:")
    advisory(stage)


# Upload & predict
from google.colab import files

uploaded = files.upload()

for file in uploaded.keys():
    predict_image(file)