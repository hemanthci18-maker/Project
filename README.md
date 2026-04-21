# Banana Ripeness Classification Using CNN

This project trains a Convolutional Neural Network (CNN) to classify banana ripeness into four classes: raw, semi_ripe, ripe, and over_ripe. It includes model training, validation accuracy plotting, model export, and image-based prediction with advisory output.

## Project Structure

```text
project_root/
|
|-- src/
|   |-- main.py
|   `-- model.py
|
|-- dataset/
|   |-- raw/
|   |-- semi_ripe/
|   |-- ripe/
|   `-- over_ripe/
|
|-- resources/
|   `-- (placeholder for PDFs/PPT)
|
|-- requirements.txt
|-- README.md
`-- .gitignore
```

## Dataset Structure

Place banana images in these folders:

- dataset/raw/
- dataset/semi_ripe/
- dataset/ripe/
- dataset/over_ripe/

The training pipeline uses:

- ImageDataGenerator(rescale=1./255, validation_split=0.2)
- flow_from_directory
- target_size=(128, 128)
- batch_size=32
- class_mode='categorical'

## How To Run

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Train and run prediction:

```bash
python src/main.py
```

3. When prompted, enter a test image path.

## Output Explanation

The script prints:

- Stage: Predicted class label (raw, semi_ripe, ripe, over_ripe)
- Confidence: Highest softmax probability as percentage
- Advice: Recommendation based on predicted stage

It also:

- Plots training vs validation accuracy
- Saves trained model as banana_model.h5 in project root
