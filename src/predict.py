"""Predict an Indian Sign Language alphabet from one image."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from src.config import MODEL_DIR
from src.preprocessing.prepare_dataset import load_and_resize_image
from src.features.hog_extractor import extract_hog_features

MODEL_FILE = MODEL_DIR / "isl_logistic_regression.npz"
CLASS_FILE = Path("artifacts/class_names.json")


def softmax(logits):
    logits = logits - np.max(logits, axis=1, keepdims=True)
    exp_values = np.exp(logits)
    return exp_values / np.sum(exp_values, axis=1, keepdims=True)


def predict_image(image_path):
    image_path = Path(image_path)

    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    if not MODEL_FILE.is_file():
        raise FileNotFoundError(f"Model not found: {MODEL_FILE}")

    with CLASS_FILE.open("r", encoding="utf-8") as file:
        mapping = json.load(file)

    class_names = [
        name for name, index in
        sorted(mapping.items(), key=lambda item: item[1])
    ]

    with np.load(MODEL_FILE) as model:
        weights = model["weights"]
        bias = model["bias"]
        feature_mean = model["feature_mean"]
        feature_std = model["feature_std"]

    image = load_and_resize_image(image_path)

    features = extract_hog_features(
        image,
        cell_size=8,
        orientation_bins=9,
        block_cells=2,
    )

    features = (features - feature_mean) / feature_std
    features = np.clip(features, -10.0, 10.0)

    probabilities = softmax(features @ weights + bias)[0]

    if len(class_names) != len(probabilities):
        raise ValueError("Class mapping does not match model output.")

    if not np.isfinite(probabilities).all():
        raise ValueError("Invalid prediction scores.")

    predicted_index = int(np.argmax(probabilities))
    predicted_class = class_names[predicted_index]
    score = float(probabilities[predicted_index])

    print("\n========== ISL IMAGE PREDICTION ==========")
    print("Image:", image_path)
    print("Predicted alphabet:", predicted_class)
    print(f"Model score: {score * 100:.2f}%")
    print("\nTop 3 predictions:")

    for index in np.argsort(probabilities)[::-1][:3]:
        print(f"{class_names[index]}: {probabilities[index] * 100:.2f}%")

    print("\nPrediction completed.")
    print("Softmax scores are not calibrated probabilities.")

    return predicted_class, score


def main():
    parser = argparse.ArgumentParser(
        description="Predict an ISL alphabet from a hand-sign image."
    )
    parser.add_argument("image", help="Path to the input image.")
    args = parser.parse_args()

    try:
        predict_image(args.image)
    except (FileNotFoundError, ValueError, OSError, KeyError) as error:
        print(f"Prediction error: {error}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
