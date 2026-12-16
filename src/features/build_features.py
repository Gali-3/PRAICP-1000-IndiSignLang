
"""Build HOG features for the Indian Sign Language dataset."""

import json
import time

import numpy as np

from src.config import (
    ARTIFACT_DIR,
    HOG_CELL_SIZE,
    HOG_ORIENTATION_BINS,
    HOG_BLOCK_CELLS,
)
from src.features.hog_extractor import extract_hog_features


DATASET_FILE = ARTIFACT_DIR / "processed_dataset.npz"
OUTPUT_FILE = ARTIFACT_DIR / "hog_features.npz"
REPORT_FILE = ARTIFACT_DIR / "hog_feature_report.json"

BATCH_SIZE = 64


def extract_in_batches(images, split_name):
    """Extract HOG features without loading all intermediate gradients at once."""

    feature_batches = []
    total_images = len(images)

    print(f"\nExtracting {split_name} features: {total_images} images")

    for start in range(0, total_images, BATCH_SIZE):
        end = min(start + BATCH_SIZE, total_images)

        batch = images[start:end]

        batch_features = extract_hog_features(
            batch,
            cell_size=HOG_CELL_SIZE,
            orientation_bins=HOG_ORIENTATION_BINS,
            block_cells=HOG_BLOCK_CELLS,
        )

        if not np.isfinite(batch_features).all():
            raise ValueError(
                f"Invalid feature values detected in {split_name}."
            )

        feature_batches.append(batch_features)

        print(
            f"{split_name}: processed {end}/{total_images} images",
            flush=True,
        )

    return np.concatenate(feature_batches, axis=0)


def main():
    """Load the processed dataset, extract HOG features, and save results."""

    start_time = time.time()

    if not DATASET_FILE.exists():
        raise FileNotFoundError(
            f"Processed dataset not found: {DATASET_FILE}"
        )

    print("Loading processed dataset...")

    with np.load(DATASET_FILE) as dataset:
        X_train = dataset["X_train"]
        y_train = dataset["y_train"]

        X_validation = dataset["X_validation"]
        y_validation = dataset["y_validation"]

        X_test = dataset["X_test"]
        y_test = dataset["y_test"]

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    X_train_hog = extract_in_batches(X_train, "Training")
    X_validation_hog = extract_in_batches(
        X_validation, "Validation"
    )
    X_test_hog = extract_in_batches(X_test, "Testing")

    # Verify that feature and label counts match.
    if len(X_train_hog) != len(y_train):
        raise ValueError("Training feature and label counts do not match.")

    if len(X_validation_hog) != len(y_validation):
        raise ValueError("Validation feature and label counts do not match.")

    if len(X_test_hog) != len(y_test):
        raise ValueError("Testing feature and label counts do not match.")

    # Save features and their corresponding labels.
    np.savez_compressed(
        OUTPUT_FILE,
        X_train_hog=X_train_hog,
        y_train=y_train,
        X_validation_hog=X_validation_hog,
        y_validation=y_validation,
        X_test_hog=X_test_hog,
        y_test=y_test,
    )

    elapsed_seconds = round(time.time() - start_time, 2)

    report = {
        "feature_extraction": "Histogram of Oriented Gradients",
        "implementation": "NumPy",
        "image_dimensions": [64, 64],
        "cell_size": HOG_CELL_SIZE,
        "orientation_bins": HOG_ORIENTATION_BINS,
        "block_cells": HOG_BLOCK_CELLS,
        "batch_size": BATCH_SIZE,
        "feature_count_per_image": int(X_train_hog.shape[1]),
        "training_images": int(len(X_train_hog)),
        "validation_images": int(len(X_validation_hog)),
        "test_images": int(len(X_test_hog)),
        "training_feature_shape": list(X_train_hog.shape),
        "validation_feature_shape": list(X_validation_hog.shape),
        "test_feature_shape": list(X_test_hog.shape),
        "data_type": str(X_train_hog.dtype),
        "all_features_finite": True,
        "execution_time_seconds": elapsed_seconds,
        "output_file": str(OUTPUT_FILE),
    }

    with open(REPORT_FILE, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\n========== HOG EXTRACTION COMPLETED ==========")
    print("Training features:", X_train_hog.shape)
    print("Validation features:", X_validation_hog.shape)
    print("Testing features:", X_test_hog.shape)
    print("Features per image:", X_train_hog.shape[1])
    print("Data type:", X_train_hog.dtype)
    print("All values finite:", report["all_features_finite"])
    print("Execution time:", elapsed_seconds, "seconds")
    print("Saved features:", OUTPUT_FILE)
    print("Saved report:", REPORT_FILE)


if __name__ == "__main__":
    main()
