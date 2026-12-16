
"""Prepare, validate, resize and split the Indian Sign Language dataset."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from src.config import (
    DATASET_DIR,
    IMAGE_EXTENSIONS,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    RANDOM_SEED,
    TRAIN_RATIO,
    VALIDATION_RATIO,
    TEST_RATIO,
    ARTIFACT_DIR,
    REPORT_DIR,
)


def load_and_resize_image(image_path: Path) -> np.ndarray:
    """Load an image, convert it to grayscale and resize without distortion."""

    with Image.open(image_path) as image:
        image = ImageOps.grayscale(image)
        image = ImageOps.contain(
            image,
            (IMAGE_WIDTH, IMAGE_HEIGHT),
            method=Image.Resampling.LANCZOS,
        )

        canvas = Image.new(
            "L",
            (IMAGE_WIDTH, IMAGE_HEIGHT),
            color=0,
        )

        x_offset = (IMAGE_WIDTH - image.width) // 2
        y_offset = (IMAGE_HEIGHT - image.height) // 2

        canvas.paste(image, (x_offset, y_offset))

        return np.asarray(canvas, dtype=np.uint8)


def calculate_split_counts(number_of_images: int):
    """Calculate reproducible train, validation and test counts."""

    train_count = int(number_of_images * TRAIN_RATIO)
    validation_count = int(number_of_images * VALIDATION_RATIO)
    test_count = number_of_images - train_count - validation_count

    if min(train_count, validation_count, test_count) < 1:
        raise ValueError(
            "Every class must contain enough images for all three splits."
        )

    return train_count, validation_count, test_count


def prepare_dataset():
    """Build the processed dataset and perform stratified splitting."""

    if not DATASET_DIR.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {DATASET_DIR}"
        )

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    class_directories = sorted(
        folder
        for folder in DATASET_DIR.iterdir()
        if folder.is_dir()
    )

    if not class_directories:
        raise RuntimeError("No class folders were found.")

    class_names = [folder.name for folder in class_directories]
    class_to_index = {
        class_name: index
        for index, class_name in enumerate(class_names)
    }

    rng = np.random.default_rng(RANDOM_SEED)

    train_images, train_labels = [], []
    validation_images, validation_labels = [], []
    test_images, test_labels = [], []

    metadata = []
    corrupt_files = []
    original_counts = Counter()

    print("\nStarting dataset preprocessing...")

    for class_dir in class_directories:

        image_paths = sorted(
            path
            for path in class_dir.iterdir()
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        )

        valid_images = []

        for image_path in image_paths:
            try:
                image_array = load_and_resize_image(image_path)
                valid_images.append((image_array, image_path))
            except Exception as error:
                corrupt_files.append({
                    "file": str(image_path),
                    "error": str(error),
                })

        if len(valid_images) < 3:
            raise RuntimeError(
                f"Class {class_dir.name} has fewer than three valid images."
            )

        original_counts[class_dir.name] = len(valid_images)

        indices = rng.permutation(len(valid_images))

        train_count, validation_count, test_count = (
            calculate_split_counts(len(valid_images))
        )

        train_indices = indices[:train_count]

        validation_indices = indices[
            train_count:train_count + validation_count
        ]

        test_indices = indices[
            train_count + validation_count:
        ]

        label = class_to_index[class_dir.name]

        for split_name, selected_indices in [
            ("train", train_indices),
            ("validation", validation_indices),
            ("test", test_indices),
        ]:
            for index in selected_indices:
                image_array, image_path = valid_images[index]

                if split_name == "train":
                    train_images.append(image_array)
                    train_labels.append(label)

                elif split_name == "validation":
                    validation_images.append(image_array)
                    validation_labels.append(label)

                else:
                    test_images.append(image_array)
                    test_labels.append(label)

                metadata.append({
                    "filename": image_path.name,
                    "class_name": class_dir.name,
                    "class_index": label,
                    "split": split_name,
                    "source_path": str(image_path.relative_to(DATASET_DIR)),
                })

        print(
            f"{class_dir.name}: {len(valid_images)} valid images "
            f"| train {train_count} "
            f"| validation {validation_count} "
            f"| test {test_count}"
        )

    # Convert image collections into NumPy arrays.
    train_images = np.asarray(train_images, dtype=np.uint8)
    validation_images = np.asarray(validation_images, dtype=np.uint8)
    test_images = np.asarray(test_images, dtype=np.uint8)

    train_labels = np.asarray(train_labels, dtype=np.int64)
    validation_labels = np.asarray(validation_labels, dtype=np.int64)
    test_labels = np.asarray(test_labels, dtype=np.int64)

    # Shuffle each split reproducibly.
    def shuffle_split(images, labels):
        order = rng.permutation(len(labels))
        return images[order], labels[order]

    train_images, train_labels = shuffle_split(
        train_images, train_labels
    )

    validation_images, validation_labels = shuffle_split(
        validation_images, validation_labels
    )

    test_images, test_labels = shuffle_split(
        test_images, test_labels
    )

    # Save processed arrays.
    np.savez_compressed(
        ARTIFACT_DIR / "processed_dataset.npz",
        X_train=train_images,
        y_train=train_labels,
        X_validation=validation_images,
        y_validation=validation_labels,
        X_test=test_images,
        y_test=test_labels,
    )

    # Save class mapping and metadata.
    with open(
        ARTIFACT_DIR / "class_names.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(class_to_index, file, indent=4)

    metadata_df = pd.DataFrame(metadata)
    metadata_df.to_csv(
        REPORT_DIR / "dataset_metadata.csv",
        index=False,
    )

    # Save preprocessing quality report.
    report = {
        "total_valid_images": int(
            len(train_labels)
            + len(validation_labels)
            + len(test_labels)
        ),
        "number_of_classes": len(class_names),
        "image_shape": [
            IMAGE_HEIGHT,
            IMAGE_WIDTH,
            1,
        ],
        "random_seed": RANDOM_SEED,
        "split_counts": {
            "train": len(train_labels),
            "validation": len(validation_labels),
            "test": len(test_labels),
        },
        "class_distribution": dict(original_counts),
        "corrupt_image_count": len(corrupt_files),
    }

    with open(
        REPORT_DIR / "preprocessing_report.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(report, file, indent=4)

    with open(
        REPORT_DIR / "corrupt_files.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(corrupt_files, file, indent=4)

    print("\n===== PREPROCESSING COMPLETED =====")
    print("Classes:", len(class_names))
    print("Total valid images:", report["total_valid_images"])
    print("Training images:", len(train_labels))
    print("Validation images:", len(validation_labels))
    print("Test images:", len(test_labels))
    print("Corrupt images:", len(corrupt_files))
    print("Image shape:", (IMAGE_HEIGHT, IMAGE_WIDTH))
    print("Saved dataset:", ARTIFACT_DIR / "processed_dataset.npz")
    print("Saved metadata:", REPORT_DIR / "dataset_metadata.csv")


if __name__ == "__main__":
    prepare_dataset()
