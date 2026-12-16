
"""Evaluate the trained ISL classifier on the untouched test set."""

import csv
import json

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from src.config import ARTIFACT_DIR, MODEL_DIR, REPORT_DIR, FIGURE_DIR

FEATURE_FILE = ARTIFACT_DIR / "hog_features.npz"
MODEL_FILE = MODEL_DIR / "isl_logistic_regression.npz"

METRICS_FILE = REPORT_DIR / "evaluation_metrics.json"
CLASS_METRICS_FILE = REPORT_DIR / "per_class_metrics.csv"
CONFUSION_FILE = REPORT_DIR / "confusion_matrix.csv"
CONFUSION_IMAGE = FIGURE_DIR / "confusion_matrix.png"


def softmax(logits):
    """Calculate stable softmax probabilities."""
    logits = logits - np.max(logits, axis=1, keepdims=True)
    probabilities = np.exp(logits)
    return probabilities / probabilities.sum(axis=1, keepdims=True)


def main():
    print("Loading trained model and test features...")

    with np.load(MODEL_FILE) as model:
        weights = model["weights"]
        bias = model["bias"]
        mean = model["feature_mean"]
        std = model["feature_std"]
        class_names = model["class_names"].tolist()

    with np.load(FEATURE_FILE) as dataset:
        X_test = dataset["X_test_hog"].astype(np.float32)
        y_test = dataset["y_test"].astype(np.int64)

    print("Preparing untouched test data...")

    X_test = (X_test - mean) / std
    np.clip(X_test, -10.0, 10.0, out=X_test)

    probabilities = softmax(X_test @ weights + bias)
    predictions = np.argmax(probabilities, axis=1)

    number_of_classes = len(class_names)

    if not np.isfinite(probabilities).all():
        raise ValueError("Model generated invalid probabilities.")

    # Build confusion matrix without scikit-learn.
    confusion = np.zeros(
        (number_of_classes, number_of_classes),
        dtype=np.int64,
    )

    np.add.at(confusion, (y_test, predictions), 1)

    true_positive = np.diag(confusion)
    support = confusion.sum(axis=1)
    predicted_count = confusion.sum(axis=0)

    precision = np.divide(
        true_positive,
        predicted_count,
        out=np.zeros(number_of_classes, dtype=float),
        where=predicted_count != 0,
    )

    recall = np.divide(
        true_positive,
        support,
        out=np.zeros(number_of_classes, dtype=float),
        where=support != 0,
    )

    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros(number_of_classes, dtype=float),
        where=(precision + recall) != 0,
    )

    accuracy = float(np.mean(predictions == y_test))
    macro_precision = float(np.mean(precision))
    macro_recall = float(np.mean(recall))
    macro_f1 = float(np.mean(f1))

    weighted_f1 = float(
        np.sum(f1 * support) / np.sum(support)
    )

    metrics = {
        "evaluation_type": "Final holdout test evaluation",
        "model": "Multiclass Logistic Regression",
        "feature_extractor": "NumPy HOG",
        "test_samples": int(len(y_test)),
        "class_count": number_of_classes,
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1_score": macro_f1,
        "weighted_f1_score": weighted_f1,
        "correct_predictions": int(np.sum(predictions == y_test)),
        "incorrect_predictions": int(np.sum(predictions != y_test)),
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    with open(METRICS_FILE, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    # Save class-wise performance.
    with open(
        CLASS_METRICS_FILE, "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)
        writer.writerow([
            "class",
            "precision",
            "recall",
            "f1_score",
            "support",
        ])

        for index, name in enumerate(class_names):
            writer.writerow([
                name,
                round(float(precision[index]), 6),
                round(float(recall[index]), 6),
                round(float(f1[index]), 6),
                int(support[index]),
            ])

    # Save confusion matrix as CSV.
    with open(
        CONFUSION_FILE, "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["Actual / Predicted"] + class_names)

        for index, name in enumerate(class_names):
            writer.writerow([name] + confusion[index].tolist())

    # Generate a readable confusion matrix visualization.
    figure, axis = plt.subplots(figsize=(16, 14))

    image = axis.imshow(confusion, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)

    axis.set(
        title="Indian Sign Language - Confusion Matrix",
        xlabel="Predicted class",
        ylabel="Actual class",
    )

    axis.set_xticks(range(number_of_classes))
    axis.set_yticks(range(number_of_classes))
    axis.set_xticklabels(class_names, rotation=45)
    axis.set_yticklabels(class_names)

    threshold = confusion.max() / 2 if confusion.max() else 0

    for row in range(number_of_classes):
        for column in range(number_of_classes):
            value = confusion[row, column]
            axis.text(
                column,
                row,
                str(value),
                ha="center",
                va="center",
                color="white" if value > threshold else "black",
                fontsize=7,
            )

    figure.tight_layout()
    figure.savefig(CONFUSION_IMAGE, dpi=200, bbox_inches="tight")
    plt.close(figure)

    print("\n========== FINAL TEST EVALUATION ==========")
    print("Test samples:", len(y_test))
    print("Correct predictions:", metrics["correct_predictions"])
    print("Incorrect predictions:", metrics["incorrect_predictions"])
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro precision: {macro_precision:.4f}")
    print(f"Macro recall: {macro_recall:.4f}")
    print(f"Macro F1-score: {macro_f1:.4f}")
    print(f"Weighted F1-score: {weighted_f1:.4f}")

    print("\nSaved evaluation metrics:", METRICS_FILE)
    print("Saved per-class metrics:", CLASS_METRICS_FILE)
    print("Saved confusion matrix:", CONFUSION_FILE)
    print("Saved confusion matrix image:", CONFUSION_IMAGE)


if __name__ == "__main__":
    main()
