
"""Train a multiclass logistic regression model using NumPy."""

import json
import time

import numpy as np

from src.config import (
    ARTIFACT_DIR,
    MODEL_DIR,
    RANDOM_SEED,
    LEARNING_RATE,
    EPOCHS,
    L2_REGULARIZATION,
    BATCH_SIZE,
)

FEATURE_FILE = ARTIFACT_DIR / "hog_features.npz"
CLASS_FILE = ARTIFACT_DIR / "class_names.json"
MODEL_FILE = MODEL_DIR / "isl_logistic_regression.npz"
REPORT_FILE = ARTIFACT_DIR / "training_report.json"

PATIENCE = 12
MIN_IMPROVEMENT = 1e-4
EPSILON = 1e-8


def softmax(logits):
    """Calculate numerically stable softmax probabilities."""
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_values = np.exp(shifted)
    return exp_values / np.sum(exp_values, axis=1, keepdims=True)


def cross_entropy(probabilities, labels):
    """Calculate average multiclass cross-entropy loss."""
    correct_probabilities = probabilities[
        np.arange(len(labels)), labels
    ]
    return float(-np.mean(np.log(correct_probabilities + EPSILON)))


def evaluate_loss(features, labels, weights, bias, regularization):
    """Evaluate validation loss."""
    probabilities = softmax(features @ weights + bias)
    loss = cross_entropy(probabilities, labels)
    loss += 0.5 * regularization * float(np.sum(weights ** 2))
    return loss


def main():
    start_time = time.time()
    rng = np.random.default_rng(RANDOM_SEED)

    if not FEATURE_FILE.exists():
        raise FileNotFoundError(
            f"HOG feature file not found: {FEATURE_FILE}"
        )

    print("Loading HOG features...")

    with np.load(FEATURE_FILE) as data:
        X_train = data["X_train_hog"].astype(np.float32)
        y_train = data["y_train"].astype(np.int64)

        X_validation = data["X_validation_hog"].astype(np.float32)
        y_validation = data["y_validation"].astype(np.int64)

    with open(CLASS_FILE, "r", encoding="utf-8") as file:
        class_names = json.load(file)

    number_of_classes = len(class_names)
    number_of_features = X_train.shape[1]

    # Fit standardization parameters using training data only.
    feature_mean = X_train.mean(axis=0, dtype=np.float64).astype(
        np.float32
    )
    feature_std = X_train.std(axis=0, dtype=np.float64).astype(
        np.float32
    )
    feature_std[feature_std < EPSILON] = 1.0

    X_train = (X_train - feature_mean) / feature_std
    X_validation = (X_validation - feature_mean) / feature_std

    # Keep extreme standardized values under control.
    np.clip(X_train, -10.0, 10.0, out=X_train)
    np.clip(X_validation, -10.0, 10.0, out=X_validation)

    # Initialize model parameters.
    weights = np.zeros(
        (number_of_features, number_of_classes),
        dtype=np.float32,
    )
    bias = np.zeros(number_of_classes, dtype=np.float32)

    # Adam optimizer state.
    first_moment_weights = np.zeros_like(weights)
    second_moment_weights = np.zeros_like(weights)
    first_moment_bias = np.zeros_like(bias)
    second_moment_bias = np.zeros_like(bias)

    beta1 = 0.9
    beta2 = 0.999
    adam_epsilon = 1e-8
    step = 0

    best_weights = weights.copy()
    best_bias = bias.copy()
    best_validation_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0

    history = []

    print("\n========== MODEL TRAINING ==========")
    print("Model: Multiclass Logistic Regression")
    print("Optimizer: Adam")
    print("Training samples:", len(X_train))
    print("Validation samples:", len(X_validation))
    print("Features:", number_of_features)
    print("Classes:", number_of_classes)

    for epoch in range(1, EPOCHS + 1):
        permutation = rng.permutation(len(X_train))

        for start in range(0, len(X_train), BATCH_SIZE):
            indices = permutation[start:start + BATCH_SIZE]

            batch_x = X_train[indices]
            batch_y = y_train[indices]

            probabilities = softmax(batch_x @ weights + bias)

            probabilities[
                np.arange(len(batch_y)), batch_y
            ] -= 1.0

            probabilities /= len(batch_y)

            gradient_weights = batch_x.T @ probabilities
            gradient_weights += L2_REGULARIZATION * weights

            gradient_bias = probabilities.sum(axis=0)

            step += 1

            first_moment_weights = (
                beta1 * first_moment_weights
                + (1.0 - beta1) * gradient_weights
            )
            second_moment_weights = (
                beta2 * second_moment_weights
                + (1.0 - beta2) * gradient_weights ** 2
            )

            first_moment_bias = (
                beta1 * first_moment_bias
                + (1.0 - beta1) * gradient_bias
            )
            second_moment_bias = (
                beta2 * second_moment_bias
                + (1.0 - beta2) * gradient_bias ** 2
            )

            corrected_weights = first_moment_weights / (
                1.0 - beta1 ** step
            )
            corrected_second_weights = second_moment_weights / (
                1.0 - beta2 ** step
            )

            corrected_bias = first_moment_bias / (
                1.0 - beta1 ** step
            )
            corrected_second_bias = second_moment_bias / (
                1.0 - beta2 ** step
            )

            weights -= LEARNING_RATE * (
                corrected_weights
                / (np.sqrt(corrected_second_weights) + adam_epsilon)
            )

            bias -= LEARNING_RATE * (
                corrected_bias
                / (np.sqrt(corrected_second_bias) + adam_epsilon)
            )

        validation_loss = evaluate_loss(
            X_validation,
            y_validation,
            weights,
            bias,
            L2_REGULARIZATION,
        )

        history.append({
            "epoch": epoch,
            "validation_loss": validation_loss,
        })

        if validation_loss < best_validation_loss - MIN_IMPROVEMENT:
            best_validation_loss = validation_loss
            best_weights = weights.copy()
            best_bias = bias.copy()
            best_epoch = epoch
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epoch == 1 or epoch % 5 == 0:
            print(
                f"Epoch {epoch:03d}/{EPOCHS} | "
                f"Validation loss: {validation_loss:.5f} | "
                f"Best epoch: {best_epoch}",
                flush=True,
            )

        if epochs_without_improvement >= PATIENCE:
            print(
                f"\nEarly stopping at epoch {epoch}."
            )
            break

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Save the best validation-selected model.
    np.savez_compressed(
        MODEL_FILE,
        weights=best_weights,
        bias=best_bias,
        feature_mean=feature_mean,
        feature_std=feature_std,
        class_names=np.array(
            [name for name, index in sorted(
                class_names.items(), key=lambda item: item[1]
            )]
        ),
    )

    elapsed = round(time.time() - start_time, 2)

    report = {
        "model": "Multiclass Logistic Regression",
        "optimizer": "Adam",
        "feature_extractor": "NumPy HOG",
        "training_samples": int(len(X_train)),
        "validation_samples": int(len(X_validation)),
        "feature_count": int(number_of_features),
        "class_count": int(number_of_classes),
        "learning_rate": LEARNING_RATE,
        "l2_regularization": L2_REGULARIZATION,
        "maximum_epochs": EPOCHS,
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "best_validation_loss": best_validation_loss,
        "early_stopping_patience": PATIENCE,
        "execution_time_seconds": elapsed,
        "training_history": history,
        "model_file": str(MODEL_FILE),
    }

    with open(REPORT_FILE, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\n========== TRAINING COMPLETED ==========")
    print("Best epoch:", best_epoch)
    print("Best validation loss:", round(best_validation_loss, 5))
    print("Epochs completed:", len(history))
    print("Execution time:", elapsed, "seconds")
    print("Saved model:", MODEL_FILE)
    print("Saved report:", REPORT_FILE)


if __name__ == "__main__":
    main()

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
