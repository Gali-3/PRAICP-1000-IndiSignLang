# Indian Sign Language Alphabet Recognition

## 1. Project Overview

This project develops an image classification system for recognizing 24 available Indian Sign Language alphabet classes using image preprocessing, custom NumPy Histogram of Oriented Gradients (HOG) features, and multiclass logistic regression.

The objective is to classify static hand-sign images into their corresponding alphabet labels.

## 2. Dataset

- Dataset: DataMites PRAICP-1000 Indian Sign Language
- Available classes: 24 (A-I and K-Y)
- Total valid images: 4,972
- Corrupt images: 0
- Original image dimensions: Multiple sizes
- Processed image dimensions: 64 x 64 grayscale

The dataset does not contain the J and Z classes.

## 3. Data Preparation

Images were converted to grayscale, resized while preserving aspect ratio, and centered on a 64 x 64 canvas.

A deterministic, stratified split was used:

- Training: 3,469 images (70%)
- Validation: 736 images (15%)
- Testing: 767 images (15%)

Random seed: 42.

## 4. Feature Extraction

A custom NumPy implementation of Histogram of Oriented Gradients (HOG) was developed.

Configuration:
- Cell size: 8 x 8 pixels
- Orientation bins: 9
- Block size: 2 x 2 cells
- Normalization: L2-Hys
- Features per image: 1,764

Feature arrays were stored as float32.

## 5. Model Development

A multiclass logistic regression classifier was implemented using NumPy.

The implementation uses:
- Adam optimization
- Mini-batch training
- Feature standardization using training data
- L2 regularization
- Validation-based early stopping

The best validation loss was 2.4736 at epoch 3. Training stopped early at epoch 15.

## 6. Final Holdout Test Results

The saved model was evaluated on the separate holdout test set.

- Test samples: 767
- Correct predictions: 736
- Incorrect predictions: 31
- Accuracy: 95.96%
- Macro precision: 96.43%
- Macro recall: 96.38%
- Macro F1-score: 96.35%
- Weighted F1-score: 95.92%

These results describe performance on this dataset's holdout test split. They do not establish performance on unseen signers or real-world signing conditions.

## 7. Testing and Validation

The project includes five automated unit tests covering:
- Image preprocessing
- HOG feature dimensions
- Invalid image dimensions
- Class mapping
- Saved model dimensions

All five tests passed in the recorded test run.

Python compilation checks and prediction command-line help checks also passed.

## 8. Technology Stack

- Python
- NumPy
- Pillow
- Pandas
- Matplotlib
- Custom HOG feature extraction
- Custom multiclass logistic regression

## 9. Limitations

- Only 24 alphabet classes are included.
- J and Z are absent from the supplied dataset.
- The system classifies static images and does not recognize continuous signing or motion.
- Holdout accuracy does not guarantee generalization to new people, backgrounds, lighting, or camera conditions.
- Model scores are not calibrated probabilities.

## 10. Future Improvements

- Add missing alphabet classes where suitable data is available.
- Evaluate performance using images from previously unseen signers.
- Expand testing across lighting, backgrounds, and camera conditions.
- Explore video-based recognition for dynamic signs.
- Develop a user-friendly application for image-based predictions.

## 11. Responsible Use

This project is an educational machine-learning prototype. It is not a replacement for qualified sign-language interpreters or professional communication support.
