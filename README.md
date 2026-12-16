# Indian Sign Language (ISL) Alphabet Recognition

## Project Overview

This project develops an image-based Indian Sign Language (ISL) alphabet recognition system using image preprocessing, Histogram of Oriented Gradients (HOG) feature extraction, and multiclass Logistic Regression.

The system recognizes **24 available alphabet classes** from A to Y, excluding J and Z.

The project demonstrates a machine-learning workflow covering image preprocessing, feature engineering, model training, evaluation, and image prediction.

## Dataset

- Total valid images: **4,972**
- Number of classes: **24**
- Image dimensions: **64 × 64**
- Image format: grayscale
- Classes: A–I and K–Y
- Corrupt or invalid images: 0

J and Z are excluded from this dataset because they require movement-based recognition.

### Dataset Split

| Dataset | Images |
|---|---:|
| Training | 3,469 |
| Validation | 736 |
| Testing | 767 |
| **Total** | **4,972** |

The dataset is divided into training, validation, and testing subsets.

## Model Performance

The final model was evaluated on the held-out test dataset.

| Evaluation Metric | Result |
|---|---:|
| Test Accuracy | **95.96%** |
| Macro Precision | 96.43% |
| Macro Recall | 96.38% |
| Macro F1-Score | 96.35% |
| Weighted F1-Score | 95.92% |
| Correct Predictions | 736 |
| Incorrect Predictions | 31 |

These results represent performance on the project's held-out test split. They do not guarantee equivalent performance with unseen users or real-world camera conditions.

## Technical Pipeline

### 1. Image Preprocessing

- Load input images.
- Convert images to grayscale.
- Resize images to 64 × 64 pixels.
- Prepare images for feature extraction.

### 2. Feature Extraction

Custom NumPy-based Histogram of Oriented Gradients (HOG) feature extraction is used.

Configuration:

- Cell size: 8 × 8 pixels
- Orientation bins: 9
- Block size: 2 × 2 cells
- Feature vector length: 1,764

### 3. Model Training

A multiclass Logistic Regression classifier is implemented using NumPy.

The training workflow includes:

- Training-only feature standardization.
- Mini-batch optimization.
- Adam optimizer.
- Validation-based early stopping.

### 4. Model Evaluation

The trained model is evaluated using:

- Accuracy
- Macro precision
- Macro recall
- Macro F1-score
- Weighted F1-score
- Confusion matrix

## Confusion Matrix

The confusion matrix below presents the classification results across the 24 alphabet classes on the held-out test dataset.

![Indian Sign Language Confusion Matrix](reports/figures/confusion_matrix.png)

## Technology Stack

- Python
- NumPy
- Pillow
- Pandas
- Matplotlib
- Machine Learning
- Image Processing
- Histogram of Oriented Gradients (HOG)
- Multiclass Logistic Regression

## Project Structure

```text
PRAICP-1000-IndiSignLang/
│
├── artifacts/
├── data/
│   └── raw/
│
├── docs/
├── logs/
├── models/
│
├── reports/
│   ├── figures/
│   │   └── confusion_matrix.png
│   └── PROJECT_REPORT.md
│
├── src/
│   ├── preprocessing/
│   ├── features/
│   ├── models/
│   ├── evaluation/
│   └── utils/
│
├── tests/
│
├── .gitignore
├── README.md
└── requirements.txt
```

## Environment Setup

The project was developed and tested using Python on Windows.

Create and activate a virtual environment if setting up a fresh copy:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the project dependencies:

```powershell
pip install -r requirements.txt
```

## Automated Tests

Run the automated tests from the project root:

```powershell
python -m unittest discover -s tests -v
```

The project test suite covers:

- Class mapping
- HOG feature shape
- Invalid HOG dimensions
- Image preprocessing
- Saved model dimensions

## Code Validation

Compile the source and test modules:

```powershell
python -m compileall -q src tests
```

Check the prediction module's available command-line options:

```powershell
python -m src.predict --help
```

## Limitations and Future Scope

- The current model recognizes static alphabet images.
- J and Z are not included because they involve movement.
- Performance may vary with lighting, background, hand orientation, and camera quality.
- The current evaluation uses a held-out dataset split and does not establish real-world generalization.

Possible future improvements include:

- Dynamic gesture recognition for J and Z.
- Real-time webcam recognition.
- Evaluation using images from unseen signers.
- Deep-learning-based model comparisons.
- Deployment through a user-friendly application.

## Responsible Use

This project is an educational machine-learning prototype.

It is not a replacement for qualified sign-language interpreters or professional communication support. Predictions should be treated as model outputs and verified where accuracy is important.

## Author

**Siva Narayana Gali**

GitHub: https://github.com/Gali-3

## Project Information

**Project ID:** PRAICP-1000

**Project:** Indian Sign Language Alphabet Recognition

**Approach:** Image Processing, HOG Feature Extraction, and Multiclass Logistic Regression
