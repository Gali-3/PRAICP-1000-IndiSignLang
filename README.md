# Indian Sign Language (ISL) Alphabet Recognition

A computer vision and machine learning project that recognizes isolated Indian Sign Language alphabet hand gestures from static images.

## Project Overview

This project implements an image classification pipeline for recognizing 24 ISL alphabet classes using image preprocessing, Histogram of Oriented Gradients (HOG) feature extraction, and a NumPy-based multiclass logistic regression classifier.

The implementation emphasizes reproducible data preparation, independent model evaluation, automated testing, and a command-line prediction interface.

## Dataset

- **Dataset:** DataMites Indian Sign Language Recognition dataset
- **Total valid images:** 4,972
- **Classes:** 24
- **Included classes:** A?I and K?Y
- **Excluded letters:** J and Z
- **Corrupt images:** 0

Dataset source: [DataMites ISL project dataset](https://d3ilbtxij3aepc.cloudfront.net/projects/AI-Capstone-Projects/PRAICP-1000-IndiSignLang.zip)

The dataset is divided into training, validation, and test subsets using a reproducible stratified per-class split.

| Split | Images | Percentage |
|---|---:|---:|
| Training | 3,469 | 70% approximately |
| Validation | 736 | 15% approximately |
| Testing | 767 | 15% approximately |
| **Total** | **4,972** | **100%** |

## Model Performance

The final model was evaluated on the held-out test dataset.

| Evaluation metric | Result |
|---|---:|
| Test accuracy | **95.96%** |
| Macro precision | 96.43% |
| Macro recall | 96.38% |
| Macro F1-score | 96.35% |
| Weighted F1-score | 95.92% |
| Correct predictions | 736 |
| Incorrect predictions | 31 |
| Test samples | 767 |

These results describe performance on this dataset's held-out test split. They do not guarantee the same performance on images captured in different environments.

## Technical Pipeline

1. **Image preprocessing**
   - Convert images to grayscale.
   - Preserve aspect ratio during resizing.
   - Resize and pad images to 64 ? 64 pixels.
   - Use LANCZOS interpolation.

2. **Feature extraction**
   - Implement Histogram of Oriented Gradients using NumPy.
   - Cell size: 8 ? 8 pixels.
   - Orientation bins: 9.
   - Block size: 2 ? 2 cells.
   - L2-Hys block normalization.
   - Extract 1,764 features per image.

3. **Model training**
   - Multiclass logistic regression implemented using NumPy.
   - Adam optimizer.
   - Mini-batch training.
   - Training-set feature standardization.
   - Validation-based early stopping.

4. **Model evaluation**
   - Accuracy.
   - Macro precision, recall and F1-score.
   - Weighted F1-score.
   - Per-class metrics.
   - Confusion matrix.

5. **Image prediction**
   - Load a static image.
   - Apply the same preprocessing and HOG extraction.
   - Load the saved model parameters.
   - Display the predicted alphabet and top three model scores.

## Technology Stack

- Python
- NumPy
- Pandas
- Pillow
- Matplotlib
- Python unittest

The feature extraction and classification implementation uses NumPy rather than Scikit-learn or a deep learning framework.

## Project Structure

`	ext
PRAICP-1000-IndiSignLang/
?
??? artifacts/
?   ??? class_names.json
?   ??? processed_dataset.npz
?   ??? hog_features.npz
?   ??? training_report.json
?
??? data/
?   ??? raw/
?       ??? Data/
?
??? docs/
?
??? logs/
?
??? models/
?   ??? isl_logistic_regression.npz
?
??? reports/
?   ??? figures/
?   ?   ??? confusion_matrix.png
?   ??? dataset_metadata.csv
?   ??? evaluation_metrics.json
?   ??? per_class_metrics.csv
?   ??? confusion_matrix.csv
?
??? src/
?   ??? config.py
?   ??? predict.py
?   ??? preprocessing/
?   ?   ??? prepare_dataset.py
?   ??? features/
?   ?   ??? hog_extractor.py
?   ?   ??? build_features.py
?   ??? models/
?   ?   ??? train_model.py
?   ??? evaluation/
?       ??? evaluate_model.py
?
??? tests/
    ??? test_pipeline.py
`

## Setup

Python and the required packages must be installed.

Clone the repository and open its project directory:

`ash
git clone https://github.com/Gali-3/PRAICP-1000-IndiSignLang.git
cd PRAICP-1000-IndiSignLang
`

Create and activate a virtual environment on Windows:

`powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
`

Install dependencies:

`powershell
python -m pip install -r requirements.txt
`

Download and extract the dataset into:

`	ext
data/raw/Data/
`

The extracted directory must contain one folder per alphabet class.

## Run the Pipeline

Prepare the dataset:

`powershell
python -m src.preprocessing.prepare_dataset
`

Extract HOG features:

`powershell
python -m src.features.build_features
`

Train the classifier:

`powershell
python -m src.models.train_model
`

Evaluate the trained model:

`powershell
python -m src.evaluation.evaluate_model
`

## Predict an Image

After training, run:

`powershell
python -m src.predict "path/to/hand_sign_image.jpg"
`

Example on Windows:

`powershell
python -m src.predict ".\data\raw\Data\A\001.jpg"
`

The program displays the predicted alphabet and the three highest softmax scores.

**Note:** Softmax scores are model outputs and are not calibrated probabilities.

## Run Automated Tests

`powershell
python -m unittest discover -s tests -v
`

The current automated test suite contains five tests covering image preprocessing, HOG feature extraction, invalid input dimensions, class mapping, and saved model dimensions.

## Limitations and Future Scope

- The current implementation recognizes isolated static alphabet gestures.
- It does not recognize continuous sign-language sequences.
- It does not translate complete sentences.
- Real-time webcam recognition has not been implemented or evaluated.
- Performance may vary with lighting, camera quality, backgrounds, hand orientation, and unseen users.
- The current 24-class dataset does not include J and Z.

Potential future improvements include testing on independent user-captured images, webcam-based recognition, temporal gesture recognition, and broader dataset evaluation.

## Responsible Use

This project is an educational machine learning prototype. It is not a replacement for qualified sign-language interpreters or a validated accessibility communication system.

## Author

**Siva Narayana Gali**

- GitHub: [Gali-3](https://github.com/Gali-3)
- LinkedIn: [Siva Narayana Gali](https://www.linkedin.com/in/siva-narayana-gali/)

---

*Developed as an Indian Sign Language Recognition machine learning project.*
