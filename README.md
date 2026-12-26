# Student Placement Predictor

A basic binary classification model built with `scikit-learn` that predicts whether a student gets placed based on their **CGPA** and **IQ**.

## Overview

This project walks through a complete beginner-friendly machine learning workflow:
1. Loading and cleaning tabular data (`placement.csv`)
2. Exploratory data analysis with a scatter plot (`matplotlib`)
3. Train/test split (90/10)
4. Feature scaling with `StandardScaler`
5. Training a `LogisticRegression` classifier
6. Evaluating model accuracy and visualizing the decision boundary (`mlxtend`)
7. Exporting the trained model with `pickle`

## Dataset

* **Source file:** `placement.csv` (100 rows)
* **Features (`X`):**
  * `cgpa` — Cumulative Grade Point Average (range: `3.3` – `8.5`, std: `1.14`)
  * `iq` — IQ score (range: `37.0` – `233.0`, std: `39.94`)
* **Target (`Y`):**
  * `placement` — Binary outcome (`1` = Placed, `0` = Not Placed)

*(The leading `Unnamed: 0` index column is dropped during preprocessing.)*

## Model & Results

* **Algorithm:** `LogisticRegression(penalty='l2', solver='lbfgs', C=1.0)` (`scikit-learn 1.6.1`)
* **Preprocessing:** `StandardScaler` (fit on training data only)
* **Train/Test Split:** 90 training samples / 10 test samples
* **Test Accuracy:** **80%** (`0.8`)

## Tech Stack

* Python 3
* `numpy` & `pandas`
* `matplotlib`
* `scikit-learn` (`1.6.1`)
* `mlxtend` (for `plot_decision_regions`)
* `pickle` (for model serialization)

## Usage

### 1. Install Dependencies
```bash
pip install numpy pandas matplotlib scikit-learn==1.6.1 mlxtend
