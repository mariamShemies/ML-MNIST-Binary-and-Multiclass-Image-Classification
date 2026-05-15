# CSE382 — Phase 1: MNIST Binary Image Classification

**Course:** CSE382 Introduction to Machine Learning — Spring 2026  
**Task:** Major Task Project — Phase 1 (Milestone 1)  
**Dataset:** MNIST (digits 0 vs 1)

---

## Project Description

This project builds a complete binary image classification pipeline using the MNIST handwritten digit dataset. We classify images of digit **0** versus digit **1** using three feature extraction methods (Flatten, PCA, HOG) and four machine learning models (Logistic Regression, KNN, Linear SVM, Decision Tree).

---

## Requirements

- Python 3.10 or higher
- Internet connection on first run (to download MNIST via scikit-learn)

---

## Installation

```bash
# 1. Clone or navigate to the project folder
cd CSE382_MNIST_Phase1

# 2. (Optional but recommended) Create a virtual environment
python -m venv venv
venv\Scripts\activate      # Windows
# source venv/bin/activate  # Mac/Linux

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Running the Experiment

```bash
python src/main.py
```

This will:
1. Download MNIST automatically (cached after first run)
2. Filter for digits 0 and 1
3. Normalize pixel values and split into train/val/test
4. Extract Flatten, PCA, and HOG features
5. Train 4 models × 3 feature types = **12 experiments**
6. Save confusion matrix plots to `outputs/plots/`
7. Save all metrics to `outputs/metrics/results.csv`
8. Save trained models to `outputs/models/`
9. Print a full comparison table to the terminal

First run takes ~2–3 minutes (MNIST download + HOG computation). Subsequent runs are faster due to caching.

---

## Output Files

| Location                          | Contents                                  |
|-----------------------------------|-------------------------------------------|
| `outputs/metrics/results.csv`     | All experiment metrics (Accuracy, F1, …) |
| `outputs/plots/cm_*.png`          | Confusion matrix images (12 files)        |
| `outputs/plots/f1_comparison.png` | Bar chart: F1-score all experiments       |
| `outputs/models/*.pkl`            | Saved trained models (joblib format)      |

---

## Project Structure

```
CSE382_MNIST_Phase1/
├── README.md               ← This file
├── CONTEXT.md              ← Full context for continuing later
├── requirements.txt        ← Python dependencies
├── report_phase1.md        ← Technical report (Phase 1)
├── .gitignore
├── data/
│   └── README.md           ← Dataset info (auto-downloaded)
├── src/
│   ├── main.py             ← Entry point — run this
│   ├── config.py           ← All hyperparameters and paths
│   ├── data_loader.py      ← Downloads and filters MNIST
│   ├── preprocessing.py    ← Normalization, splitting, balance check
│   ├── features.py         ← Flatten, PCA, HOG extraction
│   ├── models.py           ← Model definitions (LR, KNN, SVM, DT)
│   ├── evaluation.py       ← Metrics, confusion matrix, result table
│   └── utils.py            ← Timer, model save/load
├── notebooks/
│   └── phase1_experiments.ipynb  ← Optional Jupyter exploration
├── outputs/
│   ├── metrics/            ← results.csv
│   ├── plots/              ← confusion matrices, charts
│   └── models/             ← saved .pkl files
└── docs/
    └── report_notes.md     ← Working notes and design decisions
```

---

## Report

The full technical report is in [`report_phase1.md`](report_phase1.md).  
After running `main.py`, replace the approximate values in the Results table with the exact values from `outputs/metrics/results.csv`.

---

## Phase 2 Preview

Phase 2 will extend this pipeline to **10-class multinomial classification** with hyperparameter tuning, ensemble methods, CNN feature extraction, and learning curve analysis.
