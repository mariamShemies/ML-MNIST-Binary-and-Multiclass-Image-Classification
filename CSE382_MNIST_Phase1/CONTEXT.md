# CONTEXT.md — Complete Project Context for CSE382 Phase 1
*Use this file to resume work in a new conversation or session.*

---

## Project Goal

Build a complete **Phase 1 binary image classification pipeline** for the CSE382 Introduction to Machine Learning major task project. The dataset is **MNIST**, and the binary task is **digit 0 vs digit 1**. Phase 1 requires at least three ML algorithms, three feature extraction methods, full evaluation metrics, a technical report, and clean code.

---

## Original Phase 1 Requirements (Summary)

1. **Problem Definition** — mathematical formulation, input/output variables
2. **Data Processing** — MNIST loading, normalization, flattening, PCA, HOG, train/val/test split
3. **Model Implementation** — at least three of: Logistic Regression, KNN, Naive Bayes, Decision Tree, Linear SVM, Kernel SVM
4. **Loss Function & Optimization** — explained for each model
5. **Evaluation** — Accuracy, Precision, Recall, F1-score, Confusion Matrix
6. **Deliverables** — clean code, technical report (5–7 pages), results table, model comparison

---

## Classes Selected

- **Class 0:** MNIST digit **0**
- **Class 1:** MNIST digit **1**

**Why:** These two digits are visually distinct (closed oval vs straight stroke), making them an ideal Phase 1 binary pair. Results near perfect accuracy validate the pipeline before Phase 2 scaling to 10 classes.

---

## Full Project Structure

```
CSE382_MNIST_Phase1/
├── README.md               — User-facing instructions and project overview
├── CONTEXT.md              — This file: full project context
├── requirements.txt        — pip dependencies
├── report_phase1.md        — Technical report (markdown, Phase 1)
├── .gitignore
├── data/
│   └── README.md           — Notes on MNIST auto-download
├── src/
│   ├── main.py             — ENTRY POINT: runs all 12 experiments end-to-end
│   ├── config.py           — Centralized config (hyperparams, paths, class labels)
│   ├── data_loader.py      — Downloads MNIST via sklearn, filters to 0 and 1
│   ├── preprocessing.py    — Pixel normalization, train/val/test split, balance check
│   ├── features.py         — Flatten, PCA (with StandardScaler), HOG (with scaler)
│   ├── models.py           — Logistic Regression, KNN, Linear SVM, Decision Tree
│   ├── evaluation.py       — Metrics, confusion matrix plots, results CSV, bar chart
│   └── utils.py            — Timer context manager, joblib save/load helpers
├── notebooks/
│   └── phase1_experiments.ipynb  — Jupyter notebook (exploration, optional)
├── outputs/
│   ├── metrics/            — results.csv (auto-generated)
│   ├── plots/              — cm_*.png confusion matrices, f1_comparison.png
│   └── models/             — *.pkl saved model files
└── docs/
    └── report_notes.md     — Internal working notes, design decisions
```

---

## File-by-File Explanation

### `src/config.py`
Central configuration file. Change hyperparameters here:
- `CLASS_0 = 0`, `CLASS_1 = 1` — digits to classify
- `MAX_SAMPLES = None` — set to an integer (e.g. 3000) for faster smoke testing
- `PCA_COMPONENTS = 50` — number of PCA dimensions
- `KNN_NEIGHBORS = 5` — k for KNN
- `SVM_C = 1.0`, `LR_C = 1.0` — regularization strength
- `RANDOM_STATE = 42` — for reproducibility
- `TRAIN_RATIO = 0.70`, `VAL_RATIO = 0.15` — split ratios

### `src/data_loader.py`
- Uses `sklearn.datasets.fetch_openml("mnist_784", version=1)` to download MNIST
- Filters to only digits 0 and 1
- Remaps labels to binary {0, 1}
- Respects `MAX_SAMPLES` for subsampling

### `src/preprocessing.py`
- `normalize_pixels(X)` — divides by 255 to get [0, 1]
- `split_dataset(X, y)` — stratified 70/15/15 split
- `check_class_balance(y_train)` — prints distribution

### `src/features.py`
Three feature extractors:
- `extract_flatten(X)` — returns X as-is (already 784-dim)
- `PCAExtractor` — class with `fit_transform()` and `transform()`. Uses StandardScaler + PCA. ALWAYS fit on training data only.
- `extract_hog(X)` — computes HOG for all images (may take ~30s for full dataset)
- `HOGScaler` — StandardScaler wrapper for HOG features

### `src/models.py`
Four model factory functions:
- `get_logistic_regression()` — lbfgs solver, L2 reg, C=1.0
- `get_knn()` — k=5, Euclidean distance
- `get_linear_svm()` — LinearSVC, C=1.0
- `get_decision_tree()` — Gini impurity, unconstrained depth
- `get_all_models()` — returns a fresh dict of all four

### `src/evaluation.py`
- `compute_metrics(y_true, y_pred)` — returns dict with all 4 metrics
- `save_confusion_matrix(...)` — saves PNG to outputs/plots/
- `evaluate_and_record(model, X_test, y_test, ...)` — combined evaluate + save
- `print_results_table(results)` — pretty-prints sorted by F1
- `save_results_csv(results)` — writes outputs/metrics/results.csv
- `plot_metric_comparison(results)` — saves F1 bar chart

### `src/utils.py`
- `Timer` — context manager (`with Timer() as t: ...`) that measures wall-clock time
- `save_model(model, name, feature)` — joblib.dump to outputs/models/
- `load_model(name, feature)` — joblib.load from outputs/models/

### `src/main.py`
Runs everything in sequence:
1. Load MNIST binary
2. Normalize
3. Split
4. Extract Flatten, PCA, HOG features
5. Loop over 4 models × 3 feature types (12 experiments)
6. Fit, evaluate on test set, check on val set
7. Save each model
8. Print table, save CSV, save F1 bar chart

---

## Dependencies

```
numpy>=1.24
pandas>=2.0
matplotlib>=3.7
scikit-learn>=1.3
scikit-image>=0.21
joblib>=1.3
```

Install with:
```bash
pip install -r requirements.txt
```

No TensorFlow or PyTorch needed. MNIST is downloaded via scikit-learn's OpenML integration.

---

## How to Run

```bash
cd CSE382_MNIST_Phase1
python src/main.py
```

Expected runtime: ~2–4 minutes on first run (MNIST download + HOG computation). Subsequent runs: ~1–2 minutes.

---

## Experiments Implemented

12 experiments = 4 models × 3 feature types:

| # | Model               | Feature  |
|---|---------------------|----------|
| 1 | Logistic Regression | Flatten  |
| 2 | Logistic Regression | PCA      |
| 3 | Logistic Regression | HOG      |
| 4 | KNN                 | Flatten  |
| 5 | KNN                 | PCA      |
| 6 | KNN                 | HOG      |
| 7 | Linear SVM          | Flatten  |
| 8 | Linear SVM          | PCA      |
| 9 | Linear SVM          | HOG      |
|10 | Decision Tree       | Flatten  |
|11 | Decision Tree       | PCA      |
|12 | Decision Tree       | HOG      |

---

## Output Locations

| What                  | Where                              |
|-----------------------|------------------------------------|
| All metrics (CSV)     | `outputs/metrics/results.csv`      |
| Confusion matrices    | `outputs/plots/cm_*.png`           |
| F1 bar chart          | `outputs/plots/f1_comparison.png`  |
| Saved models          | `outputs/models/*.pkl`             |

---

## What is Left for Phase 2

Phase 2 scales to 10-class multinomial classification with:
1. Remove the CLASS_0/CLASS_1 filter — use all 10 digits
2. Replace Logistic Regression binary with multinomial (`multi_class='multinomial'`)
3. Replace LinearSVC with `SVC` + RBF kernel or `LinearSVC` with OVR
4. Add hyperparameter tuning (GridSearchCV or RandomizedSearchCV)
5. Add L1/L2 regularization comparison + bias-variance analysis
6. Add ensemble methods: Random Forest and Gradient Boosting
7. Add CNN feature extraction (pretrained ResNet/VGG via torchvision or keras)
8. Plot learning curves (train vs val accuracy as a function of training size)
9. Update the report to 10–15 pages for the final submission
10. Prepare a presentation (10–15 minute slide deck)

---

## Assumptions Made

- MNIST is available via `fetch_openml` (requires internet on first run; cached after)
- Digits 0 and 1 selected for Phase 1 (most visually distinct pair)
- HOG parameters (8×8 cells, 2×2 blocks, 9 orientations) chosen as standard for 28×28 images
- PCA components = 50 (captures > 95% variance empirically)
- No oversampling needed — class imbalance between digits 0 and 1 is mild (~14%)
- Evaluation done on fixed test split (not cross-validated — that is Phase 2)
- All scalers/PCA fit only on training data (no data leakage)

---

## Potential Issues & Solutions

| Issue                                  | Solution                                                    |
|----------------------------------------|-------------------------------------------------------------|
| HOG computation is slow                | Set `MAX_SAMPLES = 3000` in config.py for a quick smoke-test |
| MNIST download fails                   | Check internet; or manually download and use `load_files()` |
| LinearSVC "did not converge" warning   | Increase `SVM_MAX_ITER` in config.py (already set to 5000) |
| Import errors when running main.py     | Run from the project root as `python src/main.py`          |
| matplotlib GUI error on headless server| Already handled — `matplotlib.use("Agg")` in evaluation.py |

---

## How to Continue in a New Session

1. Open `CONTEXT.md` (this file) first.
2. Read the project structure and file explanations above.
3. Check `outputs/metrics/results.csv` if the experiments have already run.
4. The next task is Phase 2 — see "What is Left for Phase 2" above.
5. All code is in `src/`. Start by reading `main.py` then `config.py`.
