# How to Run — CSE382 MNIST Project

## Prerequisites

Install all dependencies once:

```bash
pip install numpy scikit-learn scikit-image matplotlib pandas joblib
```

MNIST is downloaded automatically from OpenML on the first run and cached locally.

---

## Phase 1 — Binary Classification (Digits 0 vs 1)

**What it does:**
- Loads ~14,780 MNIST samples (digits 0 and 1 only)
- Extracts 3 feature types: Flatten (784-dim), PCA (50-dim), HOG (144-dim)
- Trains 4 numpy-only models: Logistic Regression, KNN, Linear SVM, Decision Tree
- Runs 12 experiments (4 models × 3 features)
- Saves confusion matrices, F1 comparison chart, results CSV, and model pkl files

**Run:**

```bash
cd CSE382_MNIST_Phase1
python -X utf8 src/main.py
```

> `-X utf8` is required on Windows to handle special characters in terminal output.

**Expected runtime:** ~35–60 seconds (HOG computation is the bottleneck)

**Outputs saved to `CSE382_MNIST_Phase1/outputs/`:**
```
outputs/
  metrics/
    results.csv              # all 12 experiment metrics
  plots/
    cm_<Model>_<Feature>.png # 12 confusion matrix images
    f1_comparison.png        # bar chart comparing all experiments
  models/
    <Model>_<Feature>.pkl    # 12 saved model files
```

---

## Phase 2 — Multi-class Classification (All 10 Digits)

**What it does:**
- Loads 15,000 MNIST samples balanced across all 10 digit classes (1,500 per class)
- Extracts 3 feature types: Flatten (784-dim), PCA (50-dim), HOG (144-dim)
- Trains 4 multi-class models:
  - **Softmax LR** — Multinomial logistic regression with softmax activation
  - **KNN** — Majority vote with bincount (naturally multi-class)
  - **Linear SVM** — One-vs-Rest (trains 10 binary SVMs per feature set)
  - **Decision Tree** — Multi-class Gini impurity
- Runs 12 main experiments (4 models × 3 features)
- Runs 3 improvements:
  1. **Learning Curves** — Train/val accuracy vs training set size for all 4 models
  2. **L1 vs L2 Regularization** — Bias-variance analysis by sweeping C for LR and SVM
  3. **Cross-Validation Hyperparameter Tuning** — 5-fold stratified CV grid search for all models

**Run:**

```bash
cd CSE382_MNIST_Phase2
python -X utf8 src/main.py
```

**Expected runtime:**
| Stage | Approx. time |
|---|---|
| MNIST download (first run only) | 1–3 min |
| HOG computation (3 splits × 15k images) | ~90 sec |
| 12 main experiments | 3–8 min |
| Learning curves (10 fractions × 4 models) | 3–5 min |
| Regularization sweep (10 C values × 2 models × 2 reg types) | 3–5 min |
| Cross-validation grid search | 5–10 min |
| **Total** | **~15–30 min** |

> KNN and Decision Tree are the slowest. Decision Tree on Flatten (784-dim) is the biggest bottleneck.

**Outputs saved to `CSE382_MNIST_Phase2/outputs/`:**
```
outputs/
  metrics/
    results.csv                          # 12 main experiment metrics
    regularization_flatten.csv           # L1/L2 sweep results
    cv_summary_flatten.csv               # best params per model from CV
  plots/
    cm_<Model>_<Feature>.png             # 12 confusion matrix heatmaps (10x10)
    f1_comparison.png                    # bar chart, all 12 experiments
    learning_curves/
      lc_flatten.png                     # 4-panel learning curve chart
    regularization/
      reg_flatten.png                    # L1 vs L2 bias-variance chart
    cross_validation/
      cv_<Model>_Flatten.png             # CV grid search bar chart per model
  models/
    <Model>_<Feature>.pkl                # 12 saved model files
```

---

## Project Structure

```
Intro to machine learning project/
  RUNNING.md                    <- this file
  CSE382_MNIST_Phase1/
    src/
      main.py                   <- Phase 1 entry point
      models.py                 <- LR, KNN, SVM, DT (binary, numpy-only)
      features.py               <- Flatten, PCA, HOG
      preprocessing.py          <- normalize + split
      evaluation.py             <- metrics + plots
      data_loader.py            <- loads digits 0 and 1
      utils.py                  <- Timer, save/load model
    outputs/                    <- generated on run
  CSE382_MNIST_Phase2/
    src/
      main.py                   <- Phase 2 entry point
      models.py                 <- Softmax LR, KNN, OvR SVM, DT (multi-class)
      features.py               <- same as Phase 1
      preprocessing.py          <- same as Phase 1
      evaluation.py             <- multi-class metrics (weighted avg)
      data_loader.py            <- loads all 10 classes
      utils.py                  <- same as Phase 1
      improvements/
        learning_curves.py      <- Improvement 1
        regularization.py       <- Improvement 2
        cross_validation.py     <- Improvement 3
    outputs/                    <- generated on run
```
