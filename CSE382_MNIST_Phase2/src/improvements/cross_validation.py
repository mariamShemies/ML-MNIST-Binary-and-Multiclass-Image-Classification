"""
Improvement 3: Hyperparameter Tuning with Stratified K-Fold Cross-Validation
Implements k-fold CV from scratch (no sklearn cross_val_score).
Grid-searches key hyperparameters for each model, then retrains the best
configuration on the full training set and reports test accuracy.
"""

import os
import sys
import itertools
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from metrics import accuracy_score

_SRC_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_BASE_DIR = os.path.dirname(_SRC_DIR)
sys.path.insert(0, _SRC_DIR)

from models import SoftmaxRegression, KNN, OvRLinearSVM, DecisionTree

PLOTS_DIR   = os.path.join(_BASE_DIR, "outputs", "plots", "cross_validation")
METRICS_DIR = os.path.join(_BASE_DIR, "outputs", "metrics")
os.makedirs(PLOTS_DIR,   exist_ok=True)
os.makedirs(METRICS_DIR, exist_ok=True)

N_FOLDS      = 5
RANDOM_STATE = 42

# Hyperparameter grids
PARAM_GRIDS = {
    "Softmax LR": {
        "lr":      [0.01, 0.1],
        "n_iters": [150],
        "C":       [0.1, 1.0, 10.0],
        "reg":     ["l2"],
    },
    "KNN": {
        "k": [3, 5, 7, 10, 15],
    },
    "Linear SVM": {
        "lr":      [0.001, 0.01],
        "n_iters": [150],
        "C":       [0.1, 1.0, 10.0],
        "reg":     ["l2"],
    },
    "Decision Tree": {
        "max_depth":    [5, 10, 15, 20],
        "n_thresholds": [10],
    },
}

MODEL_CLASSES = {
    "Softmax LR":    SoftmaxRegression,
    "KNN":           KNN,
    "Linear SVM":    OvRLinearSVM,
    "Decision Tree": DecisionTree,
}


# ── Stratified k-fold split (from scratch) ───────────────────────────────────

def _stratified_kfold(y, k=N_FOLDS):
    """
    Assign each sample a fold ID while preserving class ratios.
    Returns list of (train_idx, val_idx) tuples.
    """
    rng      = np.random.default_rng(RANDOM_STATE)
    fold_ids = np.zeros(len(y), dtype=int)

    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        for fold_i, chunk in enumerate(np.array_split(idx, k)):
            fold_ids[chunk] = fold_i

    splits = []
    for i in range(k):
        val_mask = fold_ids == i
        splits.append((np.where(~val_mask)[0], np.where(val_mask)[0]))
    return splits


def _cross_validate(factory, X, y):
    """Run k-fold CV, return (mean_accuracy, std_accuracy)."""
    splits = _stratified_kfold(y, N_FOLDS)
    scores = []
    for train_idx, val_idx in splits:
        m = factory()
        m.fit(X[train_idx], y[train_idx])
        scores.append(accuracy_score(y[val_idx], m.predict(X[val_idx])))
    return float(np.mean(scores)), float(np.std(scores))


def _expand_grid(param_grid):
    keys   = list(param_grid.keys())
    combos = list(itertools.product(*param_grid.values()))
    return [dict(zip(keys, c)) for c in combos]


# ── Main entry point ─────────────────────────────────────────────────────────

def run(X_train, y_train, X_test, y_test, feature_name="Flatten"):
    print(f"\n[cross_validation] {N_FOLDS}-fold CV grid search on {feature_name} features ...")

    all_rows    = []
    best_models = {}

    for model_name, param_grid in PARAM_GRIDS.items():
        cls        = MODEL_CLASSES[model_name]
        param_list = _expand_grid(param_grid)
        print(f"\n  {model_name} -- {len(param_list)} configurations x {N_FOLDS} folds")

        best_cv_score, best_params, fold_records = -1, None, []

        for params in param_list:
            from functools import partial
            factory    = partial(cls, **params)
            mean_acc, std_acc = _cross_validate(factory, X_train, y_train)
            fold_records.append({**params, "cv_mean": mean_acc, "cv_std": std_acc})
            print(f"    params={params}  CV={mean_acc:.4f}(+-{std_acc:.4f})")

            if mean_acc > best_cv_score:
                best_cv_score = mean_acc
                best_params   = params

        # Retrain best on full training set, evaluate on test set
        best_model = cls(**best_params)
        best_model.fit(X_train, y_train)
        test_acc = accuracy_score(y_test, best_model.predict(X_test))
        best_models[model_name] = best_model

        print(f"  --> Best: {best_params}")
        print(f"      CV accuracy: {best_cv_score:.4f}  |  Test accuracy: {test_acc:.4f}")

        all_rows.append({
            "Model":        model_name,
            "Best Params":  str(best_params),
            "CV Accuracy":  round(best_cv_score, 4),
            "Test Accuracy": round(test_acc, 4),
        })

        _plot_param_sweep(fold_records, model_name, feature_name)

    _save_summary(all_rows, feature_name)
    _print_summary(all_rows)
    return all_rows, best_models


def _plot_param_sweep(fold_records, model_name, feature_name):
    """Bar chart of CV accuracy for each parameter combination."""
    labels = [str({k: v for k, v in r.items() if k not in ("cv_mean", "cv_std")})
              for r in fold_records]
    means  = [r["cv_mean"] for r in fold_records]
    stds   = [r["cv_std"]  for r in fold_records]

    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 1.5), 5))
    x = np.arange(len(labels))
    ax.bar(x, means, yerr=stds, capsize=4, color="#4C72B0", edgecolor="white", error_kw={"linewidth": 1.2})
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("CV Accuracy")
    ax.set_title(f"{model_name} -- CV Grid Search ({feature_name})", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    bottom = max(0.0, min(means) - 0.05)
    ax.set_ylim(bottom, min(1.01, max(means) + 0.05))
    plt.tight_layout()
    safe = f"{model_name}_{feature_name}".replace(" ", "_")
    path = os.path.join(PLOTS_DIR, f"cv_{safe}.png")
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print(f"[cross_validation] Chart saved -> {path}")


def _save_summary(rows, feature_name):
    df   = pd.DataFrame(rows)
    path = os.path.join(METRICS_DIR, f"cv_summary_{feature_name.lower()}.csv")
    df.to_csv(path, index=False)
    print(f"\n[cross_validation] Summary saved -> {path}")


def _print_summary(rows):
    print("\n  Cross-Validation Summary:")
    print(f"  {'Model':<18} {'CV Accuracy':>12} {'Test Accuracy':>14}")
    print("  " + "-"*46)
    for r in rows:
        print(f"  {r['Model']:<18} {r['CV Accuracy']:>12.4f} {r['Test Accuracy']:>14.4f}")
