"""
Improvement 2: L1 vs L2 Regularization + Bias-Variance Analysis
Sweep the regularization strength C for Softmax LR and OvR SVM,
comparing L1 and L2 penalties, and plotting train vs val accuracy
to illustrate the bias-variance tradeoff.
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from metrics import accuracy_score

_SRC_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_BASE_DIR = os.path.dirname(_SRC_DIR)
sys.path.insert(0, _SRC_DIR)

from models import SoftmaxRegression, OvRLinearSVM

PLOTS_DIR   = os.path.join(_BASE_DIR, "outputs", "plots", "regularization")
METRICS_DIR = os.path.join(_BASE_DIR, "outputs", "metrics")
os.makedirs(PLOTS_DIR,   exist_ok=True)
os.makedirs(METRICS_DIR, exist_ok=True)

# Range of C values: small C = strong regularization (high bias), large C = weak (high variance)
C_VALUES = [0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0]
N_ITERS  = 100   # reduced for speed; enough to show the regularization effect


def run(X_train, y_train, X_val, y_val, feature_name="Flatten"):
    print(f"\n[regularization] L1 vs L2 sweep on {feature_name} features ...")

    results = {}
    for model_name, ModelClass, default_lr in [
        ("Softmax LR",  SoftmaxRegression, 0.1),
        ("Linear SVM",  OvRLinearSVM,      0.01),
    ]:
        print(f"  {model_name} ", end="", flush=True)
        rec = {"C": C_VALUES}

        for reg in ("l1", "l2"):
            train_accs, val_accs = [], []
            for C in C_VALUES:
                m = ModelClass(lr=default_lr, n_iters=N_ITERS, C=C, reg=reg)
                m.fit(X_train, y_train)
                train_accs.append(accuracy_score(y_train, m.predict(X_train)))
                val_accs.append(accuracy_score(y_val,   m.predict(X_val)))
                print(".", end="", flush=True)
            rec[f"train_{reg}"] = train_accs
            rec[f"val_{reg}"]   = val_accs

        results[model_name] = rec
        print(" done")

    _plot(results, feature_name)
    _save_csv(results, feature_name)
    _print_summary(results)
    return results


def _plot(results, feature_name):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, (model_name, rec) in zip(axes, results.items()):
        C_vals = rec["C"]
        ax.plot(C_vals, rec["train_l2"], "o-",  color="#2563EB", linewidth=1.8, label="Train L2")
        ax.plot(C_vals, rec["val_l2"],   "o--", color="#2563EB", linewidth=1.8, alpha=0.55, label="Val L2")
        ax.plot(C_vals, rec["train_l1"], "s-",  color="#DC2626", linewidth=1.8, label="Train L1")
        ax.plot(C_vals, rec["val_l1"],   "s--", color="#DC2626", linewidth=1.8, alpha=0.55, label="Val L1")
        ax.axvline(x=1.0, color="grey", linestyle=":", linewidth=1, label="C=1 (default)")
        ax.set_xscale("log")
        ax.set_xlabel("C  (larger = less regularization)")
        ax.set_ylabel("Accuracy")
        ax.set_title(f"{model_name} -- L1 vs L2 Regularization", fontsize=11, fontweight="bold")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        ax.set_ylim(0.0, 1.05)

    fig.suptitle(f"Bias-Variance via Regularization Strength -- {feature_name} Features",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, f"reg_{feature_name.lower()}.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"[regularization] Chart saved -> {path}")


def _save_csv(results, feature_name):
    import pandas as pd
    rows = []
    for model_name, rec in results.items():
        for i, C in enumerate(rec["C"]):
            rows.append({
                "Model":      model_name,
                "Features":   feature_name,
                "C":          C,
                "Train_L2":   rec["train_l2"][i],
                "Val_L2":     rec["val_l2"][i],
                "Train_L1":   rec["train_l1"][i],
                "Val_L1":     rec["val_l1"][i],
            })
    df   = pd.DataFrame(rows)
    path = os.path.join(METRICS_DIR, f"regularization_{feature_name.lower()}.csv")
    df.to_csv(path, index=False)
    print(f"[regularization] CSV saved -> {path}")


def _print_summary(results):
    print("\n  Best validation accuracy per model and regularization type:")
    for model_name, rec in results.items():
        for reg in ("l1", "l2"):
            best_idx = int(np.argmax(rec[f"val_{reg}"]))
            print(f"  {model_name} {reg.upper():>2}: best val={rec[f'val_{reg}'][best_idx]:.4f} "
                  f"at C={rec['C'][best_idx]}")
