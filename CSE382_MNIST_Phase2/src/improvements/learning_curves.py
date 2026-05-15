"""
Improvement 1: Learning Curves
Train each model on increasing fractions of training data and plot
train vs. validation accuracy to diagnose overfitting / underfitting.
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

PLOTS_DIR = os.path.join(_BASE_DIR, "outputs", "plots", "learning_curves")
os.makedirs(PLOTS_DIR, exist_ok=True)

FRACTIONS    = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
RANDOM_STATE = 42


def run(model_factories, X_train, y_train, X_val, y_val, feature_name="Flatten"):
    """
    model_factories: dict of { name: callable() -> untrained model }
    Trains each model on increasing subsets of X_train, records train/val accuracy.
    """
    print(f"\n[learning_curves] Running on {feature_name} features ...")
    rng     = np.random.default_rng(RANDOM_STATE)
    n       = len(X_train)
    results = {}

    for name, factory in model_factories.items():
        print(f"  {name} ", end="", flush=True)
        train_scores, val_scores = [], []

        for frac in FRACTIONS:
            n_use = max(int(n * frac), 10 * len(np.unique(y_train)))
            idx   = rng.choice(n, min(n_use, n), replace=False)

            m = factory()
            m.fit(X_train[idx], y_train[idx])

            train_scores.append(accuracy_score(y_train[idx], m.predict(X_train[idx])))
            val_scores.append(accuracy_score(y_val, m.predict(X_val)))
            print(".", end="", flush=True)

        results[name] = (train_scores, val_scores)
        print(" done")

    _plot(results, n, feature_name)
    _print_summary(results, n, feature_name)
    return results


def _plot(results, n_total, feature_name):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    axes = axes.flatten()
    sizes = [max(int(n_total * f), 100) for f in FRACTIONS]

    for ax, (name, (train_s, val_s)) in zip(axes, results.items()):
        ax.plot(sizes, train_s, "o-",  color="#2563EB", label="Train",      linewidth=1.8)
        ax.plot(sizes, val_s,   "s--", color="#DC2626", label="Validation", linewidth=1.8)
        ax.set_title(name, fontsize=11, fontweight="bold")
        ax.set_xlabel("Training samples")
        ax.set_ylabel("Accuracy")
        ax.legend(fontsize=9)
        ax.set_ylim(0.4, 1.02)
        ax.grid(alpha=0.3)

    fig.suptitle(f"Learning Curves -- {feature_name} Features (Phase 2, 10-class)",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, f"lc_{feature_name.lower()}.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"[learning_curves] Chart saved -> {path}")


def _print_summary(results, n_total, feature_name):
    print(f"\n  Learning Curve Summary ({feature_name}):")
    print(f"  {'Model':<18} {'Train@10%':>9} {'Train@100%':>10} {'Val@10%':>8} {'Val@100%':>9} {'Gap@100%':>9}")
    print("  " + "-"*66)
    for name, (train_s, val_s) in results.items():
        gap = train_s[-1] - val_s[-1]
        print(f"  {name:<18} {train_s[0]:>9.4f} {train_s[-1]:>10.4f} "
              f"{val_s[0]:>8.4f} {val_s[-1]:>9.4f} {gap:>9.4f}")
