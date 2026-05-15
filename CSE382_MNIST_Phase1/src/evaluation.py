import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, ConfusionMatrixDisplay
)

CLASS_0 = 0
CLASS_1 = 1

_BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METRICS_DIR = os.path.join(_BASE_DIR, "outputs", "metrics")
PLOTS_DIR   = os.path.join(_BASE_DIR, "outputs", "plots")

os.makedirs(METRICS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "Accuracy":  accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall":    recall_score(y_true, y_pred, zero_division=0),
        "F1-score":  f1_score(y_true, y_pred, zero_division=0),
    }


def save_confusion_matrix(y_true, y_pred, title: str, filename: str):
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=[f"Digit {CLASS_0}", f"Digit {CLASS_1}"]
    )
    fig, ax = plt.subplots(figsize=(5, 4))
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(title, fontsize=11)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, filename)
    fig.savefig(path, dpi=100)
    plt.close(fig)
    print(f"[evaluation] Saved confusion matrix -> {path}")


def evaluate_and_record(model, X_test, y_test,
                        model_name: str, feature_name: str) -> dict:
    y_pred  = model.predict(X_test)
    metrics = compute_metrics(y_test, y_pred)

    safe_name = f"{model_name}_{feature_name}".replace(" ", "_")
    cm_title  = f"{model_name} | {feature_name}"
    save_confusion_matrix(y_test, y_pred, cm_title, f"cm_{safe_name}.png")

    row = {"Model": model_name, "Features": feature_name, **metrics}
    return row


def print_results_table(results: list):
    df = pd.DataFrame(results)
    df = df.sort_values("F1-score", ascending=False).reset_index(drop=True)
    for col in ["Accuracy", "Precision", "Recall", "F1-score"]:
        df[col] = df[col].map("{:.4f}".format)
    print("\n" + "="*72)
    print("PHASE 1 - EXPERIMENT RESULTS SUMMARY")
    print("="*72)
    print(df.to_string(index=False))
    print("="*72 + "\n")


def save_results_csv(results: list):
    df = pd.DataFrame(results)
    path = os.path.join(METRICS_DIR, "results.csv")
    df.to_csv(path, index=False)
    print(f"[evaluation] Results saved -> {path}")


def plot_metric_comparison(results: list):
    df = pd.DataFrame(results)
    df["Experiment"] = df["Model"] + "\n(" + df["Features"] + ")"
    df = df.sort_values("F1-score", ascending=False)

    fig, ax = plt.subplots(figsize=(14, 5))
    bars = ax.bar(df["Experiment"], df["F1-score"], color="#4C72B0", edgecolor="white")
    ax.set_ylim(0.85, 1.01)
    ax.set_ylabel("F1-score")
    ax.set_title("Phase 1: F1-score Comparison - All Experiments")
    ax.tick_params(axis="x", labelsize=7)
    for bar, val in zip(bars, df["F1-score"]):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                f"{val:.3f}", ha="center", va="bottom", fontsize=7)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "f1_comparison.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"[evaluation] F1 comparison chart saved -> {path}")
