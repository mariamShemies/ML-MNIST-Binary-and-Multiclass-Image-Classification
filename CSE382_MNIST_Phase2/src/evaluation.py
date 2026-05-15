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

_BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METRICS_DIR = os.path.join(_BASE_DIR, "outputs", "metrics")
PLOTS_DIR   = os.path.join(_BASE_DIR, "outputs", "plots")

os.makedirs(METRICS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR,   exist_ok=True)


def compute_metrics(y_true, y_pred):
    return {
        "Accuracy":  accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "Recall":    recall_score(y_true, y_pred,    average="weighted", zero_division=0),
        "F1-score":  f1_score(y_true, y_pred,        average="weighted", zero_division=0),
    }


def save_confusion_matrix(y_true, y_pred, title, filename):
    cm   = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(8, 7))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=list(range(10)))
    disp.plot(ax=ax, colorbar=True, cmap="Blues", values_format="d")
    ax.set_title(title, fontsize=10)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, filename)
    fig.savefig(path, dpi=100)
    plt.close(fig)
    print(f"[evaluation] Saved confusion matrix -> {path}")


def evaluate_and_record(model, X_test, y_test, model_name, feature_name):
    y_pred  = model.predict(X_test)
    metrics = compute_metrics(y_test, y_pred)
    safe    = f"{model_name}_{feature_name}".replace(" ", "_")
    save_confusion_matrix(y_test, y_pred, f"{model_name} | {feature_name}", f"cm_{safe}.png")
    return {"Model": model_name, "Features": feature_name, **metrics}


def print_results_table(results):
    df = pd.DataFrame(results).sort_values("F1-score", ascending=False).reset_index(drop=True)
    for col in ["Accuracy", "Precision", "Recall", "F1-score"]:
        df[col] = df[col].map("{:.4f}".format)
    print("\n" + "="*72)
    print("PHASE 2 - EXPERIMENT RESULTS SUMMARY")
    print("="*72)
    print(df.to_string(index=False))
    print("="*72 + "\n")


def save_results_csv(results):
    df   = pd.DataFrame(results)
    path = os.path.join(METRICS_DIR, "results.csv")
    df.to_csv(path, index=False)
    print(f"[evaluation] Results saved -> {path}")


def plot_metric_comparison(results):
    df = pd.DataFrame(results)
    df["Experiment"] = df["Model"] + "\n(" + df["Features"] + ")"
    df = df.sort_values("F1-score", ascending=False)

    fig, ax = plt.subplots(figsize=(14, 5))
    bars = ax.bar(df["Experiment"], df["F1-score"].astype(float),
                  color="#4C72B0", edgecolor="white")
    ax.set_ylabel("F1-score (weighted)")
    ax.set_title("Phase 2: F1-score Comparison -- All Experiments")
    ax.tick_params(axis="x", labelsize=7)
    for bar, val in zip(bars, df["F1-score"].astype(float)):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002,
                f"{val:.3f}", ha="center", va="bottom", fontsize=7)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "f1_comparison.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"[evaluation] F1 comparison chart saved -> {path}")
