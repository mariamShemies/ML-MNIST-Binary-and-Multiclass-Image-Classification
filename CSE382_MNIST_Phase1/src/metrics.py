import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay


def accuracy_score(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return (y_true == y_pred).mean()


def confusion_matrix(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    classes = np.unique(np.concatenate([y_true, y_pred]))
    n = len(classes)
    cm = np.zeros((n, n), dtype=int)
    idx = {c: i for i, c in enumerate(classes)}
    for t, p in zip(y_true, y_pred):
        cm[idx[t], idx[p]] += 1
    return cm


def precision_score(y_true, y_pred, zero_division=0):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    tp = ((y_pred == 1) & (y_true == 1)).sum()
    fp = ((y_pred == 1) & (y_true == 0)).sum()
    return float(tp / (tp + fp)) if (tp + fp) > 0 else float(zero_division)


def recall_score(y_true, y_pred, zero_division=0):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    tp = ((y_pred == 1) & (y_true == 1)).sum()
    fn = ((y_pred == 0) & (y_true == 1)).sum()
    return float(tp / (tp + fn)) if (tp + fn) > 0 else float(zero_division)


def f1_score(y_true, y_pred, zero_division=0):
    p = precision_score(y_true, y_pred, zero_division)
    r = recall_score(y_true, y_pred, zero_division)
    return 2 * p * r / (p + r) if (p + r) > 0 else float(zero_division)
