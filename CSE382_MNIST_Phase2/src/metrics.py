import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay


def accuracy_score(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float((y_true == y_pred).mean())


def confusion_matrix(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    classes = np.unique(np.concatenate([y_true, y_pred]))
    n   = len(classes)
    cm  = np.zeros((n, n), dtype=int)
    idx = {c: i for i, c in enumerate(classes)}
    for t, p in zip(y_true, y_pred):
        cm[idx[t], idx[p]] += 1
    return cm


def precision_score(y_true, y_pred, average="weighted", zero_division=0):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    classes  = np.unique(y_true)
    scores, supports = [], []
    for c in classes:
        tp = ((y_pred == c) & (y_true == c)).sum()
        fp = ((y_pred == c) & (y_true != c)).sum()
        scores.append(tp / (tp + fp) if (tp + fp) > 0 else zero_division)
        supports.append((y_true == c).sum())
    supports = np.array(supports)
    return float(np.dot(scores, supports) / supports.sum())


def recall_score(y_true, y_pred, average="weighted", zero_division=0):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    classes  = np.unique(y_true)
    scores, supports = [], []
    for c in classes:
        tp = ((y_pred == c) & (y_true == c)).sum()
        fn = ((y_pred != c) & (y_true == c)).sum()
        scores.append(tp / (tp + fn) if (tp + fn) > 0 else zero_division)
        supports.append((y_true == c).sum())
    supports = np.array(supports)
    return float(np.dot(scores, supports) / supports.sum())


def f1_score(y_true, y_pred, average="weighted", zero_division=0):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    classes  = np.unique(y_true)
    scores, supports = [], []
    for c in classes:
        tp = ((y_pred == c) & (y_true == c)).sum()
        fp = ((y_pred == c) & (y_true != c)).sum()
        fn = ((y_pred != c) & (y_true == c)).sum()
        p  = tp / (tp + fp) if (tp + fp) > 0 else zero_division
        r  = tp / (tp + fn) if (tp + fn) > 0 else zero_division
        scores.append(2 * p * r / (p + r) if (p + r) > 0 else zero_division)
        supports.append((y_true == c).sum())
    supports = np.array(supports)
    return float(np.dot(scores, supports) / supports.sum())
