import numpy as np
from sklearn.model_selection import train_test_split

TRAIN_RATIO  = 0.70
VAL_RATIO    = 0.15
RANDOM_STATE = 42


def normalize_pixels(X):
    return X.astype(np.float32) / 255.0


def split_dataset(X, y):
    test_ratio = 1.0 - TRAIN_RATIO - VAL_RATIO
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_ratio, random_state=RANDOM_STATE, stratify=y
    )
    val_size = VAL_RATIO / (TRAIN_RATIO + VAL_RATIO)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_size, random_state=RANDOM_STATE, stratify=y_temp
    )
    print(f"[preprocessing] train={len(X_train)} | val={len(X_val)} | test={len(X_test)}")
    return X_train, X_val, X_test, y_train, y_val, y_test


def check_class_balance(y_train):
    unique, counts = np.unique(y_train, return_counts=True)
    total = len(y_train)
    print("[preprocessing] Training set class distribution:")
    for cls, cnt in zip(unique, counts):
        print(f"  class {cls}: {cnt} samples ({100*cnt/total:.1f}%)")
