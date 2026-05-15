import numpy as np
from sklearn.datasets import fetch_openml

CLASS_0 = 0
CLASS_1 = 1

MAX_SAMPLES = None

RANDOM_STATE = 42


def load_mnist_binary():
    print("[data_loader] Fetching MNIST from OpenML ... (cached after first run)")
    mnist = fetch_openml("mnist_784", version=1, as_frame=False, parser="auto")

    X_full = mnist.data.astype(np.uint8)
    y_full = mnist.target.astype(int)

    # Keep only digits 0 and 1
    mask = (y_full == CLASS_0) | (y_full == CLASS_1)
    X = X_full[mask]
    y = y_full[mask]

    y = (y == CLASS_1).astype(int)

    if MAX_SAMPLES is not None and MAX_SAMPLES < len(X):
        rng = np.random.default_rng(RANDOM_STATE)
        idx = rng.choice(len(X), MAX_SAMPLES, replace=False)
        idx.sort()
        X, y = X[idx], y[idx]
        print(f"[data_loader] Subsampled to {MAX_SAMPLES} examples.")

    print(f"[data_loader] Binary dataset: {X.shape[0]} samples "
          f"(class {CLASS_0}: {(y==0).sum()} | class {CLASS_1}: {(y==1).sum()})")
    return X, y
