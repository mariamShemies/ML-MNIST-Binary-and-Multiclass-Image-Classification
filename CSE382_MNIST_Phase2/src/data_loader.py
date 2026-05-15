import numpy as np
from sklearn.datasets import fetch_openml

N_CLASSES    = 10
MAX_SAMPLES  = 15000   # balanced: 1500 per class
RANDOM_STATE = 42


def load_mnist():
    print("[data_loader] Fetching MNIST (all 10 classes) ... (cached after first run)")
    mnist  = fetch_openml("mnist_784", version=1, as_frame=False, parser="auto")
    X_full = mnist.data.astype(np.uint8)
    y_full = mnist.target.astype(int)

    # Balanced subsample: equal samples per class
    per_class = MAX_SAMPLES // N_CLASSES
    rng       = np.random.default_rng(RANDOM_STATE)
    indices   = []
    for c in range(N_CLASSES):
        class_idx = np.where(y_full == c)[0]
        chosen    = rng.choice(class_idx, size=min(per_class, len(class_idx)), replace=False)
        indices.append(chosen)
    idx = np.concatenate(indices)
    rng.shuffle(idx)
    X, y = X_full[idx], y_full[idx]

    print(f"[data_loader] {len(X)} samples | classes: {sorted(np.unique(y).tolist())}")
    for c in range(N_CLASSES):
        print(f"  class {c}: {(y == c).sum()} samples")
    return X, y
