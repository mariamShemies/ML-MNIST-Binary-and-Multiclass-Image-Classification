import time
import os
import joblib

_BASE_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(_BASE_DIR, "outputs", "models")

os.makedirs(MODELS_DIR, exist_ok=True)


class Timer:
    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, *_):
        self.elapsed = time.perf_counter() - self._start

    def __str__(self):
        return f"{self.elapsed:.2f}s"


def save_model(model, name: str, feature: str):
    filename = f"{name}_{feature}.pkl".replace(" ", "_")
    path = os.path.join(MODELS_DIR, filename)
    joblib.dump(model, path)
    print(f"[utils] Model saved -> {path}")


def load_model(name: str, feature: str):
    filename = f"{name}_{feature}.pkl".replace(" ", "_")
    path = os.path.join(MODELS_DIR, filename)
    return joblib.load(path)
