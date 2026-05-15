import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from skimage.feature import hog

PCA_COMPONENTS = 50

HOG_ORIENTATIONS    = 9
HOG_PIXELS_PER_CELL = (8, 8)
HOG_CELLS_PER_BLOCK = (2, 2)

RANDOM_STATE = 42


def extract_flatten(X: np.ndarray) -> np.ndarray:
    return X.reshape(X.shape[0], -1)


class PCAExtractor:
    def __init__(self, n_components: int = PCA_COMPONENTS):
        self.n_components = n_components
        self.scaler = StandardScaler()
        self.pca    = PCA(n_components=n_components, random_state=RANDOM_STATE)

    def fit_transform(self, X_train: np.ndarray) -> np.ndarray:
        X_scaled = self.scaler.fit_transform(X_train)
        X_pca    = self.pca.fit_transform(X_scaled)
        var_explained = self.pca.explained_variance_ratio_.sum()
        print(f"[features] PCA: {self.n_components} components explain "
              f"{var_explained*100:.1f} % of variance")
        return X_pca

    def transform(self, X: np.ndarray) -> np.ndarray:
        return self.pca.transform(self.scaler.transform(X))


def _compute_hog_single(img_flat: np.ndarray) -> np.ndarray:
    img = img_flat.reshape(28, 28)
    feat = hog(
        img,
        orientations=HOG_ORIENTATIONS,
        pixels_per_cell=HOG_PIXELS_PER_CELL,
        cells_per_block=HOG_CELLS_PER_BLOCK,
        block_norm="L2-Hys",
        feature_vector=True
    )
    return feat


def extract_hog(X: np.ndarray) -> np.ndarray:
    print(f"[features] Computing HOG for {X.shape[0]} images ...")
    hog_features = np.array([_compute_hog_single(x) for x in X])
    print(f"[features] HOG feature vector length: {hog_features.shape[1]}")
    return hog_features


class HOGScaler:
    def __init__(self):
        self.scaler = StandardScaler()

    def fit_transform(self, X_train: np.ndarray) -> np.ndarray:
        return self.scaler.fit_transform(X_train)

    def transform(self, X: np.ndarray) -> np.ndarray:
        return self.scaler.transform(X)
