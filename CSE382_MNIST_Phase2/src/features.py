import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from skimage.feature import hog

PCA_COMPONENTS      = 50
HOG_ORIENTATIONS    = 9
HOG_PIXELS_PER_CELL = (8, 8)
HOG_CELLS_PER_BLOCK = (2, 2)
RANDOM_STATE        = 42


def extract_flatten(X):
    return X.reshape(X.shape[0], -1)


class PCAExtractor:
    def __init__(self, n_components=PCA_COMPONENTS):
        self.n_components = n_components
        self.scaler = StandardScaler()
        self.pca    = PCA(n_components=n_components, random_state=RANDOM_STATE)

    def fit_transform(self, X_train):
        X_scaled = self.scaler.fit_transform(X_train)
        X_pca    = self.pca.fit_transform(X_scaled)
        var = self.pca.explained_variance_ratio_.sum()
        print(f"[features] PCA: {self.n_components} components explain {var*100:.1f}% of variance")
        return X_pca

    def transform(self, X):
        return self.pca.transform(self.scaler.transform(X))


def _hog_single(img_flat):
    return hog(
        img_flat.reshape(28, 28),
        orientations=HOG_ORIENTATIONS,
        pixels_per_cell=HOG_PIXELS_PER_CELL,
        cells_per_block=HOG_CELLS_PER_BLOCK,
        block_norm="L2-Hys",
        feature_vector=True,
    )


def extract_hog(X):
    print(f"[features] Computing HOG for {X.shape[0]} images ...")
    feats = np.array([_hog_single(x) for x in X])
    print(f"[features] HOG feature vector length: {feats.shape[1]}")
    return feats


class HOGScaler:
    def __init__(self):
        self.scaler = StandardScaler()

    def fit_transform(self, X_train):
        return self.scaler.fit_transform(X_train)

    def transform(self, X):
        return self.scaler.transform(X)
