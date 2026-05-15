import numpy as np

RANDOM_STATE = 42


class LogisticRegression:
    def __init__(self, lr=0.1, n_iters=300, C=1.0):
        self.lr      = lr
        self.n_iters = n_iters
        self.C       = C

    def _sigmoid(self, z):
        return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.w = np.zeros(n_features)
        self.b = 0.0

        for _ in range(self.n_iters):
            y_hat = self._sigmoid(X @ self.w + self.b)
            error = y_hat - y

            dw = (X.T @ error) / n_samples + self.w / self.C
            db = error.mean()

            self.w -= self.lr * dw
            self.b -= self.lr * db

        return self

    def predict(self, X):
        return (self._sigmoid(X @ self.w + self.b) >= 0.5).astype(int)


class KNN:
    def __init__(self, k=5):
        self.k = k

    def fit(self, X, y):
        self.X_train = X
        self.y_train = y.astype(int)
        return self

    def predict(self, X):
        # Squared Euclidean distance for every test/train pair
        sq_dists = (
            np.sum(X ** 2, axis=1, keepdims=True)
            + np.sum(self.X_train ** 2, axis=1)
            - 2.0 * (X @ self.X_train.T)
        )

        k_indices = np.argsort(sq_dists, axis=1)[:, :self.k]
        k_labels  = self.y_train[k_indices]

        return (k_labels.mean(axis=1) >= 0.5).astype(int)


class LinearSVM:
    def __init__(self, lr=0.01, n_iters=300, C=1.0):
        self.lr      = lr
        self.n_iters = n_iters
        self.C       = C

    def fit(self, X, y):
        n_samples, n_features = X.shape

        y_ = np.where(y == 0, -1.0, 1.0)

        self.w = np.zeros(n_features)
        self.b = 0.0

        for _ in range(self.n_iters):
            margins = y_ * (X @ self.w + self.b)
            violated = margins < 1

            dw = self.w - (self.C / n_samples) * (y_[violated] @ X[violated])
            db = -(self.C / n_samples) * y_[violated].sum() if violated.any() else 0.0

            self.w -= self.lr * dw
            self.b -= self.lr * db

        return self

    def predict(self, X):
        return (X @ self.w + self.b >= 0).astype(int)


class DecisionTree:
    def __init__(self, max_depth=10, n_thresholds=10, random_state=RANDOM_STATE):
        self.max_depth    = max_depth
        self.n_thresholds = n_thresholds
        self.rng          = np.random.default_rng(random_state)

    def _gini(self, y):
        if len(y) == 0:
            return 0.0
        p = y.mean()
        return 2 * p * (1 - p)

    def _best_split(self, X, y):
        best_gain   = 0.0
        best_feat   = None
        best_thresh = None
        parent_gini = self._gini(y)
        n           = len(y)

        for feat in range(X.shape[1]):
            col = X[:, feat]

            candidates = np.unique(
                np.percentile(col, np.linspace(0, 100, self.n_thresholds + 2)[1:-1])
            )

            for thresh in candidates:
                left_y  = y[col <= thresh]
                right_y = y[col >  thresh]

                if len(left_y) == 0 or len(right_y) == 0:
                    continue

                gini_after = (len(left_y)  / n * self._gini(left_y) +
                              len(right_y) / n * self._gini(right_y))
                gain = parent_gini - gini_after

                if gain > best_gain:
                    best_gain   = gain
                    best_feat   = feat
                    best_thresh = thresh

        return best_feat, best_thresh

    def _grow(self, X, y, depth):
        if depth >= self.max_depth or len(np.unique(y)) == 1:
            return int(y.mean() >= 0.5)

        feat, thresh = self._best_split(X, y)

        if feat is None:
            return int(y.mean() >= 0.5)

        left_mask  = X[:, feat] <= thresh
        left_node  = self._grow(X[left_mask],  y[left_mask],  depth + 1)
        right_node = self._grow(X[~left_mask], y[~left_mask], depth + 1)

        return (feat, thresh, left_node, right_node)

    def fit(self, X, y):
        self.tree = self._grow(X, y.astype(int), depth=0)
        return self

    def _traverse(self, x, node):
        if isinstance(node, int):
            return node
        feat, thresh, left, right = node
        return self._traverse(x, left if x[feat] <= thresh else right)

    def predict(self, X):
        return np.array([self._traverse(x, self.tree) for x in X])


def get_all_models() -> dict:
    return {
        "Logistic Regression": LogisticRegression(lr=0.1,  n_iters=300, C=1.0),
        "KNN":                 KNN(k=5),
        "Linear SVM":          LinearSVM(lr=0.01, n_iters=300, C=1.0),
        "Decision Tree":       DecisionTree(max_depth=10, n_thresholds=10),
    }
