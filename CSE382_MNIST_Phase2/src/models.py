import numpy as np

RANDOM_STATE = 42


# ─────────────────────────────────────────────────────────────────────────────
# 1. Softmax (Multinomial) Logistic Regression
# ─────────────────────────────────────────────────────────────────────────────

class SoftmaxRegression:
    """
    Multinomial logistic regression with softmax + cross-entropy loss.
    Supports L1 and L2 regularization.

    W shape: (n_features, n_classes)
    """

    def __init__(self, lr=0.1, n_iters=300, C=1.0, reg="l2"):
        self.lr      = lr
        self.n_iters = n_iters
        self.C       = C
        self.reg     = reg   # "l1" or "l2"

    def _softmax(self, Z):
        Z = Z - Z.max(axis=1, keepdims=True)   # numerical stability
        e = np.exp(Z)
        return e / e.sum(axis=1, keepdims=True)

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.classes_ = np.unique(y)
        n_classes     = len(self.classes_)

        Y = (y[:, None] == self.classes_[None, :]).astype(np.float32)  # one-hot

        self.W = np.zeros((n_features, n_classes))
        self.b = np.zeros(n_classes)

        for _ in range(self.n_iters):
            P    = self._softmax(X @ self.W + self.b)
            diff = (P - Y) / n_samples
            dW   = X.T @ diff
            db   = diff.sum(axis=0)

            if self.reg == "l2":
                dW += self.W / self.C
            elif self.reg == "l1":
                dW += np.sign(self.W) / self.C

            self.W -= self.lr * dW
            self.b -= self.lr * db

        return self

    def predict(self, X):
        P = self._softmax(X @ self.W + self.b)
        return self.classes_[P.argmax(axis=1)]


# ─────────────────────────────────────────────────────────────────────────────
# 2. K-Nearest Neighbours  (naturally multi-class)
# ─────────────────────────────────────────────────────────────────────────────

class KNN:
    """
    K-Nearest Neighbours with vectorized Euclidean distance.
    Majority vote handles any number of classes.
    """

    def __init__(self, k=5):
        self.k = k

    def fit(self, X, y):
        self.X_train = X
        self.y_train = y.astype(int)
        return self

    def predict(self, X):
        sq_dists = (
            np.sum(X ** 2, axis=1, keepdims=True)
            + np.sum(self.X_train ** 2, axis=1)
            - 2.0 * (X @ self.X_train.T)
        )
        k_indices = np.argsort(sq_dists, axis=1)[:, :self.k]
        k_labels  = self.y_train[k_indices]   # (n_test, k)
        n_classes = int(self.y_train.max()) + 1
        return np.array([np.bincount(row, minlength=n_classes).argmax() for row in k_labels])


# ─────────────────────────────────────────────────────────────────────────────
# 3. One-vs-Rest Linear SVM
# ─────────────────────────────────────────────────────────────────────────────

class _BinaryLinearSVM:
    """Single binary SVM used internally by OvRLinearSVM."""

    def __init__(self, lr, n_iters, C, reg):
        self.lr      = lr
        self.n_iters = n_iters
        self.C       = C
        self.reg     = reg

    def fit(self, X, y_bin):
        n_samples, n_features = X.shape
        self.w = np.zeros(n_features)
        self.b = 0.0

        for _ in range(self.n_iters):
            margins  = y_bin * (X @ self.w + self.b)
            violated = margins < 1
            hinge_dw = -(self.C / n_samples) * (y_bin[violated] @ X[violated]) if violated.any() else 0.0
            hinge_db = -(self.C / n_samples) * y_bin[violated].sum()            if violated.any() else 0.0

            if self.reg == "l2":
                dw = self.w + hinge_dw
            else:   # l1
                dw = np.sign(self.w) + hinge_dw

            self.w -= self.lr * dw
            self.b -= self.lr * hinge_db

        return self

    def decision_function(self, X):
        return X @ self.w + self.b


class OvRLinearSVM:
    """
    One-vs-Rest Linear SVM: trains one binary SVM per class.
    At prediction time, the class with the highest decision score wins.
    Supports L1 and L2 regularization.
    """

    def __init__(self, lr=0.01, n_iters=300, C=1.0, reg="l2"):
        self.lr      = lr
        self.n_iters = n_iters
        self.C       = C
        self.reg     = reg

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.svms_    = []
        for c in self.classes_:
            y_bin = np.where(y == c, 1.0, -1.0)
            svm   = _BinaryLinearSVM(self.lr, self.n_iters, self.C, self.reg)
            svm.fit(X, y_bin)
            self.svms_.append(svm)
        return self

    def predict(self, X):
        scores = np.column_stack([s.decision_function(X) for s in self.svms_])
        return self.classes_[scores.argmax(axis=1)]


# ─────────────────────────────────────────────────────────────────────────────
# 4. Decision Tree  (naturally multi-class via multi-class Gini)
# ─────────────────────────────────────────────────────────────────────────────

class DecisionTree:
    """
    Binary decision tree extended to multi-class using Gini impurity.
    Gini(y) = 1 - sum(p_k^2) over all classes k.
    Leaves store the majority class label.
    """

    def __init__(self, max_depth=10, n_thresholds=10, random_state=RANDOM_STATE):
        self.max_depth    = max_depth
        self.n_thresholds = n_thresholds
        self.rng          = np.random.default_rng(random_state)

    def _gini(self, y):
        if len(y) == 0:
            return 0.0
        _, counts = np.unique(y, return_counts=True)
        p = counts / len(y)
        return 1.0 - np.sum(p ** 2)

    def _majority(self, y):
        vals, counts = np.unique(y, return_counts=True)
        return int(vals[counts.argmax()])

    def _best_split(self, X, y):
        best_gain, best_feat, best_thresh = 0.0, None, None
        parent_gini = self._gini(y)
        n = len(y)

        for feat in range(X.shape[1]):
            col        = X[:, feat]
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
                    best_gain, best_feat, best_thresh = gain, feat, thresh

        return best_feat, best_thresh

    def _grow(self, X, y, depth):
        if depth >= self.max_depth or len(np.unique(y)) == 1:
            return self._majority(y)
        feat, thresh = self._best_split(X, y)
        if feat is None:
            return self._majority(y)
        mask = X[:, feat] <= thresh
        return (feat, thresh,
                self._grow(X[mask],  y[mask],  depth + 1),
                self._grow(X[~mask], y[~mask], depth + 1))

    def fit(self, X, y):
        self.tree = self._grow(X, y.astype(int), 0)
        return self

    def _traverse(self, x, node):
        if isinstance(node, int):
            return node
        feat, thresh, left, right = node
        return self._traverse(x, left if x[feat] <= thresh else right)

    def predict(self, X):
        return np.array([self._traverse(x, self.tree) for x in X])


# ─────────────────────────────────────────────────────────────────────────────
# Factory
# ─────────────────────────────────────────────────────────────────────────────

def get_all_models():
    return {
        "Softmax LR":    SoftmaxRegression(lr=0.1,  n_iters=300, C=1.0),
        "KNN":           KNN(k=5),
        "Linear SVM":    OvRLinearSVM(lr=0.01, n_iters=300, C=1.0),
        "Decision Tree": DecisionTree(max_depth=10, n_thresholds=10),
    }
