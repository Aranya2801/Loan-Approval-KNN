"""A small k-nearest-neighbours classifier written with numpy only.

I wrote this mainly to be sure I understood what sklearn does (the tests
check it gives the same predictions as KNeighborsClassifier), and because
I wanted per-feature weights in the distance, which sklearn doesn't expose
directly for Minkowski distance.

It follows the sklearn estimator API so it can go into Pipelines and
cross_val_score.
"""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted


class KNN(BaseEstimator, ClassifierMixin):
    """
    Parameters
    ----------
    k : number of neighbours
    weights : "uniform" or "distance" (1/d, exact matches win outright,
        same rule sklearn uses)
    p : Minkowski power. 1 = manhattan, 2 = euclidean
    feature_weights : optional array, one multiplier per column, applied
        before computing distances. w_j scales feature j's contribution,
        e.g. [3, 1] makes column 0 count three times as much (for p=1).
    """

    def __init__(self, k=5, weights="uniform", p=2, feature_weights=None):
        self.k = k
        self.weights = weights
        self.p = p
        self.feature_weights = feature_weights

    def _scale(self, X):
        if self.feature_weights is None:
            return X
        return X * np.asarray(self.feature_weights, dtype=float)

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if self.k < 1 or self.k > len(X):
            raise ValueError(f"k must be in [1, {len(X)}], got {self.k}")
        if self.weights not in ("uniform", "distance"):
            raise ValueError("weights must be 'uniform' or 'distance'")
        self.classes_, self._y_idx = np.unique(y, return_inverse=True)
        self._X = self._scale(X)
        self.n_features_in_ = X.shape[1]
        return self

    def _distances(self, X):
        diff = np.abs(X[:, None, :] - self._X[None, :, :])
        if self.p == 1:
            return diff.sum(-1)
        if self.p == 2:
            return np.sqrt((diff ** 2).sum(-1))
        if np.isinf(self.p):
            return diff.max(-1)
        return (diff ** self.p).sum(-1) ** (1.0 / self.p)

    def kneighbors(self, X):
        check_is_fitted(self, "_X")
        X = self._scale(np.asarray(X, dtype=float))
        d = self._distances(X)
        # stable sort -> ties resolved by training order, like sklearn's brute force
        idx = np.argsort(d, axis=1, kind="stable")[:, : self.k]
        return np.take_along_axis(d, idx, axis=1), idx

    def predict_proba(self, X):
        dist, idx = self.kneighbors(X)
        labels = self._y_idx[idx]
        n_cls = len(self.classes_)

        if self.weights == "uniform":
            w = np.ones_like(dist)
        else:
            with np.errstate(divide="ignore"):
                w = 1.0 / dist
            exact = np.isinf(w)
            rows = exact.any(axis=1)
            w[rows] = exact[rows].astype(float)

        votes = np.zeros((len(dist), n_cls))
        for c in range(n_cls):
            votes[:, c] = (w * (labels == c)).sum(axis=1)
        return votes / votes.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
