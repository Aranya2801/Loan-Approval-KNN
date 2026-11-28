"""Cross-validation helpers and the statistics used in the report."""

import numpy as np
from scipy import stats
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             brier_score_loss, f1_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

METRICS = ("accuracy", "balanced_accuracy", "f1", "roc_auc", "brier")


def make_splits(y, groups=None, n_splits=5, n_repeats=10, seed=0):
    """List of (train_idx, test_idx). Grouped if groups is given.

    Generating the splits once and reusing them for every model is what
    makes the paired comparisons later valid.
    """
    X_dummy = np.zeros((len(y), 1))
    out = []
    for r in range(n_repeats):
        if groups is None:
            cv = StratifiedKFold(n_splits, shuffle=True, random_state=seed + r)
            it = cv.split(X_dummy, y)
        else:
            cv = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed + r)
            it = cv.split(X_dummy, y, groups)
        out.extend(it)
    return out


def _score(y_true, proba):
    pred = (proba >= 0.5).astype(int)
    s = {
        "accuracy": accuracy_score(y_true, pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, pred),
        "f1": f1_score(y_true, pred, zero_division=0),
        "brier": brier_score_loss(y_true, proba),
    }
    s["roc_auc"] = roc_auc_score(y_true, proba) if len(set(y_true)) > 1 else np.nan
    return s


def cross_validate(model, X, y, splits, groups=None):
    """Score `model` on every split. Returns dict metric -> np.array.

    Only pass `groups` for a GridSearchCV model - they get forwarded to
    fit() so the inner CV is grouped as well (nested CV).
    """
    res = {m: [] for m in METRICS}
    for tr, te in splits:
        m = clone(model)
        if groups is not None:
            m.fit(X[tr], y[tr], groups=groups[tr])
        else:
            m.fit(X[tr], y[tr])
        proba = m.predict_proba(X[te])[:, 1]
        for k, v in _score(y[te], proba).items():
            res[k].append(v)
    return {k: np.asarray(v) for k, v in res.items()}


def summarize(scores):
    return {k: (float(np.nanmean(v)), float(np.nanstd(v))) for k, v in scores.items()}


def corrected_ttest(a, b, n_train, n_test):
    """Nadeau & Bengio (2003) corrected resampled t-test.

    The normal paired t-test on CV folds is badly over-confident because the
    training sets overlap. The correction inflates the variance by
    (1/J + n_test/n_train). Returns (t, two-sided p).
    """
    d = np.asarray(a) - np.asarray(b)
    J = len(d)
    var = d.var(ddof=1)
    if var == 0:
        return 0.0, 1.0
    t = d.mean() / np.sqrt((1 / J + n_test / n_train) * var)
    p = 2 * stats.t.sf(abs(t), df=J - 1)
    return float(t), float(p)


def bootstrap_ci(values, n_boot=5000, alpha=0.05, seed=0):
    rng = np.random.default_rng(seed)
    values = np.asarray(values)
    means = rng.choice(values, size=(n_boot, len(values))).mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def noise_ceiling(X, y):
    """Best accuracy any function of X can get on this exact data.

    Some feature points appear with both labels; whatever you predict there,
    the minority rows are wrong. This is a resubstitution bound, so a real
    model's CV accuracy should sit below it.
    """
    keys = [tuple(r) for r in X]
    from collections import Counter, defaultdict
    counts = defaultdict(Counter)
    for k, lab in zip(keys, y):
        counts[k][lab] += 1
    correct = sum(max(c.values()) for c in counts.values())
    return correct / len(y)
