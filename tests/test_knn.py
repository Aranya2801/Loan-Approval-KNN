import numpy as np
import pytest
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler

from loanknn.knn import KNN


@pytest.fixture
def toy():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(150, 3))
    y = (X[:, 0] - 0.5 * X[:, 2] + rng.normal(scale=0.7, size=150) > 0).astype(int)
    T = rng.normal(size=(60, 3))
    return X, y, T


@pytest.mark.parametrize("k", [1, 2, 5, 11])
@pytest.mark.parametrize("weights", ["uniform", "distance"])
@pytest.mark.parametrize("p", [1, 2, 3])
def test_matches_sklearn(toy, k, weights, p):
    X, y, T = toy
    ours = KNN(k=k, weights=weights, p=p).fit(X, y)
    ref = KNeighborsClassifier(n_neighbors=k, weights=weights, p=p, algorithm="brute").fit(X, y)
    np.testing.assert_allclose(ours.predict_proba(T), ref.predict_proba(T))
    np.testing.assert_array_equal(ours.predict(T), ref.predict(T))


def test_k1_memorises_training_set(toy):
    X, y, _ = toy
    assert (KNN(k=1).fit(X, y).predict(X) == y).all()


def test_exact_match_wins_with_distance_weights():
    X = np.array([[0.0], [1.0], [1.1], [1.2]])
    y = np.array([1, 0, 0, 0])
    m = KNN(k=4, weights="distance").fit(X, y)
    assert m.predict([[0.0]])[0] == 1
    np.testing.assert_allclose(m.predict_proba([[0.0]]), [[0.0, 1.0]])


def test_feature_weights_change_neighbourhood():
    # column 1 is pure noise with a big range; down-weighting it fixes things
    rng = np.random.default_rng(1)
    signal = rng.uniform(0, 1, 200)
    noise = rng.uniform(0, 100, 200)
    X = np.c_[signal, noise]
    y = (signal > 0.5).astype(int)
    plain = KNN(k=5).fit(X[:150], y[:150]).score(X[150:], y[150:])
    weighted = KNN(k=5, feature_weights=[1, 0.001]).fit(X[:150], y[:150]).score(X[150:], y[150:])
    assert weighted > plain
    assert weighted > 0.9


def test_string_labels():
    X = np.array([[0], [1], [10], [11]])
    y = np.array(["no", "no", "yes", "yes"])
    assert list(KNN(k=1).fit(X, y).predict([[0.2], [10.4]])) == ["no", "yes"]


def test_works_in_pipeline(toy):
    X, y, T = toy
    pipe = make_pipeline(MinMaxScaler(), KNN(k=3)).fit(X, y)
    assert pipe.predict(T).shape == (60,)


@pytest.mark.parametrize("bad", [dict(k=0), dict(k=1000), dict(weights="gaussian")])
def test_bad_params(toy, bad):
    X, y, _ = toy
    with pytest.raises(ValueError):
        KNN(**bad).fit(X, y)
