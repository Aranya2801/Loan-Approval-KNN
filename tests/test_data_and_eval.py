import numpy as np

from loanknn import data
from loanknn.evaluation import (corrected_ttest, make_splits, noise_ceiling)


def test_dataset_shape_and_types():
    df = data.load()
    assert df.shape == (226, 3)
    assert list(df.columns) == ["existing_loans", "credit_score", "loan_given"]
    assert df.loan_given.isin([0, 1]).all()


def test_csv_matches_excel():
    a = data.load()
    b = data.load_raw(0)
    assert (a.to_numpy() == b.to_numpy()).all()


def test_audit_numbers():
    a = data.audit()
    assert a["unique_feature_points"] == 130
    assert a["duplicate_rows"] == 96
    assert a["sheet1_equals_sheet3"]
    assert a["sheet2_missing_credit_col"] == 24


def test_grouped_splits_never_share_a_point():
    df = data.load()
    X, y = data.xy(df)
    groups = data.point_groups(df)
    for tr, te in make_splits(y, groups, n_repeats=3):
        assert not set(map(tuple, X[tr])) & set(map(tuple, X[te]))


def test_plain_splits_do_leak():
    # sanity check of the claim in the README
    df = data.load()
    X, y = data.xy(df)
    shared = [len(set(map(tuple, X[tr])) & set(map(tuple, X[te])))
              for tr, te in make_splits(y, None, n_repeats=1)]
    assert min(shared) > 0


def test_noise_ceiling():
    X = np.array([[0], [0], [0], [1]])
    y = np.array([1, 1, 0, 0])
    assert noise_ceiling(X, y) == 0.75


def test_corrected_ttest_is_more_conservative_than_plain():
    from scipy import stats
    rng = np.random.default_rng(0)
    a = 0.9 + rng.normal(0, 0.03, 50)
    b = 0.89 + rng.normal(0, 0.03, 50)
    _, p_corr = corrected_ttest(a, b, n_train=180, n_test=45)
    _, p_plain = stats.ttest_rel(a, b)
    assert p_corr > p_plain


def test_identical_scores_give_p_one():
    assert corrected_ttest([0.9] * 10, [0.9] * 10, 100, 25) == (0.0, 1.0)
