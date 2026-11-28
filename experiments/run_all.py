"""Runs every experiment in the report and writes results/ and figures/.

    python experiments/run_all.py            # full run (~1-2 min)
    python experiments/run_all.py --quick    # fewer repeats, for CI

Everything is seeded, so numbers in the README should reproduce exactly.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (MinMaxScaler,
                                   OneHotEncoder, RobustScaler, StandardScaler)
from sklearn.compose import ColumnTransformer
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from loanknn import data, plots
from loanknn.evaluation import (bootstrap_ci, corrected_ttest, cross_validate,
                                make_splits, noise_ceiling, summarize)
from loanknn.knn import KNN

RES = ROOT / "results"
FIG = ROOT / "figures"
SEED = 42
KS = list(range(1, 32, 2))
SCALERS = {
    "none": "passthrough",
    "minmax": MinMaxScaler(),
    "standard": StandardScaler(),
    "robust": RobustScaler(),
}


def knn_pipe(scaler="minmax", **kw):
    return Pipeline([("scale", SCALERS[scaler]), ("knn", KNN(**kw))])


def save(name, obj):
    with open(RES / f"{name}.json", "w") as f:
        json.dump(obj, f, indent=2)


def exp_leakage(X, y, groups, n_rep):
    """Row-level KFold vs grouped KFold on the same model."""
    plain = make_splits(y, None, n_repeats=n_rep, seed=SEED)
    grouped = make_splits(y, groups, n_repeats=n_rep, seed=SEED)
    rows = []
    for k in [1, 3, 5, 9, 15]:
        m = knn_pipe("minmax", k=k)
        a = cross_validate(m, X, y, plain)["accuracy"]
        b = cross_validate(m, X, y, grouped)["accuracy"]
        rows.append({"k": k, "row_kfold": a.mean(), "grouped_kfold": b.mean(),
                     "optimism": a.mean() - b.mean()})
    # how many test rows have an identical twin in train under plain KFold
    twin = []
    for tr, te in plain:
        seen = set(map(tuple, X[tr]))
        twin.append(np.mean([tuple(r) in seen for r in X[te]]))
    out = {"by_k": rows, "mean_test_rows_with_exact_twin_in_train": float(np.mean(twin))}
    save("leakage", out)
    return out


def exp_scaling(X, y, splits):
    curves = {}
    for name in SCALERS:
        for w in ["uniform", "distance"]:
            acc = [cross_validate(knn_pipe(name, k=k, weights=w), X, y, splits)["accuracy"].mean()
                   for k in KS]
            curves[f"{name}/{w}"] = acc
    best = {n: {"best_k": KS[int(np.argmax(v))], "best_acc": float(max(v))} for n, v in curves.items()}
    save("scaling", {"k": KS, "curves": curves, "best": best})
    plots.k_curves(KS, curves, FIG / "k_vs_accuracy_by_scaler.png")
    return best


def exp_axis_weight(X, y, splits):
    """After min-max scaling, how much should 'existing loans' count?"""
    ws = np.round(np.logspace(-3, 1.5, 28), 5)
    grid = {}
    for k in [3, 5, 9, 15]:
        grid[k] = [cross_validate(knn_pipe("minmax", k=k, feature_weights=[w, 1.0]), X, y, splits)
                   ["accuracy"].mean() for w in ws]
    # what weight does the unscaled model implicitly use? (range ratio)
    implicit = 3 / (900 - 84)
    save("axis_weight", {"weights": ws.tolist(), "acc": {str(k): v for k, v in grid.items()},
                         "implicit_weight_unscaled": implicit})
    plots.axis_weight(ws, grid, implicit, FIG / "existing_loans_weight.png")
    return grid


def tuned_knn(inner_splits=5):
    grid = {
        "scale": [SCALERS["minmax"], SCALERS["standard"], "passthrough"],
        "knn__k": KS,
        "knn__weights": ["uniform", "distance"],
        "knn__p": [1, 2],
    }
    return GridSearchCV(knn_pipe(), grid, cv=StratifiedGroupKFold(inner_splits),
                        scoring="accuracy", n_jobs=-1)


def baselines():
    onehot_loans = ColumnTransformer([
        ("loans", OneHotEncoder(handle_unknown="ignore"), [0]),
        ("score", StandardScaler(), [1]),
    ])
    return {
        "Majority class": DummyClassifier(strategy="most_frequent"),
        "Logistic regression": Pipeline([("s", StandardScaler()), ("lr", LogisticRegression())]),
        "Logistic + one-hot loans": Pipeline([("ct", onehot_loans), ("lr", LogisticRegression(max_iter=1000))]),
        "Gaussian NB": GaussianNB(),
        "Decision tree (depth 3)": DecisionTreeClassifier(max_depth=3, random_state=0),
        "Random forest": RandomForestClassifier(300, min_samples_leaf=2, random_state=0, n_jobs=-1),
        "SVM (RBF)": Pipeline([("s", StandardScaler()),
                               ("svm", CalibratedClassifierCV(SVC(), ensemble=False))]),
        "KNN k=5, unscaled": knn_pipe("none", k=5),
        "KNN k=5, min-max": knn_pipe("minmax", k=5),
    }


def exp_compare(X, y, groups, splits):
    scores = {}
    for name, m in baselines().items():
        t = time.time()
        scores[name] = cross_validate(m, X, y, splits)
        print(f"  {name:28s} acc={scores[name]['accuracy'].mean():.3f}  ({time.time()-t:.1f}s)")

    t = time.time()
    scores["KNN, nested-CV tuned"] = cross_validate(tuned_knn(), X, y, splits, groups=groups)
    print(f"  {'KNN, nested-CV tuned':28s} acc={scores['KNN, nested-CV tuned']['accuracy'].mean():.3f}  ({time.time()-t:.1f}s)")

    n_test = len(y) / 5
    n_train = len(y) - n_test
    ref = "KNN, nested-CV tuned"
    table = []
    for name, s in scores.items():
        row = {"model": name}
        for k, (mu, sd) in summarize(s).items():
            row[k] = mu
            row[k + "_sd"] = sd
        row["acc_ci95"] = bootstrap_ci(s["accuracy"], seed=SEED)
        if name != ref:
            row["t_vs_tuned_knn"], row["p_vs_tuned_knn"] = corrected_ttest(
                scores[ref]["accuracy"], s["accuracy"], n_train, n_test)
        table.append(row)
    table.sort(key=lambda r: -r["accuracy"])
    save("model_comparison", table)
    plots.model_box(scores, FIG / "model_comparison.png")
    return table, scores


def selected_configs(X, y, groups):
    """Which hyper-parameters does the inner search pick on each outer fold?"""
    picks = []
    for tr, _ in make_splits(y, groups, n_repeats=4, seed=SEED):
        gs = tuned_knn().fit(X[tr], y[tr], groups=groups[tr])
        bp = gs.best_params_
        picks.append({"scaler": type(bp["scale"]).__name__ if bp["scale"] != "passthrough" else "none",
                      "k": bp["knn__k"], "weights": bp["knn__weights"], "p": bp["knn__p"]})
    df = pd.DataFrame(picks)
    out = {c: df[c].value_counts().to_dict() for c in df}
    out = {c: {str(k): int(v) for k, v in d.items()} for c, d in out.items()}
    save("nested_cv_selected_params", out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    n_rep = 3 if args.quick else 10

    RES.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)

    df = data.load()
    X, y = data.xy(df)
    groups = data.point_groups(df)
    splits = make_splits(y, groups, n_repeats=n_rep, seed=SEED)

    audit = data.audit(df)
    audit["noise_ceiling_accuracy"] = round(noise_ceiling(X, y), 4)
    save("data_audit", audit)
    print("data:", audit)

    plots.scatter(df, FIG / "data_scatter.png")

    print("\n[1] leakage")
    lk = exp_leakage(X, y, groups, n_rep)
    for r in lk["by_k"]:
        print(f"  k={r['k']:2d}  row-kfold={r['row_kfold']:.3f}  grouped={r['grouped_kfold']:.3f}")

    print("\n[2] scaling x k")
    for n, b in exp_scaling(X, y, splits).items():
        print(f"  {n:18s} best k={b['best_k']:2d} acc={b['best_acc']:.3f}")

    print("\n[3] weight on existing_loans")
    exp_axis_weight(X, y, splits)

    print("\n[4] model comparison (grouped CV, "
          f"{len(splits)} folds)")
    exp_compare(X, y, groups, splits)

    if not args.quick:
        print("\n[5] params chosen by nested CV")
        print(" ", selected_configs(X, y, groups))

    plots.boundaries(X, y, {
        "KNN k=5, raw features": knn_pipe("none", k=5),
        "KNN k=5, min-max scaled": knn_pipe("minmax", k=5),
        "Logistic regression": baselines()["Logistic regression"],
        "Decision tree (depth 3)": baselines()["Decision tree (depth 3)"],
    }, FIG / "decision_boundaries.png")
    print("\ndone ->", RES, FIG)


if __name__ == "__main__":
    main()
