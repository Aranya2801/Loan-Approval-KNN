"""Figures for the report. Kept deliberately plain."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.base import clone

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
GREY, INK, INK2 = "#9c9c9c", "#191919", "#666666"

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#cccccc", "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": "#eeeeee",
    "grid.linewidth": 0.8, "font.size": 10, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlecolor": INK, "legend.frameon": False,
})


def scatter(df, out):
    rng = np.random.default_rng(1)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for lab, c, name in [(0, ORANGE, "Rejected"), (1, BLUE, "Approved")]:
        d = df[df.loan_given == lab]
        jitter = rng.uniform(-0.18, 0.18, len(d))
        ax.scatter(d.credit_score, d.existing_loans + jitter, s=22, c=c, alpha=0.75,
                   edgecolors="white", linewidths=0.6, label=name)
    ax.set_yticks([0, 1, 2, 3])
    ax.set_xlabel("Credit score")
    ax.set_ylabel("Existing loans (jittered)")
    ax.set_title("226 applications - approval needs a higher score as loans go up")
    ax.legend(loc="upper left", bbox_to_anchor=(0.22, 0.95))
    fig.savefig(out)
    plt.close(fig)


def k_curves(ks, curves, out):
    colors = {"none": ORANGE, "minmax": BLUE, "standard": AQUA, "robust": YELLOW}
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for name, acc in curves.items():
        scaler, w = name.split("/")
        ax.plot(ks, acc, color=colors[scaler], lw=2, ls="-" if w == "uniform" else "--",
                marker="o" if w == "uniform" else None, ms=4,
                label=f"{scaler}, {w}")
    ax.set_xlabel("k (number of neighbours)")
    ax.set_ylabel("Grouped-CV accuracy")
    ax.set_title("Scaling matters more than k")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.savefig(out)
    plt.close(fig)


def axis_weight(ws, grid, implicit, out):
    colors = [BLUE, ORANGE, AQUA, YELLOW]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for c, (k, acc) in zip(colors, grid.items()):
        ax.plot(ws, acc, lw=2, color=c, marker="o", ms=3.5, label=f"k={k}")
    ax.set_xscale("log")
    ax.axvline(1.0, color=GREY, lw=1, ls=":")
    ax.axvline(implicit, color=ORANGE, lw=1, ls=":")
    top = ax.get_ylim()[1] - 0.004
    ax.text(1.08, ax.get_ylim()[0] + 0.004, "plain min-max", color=INK2, fontsize=8)
    ax.text(implicit * 1.1, top, "equivalent to\nraw features", color=INK2, fontsize=8, va="top")
    ax.set_xlabel("Weight on 'existing loans' after min-max scaling (log)")
    ax.set_ylabel("Grouped-CV accuracy")
    ax.set_title("How much should the number of existing loans count?")
    ax.legend(loc="lower right")
    fig.savefig(out)
    plt.close(fig)


def model_box(scores, out):
    names = sorted(scores, key=lambda n: np.mean(scores[n]["accuracy"]))
    data = [scores[n]["accuracy"] for n in names]
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    bp = ax.boxplot(data, vert=False, widths=0.55, patch_artist=True,
                    medianprops=dict(color=INK, lw=1.5), showfliers=False)
    for name, box in zip(names, bp["boxes"]):
        is_knn = name.startswith("KNN")
        box.set_facecolor(BLUE if is_knn else "#d9d9d9")
        box.set_edgecolor("white")
    for i, d in enumerate(data, 1):
        ax.text(1.005, i, f"{np.mean(d):.3f}", va="center", fontsize=8, color=INK2,
                transform=ax.get_yaxis_transform())
    ax.set_yticks(range(1, len(names) + 1), names)
    ax.set_xlabel("Accuracy per outer fold (grouped 5-fold x 10 repeats)")
    ax.set_title("Model comparison (KNN variants in blue, mean on the right)")
    ax.grid(axis="y", visible=False)
    fig.savefig(out)
    plt.close(fig)


def boundaries(X, y, models, out):
    xx, yy = np.meshgrid(np.linspace(50, 930, 300), np.linspace(-0.5, 3.5, 200))
    grid = np.c_[yy.ravel(), xx.ravel()]  # columns: loans, score
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.6), sharex=True, sharey=True)
    rng = np.random.default_rng(1)
    jit = rng.uniform(-0.15, 0.15, len(y))
    for ax, (name, m) in zip(axes.ravel(), models.items()):
        m = clone(m).fit(X, y)
        z = m.predict_proba(grid)[:, 1].reshape(xx.shape)
        ax.contourf(xx, yy, z, levels=[0, 0.5, 1], colors=["#fde3d6", "#d8e8fa"], alpha=0.9)
        ax.contour(xx, yy, z, levels=[0.5], colors=[INK2], linewidths=1)
        ax.scatter(X[:, 1], X[:, 0] + jit, c=np.where(y == 1, BLUE, ORANGE), s=10,
                   edgecolors="white", linewidths=0.4)
        acc = (m.predict(X) == y).mean()
        ax.set_title(f"{name}  (train acc {acc:.2f})", fontsize=9.5)
        ax.set_yticks([0, 1, 2, 3])
        ax.grid(False)
    for ax in axes[1]:
        ax.set_xlabel("Credit score")
    for ax in axes[:, 0]:
        ax.set_ylabel("Existing loans")
    fig.suptitle("Decision regions (blue = approve, orange = reject)", fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
