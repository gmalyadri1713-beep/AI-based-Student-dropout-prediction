"""Exploratory charts of a training file with Matplotlib and Seaborn."""
import os

import matplotlib
matplotlib.use("Agg")
import seaborn as sns
from matplotlib.figure import Figure

from ml.preprocessing import prepare
from ml.schemas import label_for
from ml.trainer import ROOT

BLUE, ORANGE = "#257de0", "#f47230"


def draw(path, enrolled_policy="exclude", folder=None):
    """Save three charts to static/img/eda/<schema>/ and return the folder."""
    data = prepare(path, enrolled_policy=enrolled_policy)
    X, y = data["X"], data["y"]
    folder = folder or os.path.join(ROOT, "static", "img", "eda", data["schema"])
    os.makedirs(folder, exist_ok=True)
    names = {0: "Continues", 1: "Dropout"}
    outcome = [names[v] for v in y]

    fig = Figure(figsize=(6, 3.4), dpi=150, layout="constrained")
    ax = fig.subplots()
    sns.countplot(x=outcome, order=["Continues", "Dropout"], hue=outcome, hue_order=["Continues", "Dropout"],
                  palette=[BLUE, ORANGE], width=.5, ax=ax, legend=False)
    for bar in ax.containers:
        ax.bar_label(bar, padding=2, fontsize=9)
    ax.set(xlabel="", ylabel="Students", title="Outcome of students in the dataset")
    sns.despine(fig)
    fig.savefig(os.path.join(folder, "outcome.png"))

    numeric = X[data["numeric"]]
    correlation = numeric.corrwith(X.assign(_y=y)["_y"]).dropna()
    top = correlation.reindex(correlation.abs().sort_values(ascending=False).index)[:12]
    fig = Figure(figsize=(7.4, 4.6), dpi=150, layout="constrained")
    ax = fig.subplots()
    ax.barh([label_for(c) for c in top.index][::-1], top.values[::-1], height=.6,
            color=[ORANGE if v > 0 else BLUE for v in top.values[::-1]])
    ax.axvline(0, color="#999999", lw=.8)
    ax.set(title="Correlation with dropout (orange: higher value, more dropout)", xlabel="Pearson correlation")
    sns.despine(fig)
    fig.savefig(os.path.join(folder, "correlation.png"))

    fig = Figure(figsize=(10, 5.6), dpi=130, layout="constrained")
    for ax, column in zip(fig.subplots(2, 3).ravel(), top.index[:6]):
        sns.kdeplot(x=numeric[column], hue=outcome, hue_order=["Continues", "Dropout"], palette=[BLUE, ORANGE],
                    common_norm=False, fill=True, alpha=.25, ax=ax, warn_singular=False)
        ax.set(xlabel=label_for(column), ylabel="")
        ax.set_yticks([])
        if ax.get_legend():
            ax.get_legend().set_title("")
    sns.despine(fig, left=True)
    fig.savefig(os.path.join(folder, "distributions.png"))
    return folder
