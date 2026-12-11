"""Draw the README figures into reports/figures/.

    uv run python -m whats_cooking.figures

Needs data/train.json (from Kaggle) and data/processed/train.json (from
`python -m whats_cooking.clean`).
"""

from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from whats_cooking.clean import normalize_ingredient

BLUE = "#257de0"
LIGHT_BLUE = "#9dc8f7"
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "font.size": 10,
        "text.color": TEXT,
        "axes.labelcolor": TEXT_SECONDARY,
        "axes.edgecolor": GRID,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 12,
        "xtick.color": TEXT_SECONDARY,
        "ytick.color": TEXT_SECONDARY,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
    }
)


def _save(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"wrote {path}")


def cuisine_counts(train: pd.DataFrame, out: Path) -> None:
    counts = train.cuisine.value_counts().sort_values()
    labels = [c.replace("_", " ") for c in counts.index]
    fig, ax = plt.subplots(figsize=(7, 5.6))
    ax.barh(labels, counts.values, color=BLUE, height=0.7)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Training recipes")
    ax.set_title("Recipes per cuisine (training set)")
    total = counts.sum()
    for name in (counts.index[-1], counts.index[0]):
        n = counts[name]
        ax.annotate(
            f"{n:,} ({n / total:.1%})",
            (n, list(counts.index).index(name)),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            color=TEXT,
            fontsize=9,
        )
    ax.set_xlim(0, counts.max() * 1.18)
    ax.xaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    _save(fig, out / "cuisine_counts.png")


def recipe_length(train: pd.DataFrame, out: Path) -> None:
    lengths = train.ingredients.str.len()
    fig, ax = plt.subplots(figsize=(7, 3.6))
    bins = range(1, lengths.max() + 2)
    ax.hist(lengths, bins=bins, color=BLUE, edgecolor="white", linewidth=0.6)
    ax.grid(axis="x", visible=False)
    median = lengths.median()
    ax.axvline(median + 0.5, color=TEXT, linewidth=1, linestyle="--")
    ax.annotate(
        f"median {median:.0f}",
        (median + 0.5, ax.get_ylim()[1] * 0.92),
        xytext=(6, 0),
        textcoords="offset points",
        color=TEXT,
        fontsize=9,
    )
    ax.set_xlim(0, 40)
    ax.set_xlabel(
        f"Ingredients in the recipe (longest: {lengths.max()}, not shown past 40)"
    )
    ax.set_ylabel("Recipes")
    ax.set_title("Ingredients per recipe")
    ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    _save(fig, out / "recipe_length.png")


def ingredient_frequency(train: pd.DataFrame, out: Path) -> None:
    counts = pd.Series(Counter(i for recipe in train.ingredients for i in recipe))
    buckets = pd.cut(
        counts,
        bins=[0, 1, 5, 20, 100, 1000, counts.max()],
        labels=["1", "2–5", "6–20", "21–100", "101–1,000", "over 1,000"],
    )
    share = buckets.value_counts(sort=False)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    bars = ax.bar(share.index.astype(str), share.values, color=BLUE, width=0.65)
    ax.grid(axis="x", visible=False)
    for bar, n in zip(bars, share.values):
        ax.annotate(
            f"{n:,}",
            (bar.get_x() + bar.get_width() / 2, n),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            color=TEXT,
            fontsize=9,
        )
    ax.set_xlabel("Number of training recipes the ingredient appears in")
    ax.set_ylabel("Distinct ingredients")
    ax.set_title(f"Most of the {len(counts):,} raw ingredient strings are rare")
    ax.set_ylim(0, share.max() * 1.15)
    ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    _save(fig, out / "ingredient_frequency.png")


def top_ingredients(clean_train: pd.DataFrame, out: Path, n: int = 15) -> None:
    share = (
        clean_train.ingredients.explode().value_counts().head(n) / len(clean_train)
    ).sort_values()
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.barh(share.index, share.values, color=BLUE, height=0.7)
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.set_xlabel("Share of training recipes that use it (after cleaning)")
    ax.set_title(f"The {n} most common ingredients")
    _save(fig, out / "top_ingredients.png")


def cleaning_vocabulary(
    raw_train: pd.DataFrame, clean_train: pd.DataFrame, out: Path
) -> None:
    def vocab(recipes: pd.Series) -> int:
        return len({i for recipe in recipes for i in recipe})

    normalized = raw_train.ingredients.map(
        lambda r: [n for n in map(normalize_ingredient, r) if n]
    )
    sizes = pd.Series(
        {
            "Raw strings": vocab(raw_train.ingredients),
            "Text normalized": vocab(normalized),
            "Base ingredient": vocab(clean_train.ingredients),
        }
    )
    fig, ax = plt.subplots(figsize=(7, 2.8))
    order = sizes.iloc[::-1]
    colors = [BLUE, LIGHT_BLUE, LIGHT_BLUE]
    ax.barh(order.index, order.values, color=colors, height=0.6)
    ax.grid(axis="y", visible=False)
    for i, n in enumerate(order.values):
        ax.annotate(
            f"{n:,}",
            (n, i),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            color=TEXT,
            fontsize=9,
        )
    ax.set_xlim(0, sizes.max() * 1.12)
    ax.xaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    ax.set_xlabel("Distinct ingredients in the training set")
    ax.set_title("Cleaning merges a quarter of the ingredient strings")
    _save(fig, out / "cleaning_vocabulary.png")


def main(data_dir: Path = Path("data"), out: Path = Path("reports/figures")) -> None:
    out.mkdir(parents=True, exist_ok=True)
    raw_train = pd.read_json(data_dir / "train.json")
    clean_train = pd.read_json(data_dir / "processed" / "train.json")
    cuisine_counts(raw_train, out)
    recipe_length(raw_train, out)
    ingredient_frequency(raw_train, out)
    top_ingredients(clean_train, out)
    cleaning_vocabulary(raw_train, clean_train, out)


if __name__ == "__main__":
    main()
