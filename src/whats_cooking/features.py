"""Turn cleaned recipes into numbers a model can read.

A model can't read a list of words, so each recipe becomes a row of numbers:
one column per ingredient (or word), holding a TF-IDF weight.

TF-IDF ("term frequency, inverse document frequency") gives each ingredient a
weight that is high when the ingredient is *distinctive* and low when it is
everywhere. "fish sauce" gets a high weight because few recipes use it, so it
says a lot about the cuisine. "salt" (in 47% of recipes) gets a low weight
because it says almost nothing.

Three ways to split a recipe into features (`kind`):

- "ingredients": each whole cleaned ingredient is one feature ("soy sauce").
- "words": each word is one feature ("soy", "sauce"). Lets related
  ingredients share information ("soy sauce", "dark soy sauce").
- "both": the two feature sets side by side. The default, because it scored
  best in `notebooks/03_features_and_scoring.ipynb`.

Typical use (normally `whats_cooking.evaluate` does this for you):

    from whats_cooking.features import load_train, make_vectorizer
    train = load_train()
    X = make_vectorizer().fit_transform(train.ingredients)
"""

from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion

from whats_cooking.clean import clean_dataframe

FEATURE_KINDS = ("ingredients", "words", "both")


# The two "analyzers" tell TfidfVectorizer how to split one recipe (a list of
# cleaned ingredient strings) into features. They are plain module-level
# functions so scikit-learn can copy them between parallel workers.
def recipe_ingredients(recipe: list[str]) -> list[str]:
    """One feature per whole ingredient: ["soy sauce", "garlic"]."""
    return recipe


def recipe_words(recipe: list[str]) -> list[str]:
    """One feature per word: ["soy", "sauce", "garlic"]."""
    return [word for ingredient in recipe for word in ingredient.split()]


def make_vectorizer(kind: str = "both", min_df: int = 2):
    """Return an unfitted TF-IDF vectorizer that takes a column of recipes.

    `min_df=2` drops features seen in only one recipe: there is nothing to learn
    from a single example, and dropping them makes models faster.
    `sublinear_tf=True` counts a repeated word as slightly more than once rather
    than twice, so "pepper" in "black pepper, red pepper" doesn't dominate.
    """
    if kind not in FEATURE_KINDS:
        raise ValueError(f"kind must be one of {FEATURE_KINDS}, not {kind!r}")

    def tfidf(analyzer):
        return TfidfVectorizer(analyzer=analyzer, min_df=min_df, sublinear_tf=True)

    if kind == "ingredients":
        return tfidf(recipe_ingredients)
    if kind == "words":
        return tfidf(recipe_words)
    return FeatureUnion(
        [("ingredients", tfidf(recipe_ingredients)), ("words", tfidf(recipe_words))]
    )


def _load(name: str, data_dir: Path) -> pd.DataFrame:
    processed = data_dir / "processed" / f"{name}.json"
    if processed.exists():
        return pd.read_json(processed)
    # Not written yet by `python -m whats_cooking.clean`: clean on the fly.
    return clean_dataframe(pd.read_json(data_dir / f"{name}.json"))


def find_data_dir() -> Path:
    """Find the project's data/ folder from the repo root or from notebooks/."""
    for candidate in (Path("data"), Path("../data")):
        if (candidate / "train.json").exists():
            return candidate
    raise FileNotFoundError(
        "Couldn't find data/train.json. Put train.json and test.json from Kaggle "
        "in the data/ folder at the top of the repo."
    )


def load_train(data_dir: Path | None = None) -> pd.DataFrame:
    """Cleaned training recipes: columns id, cuisine, ingredients."""
    return _load("train", data_dir or find_data_dir())


def load_test(data_dir: Path | None = None) -> pd.DataFrame:
    """Cleaned test recipes (no cuisine label): columns id, ingredients."""
    return _load("test", data_dir or find_data_dir())
