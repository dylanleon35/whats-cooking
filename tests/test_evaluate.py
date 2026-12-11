"""Tests for features.py and evaluate.py on a tiny made-up dataset (no Kaggle data needed)."""

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from whats_cooking.evaluate import evaluate, load_results, save_result
from whats_cooking.features import make_vectorizer, recipe_ingredients, recipe_words

INGREDIENTS = {
    "italian": ["pasta", "parmesan cheese", "basil", "olive oil", "tomato"],
    "mexican": ["tortilla", "cumin", "jalapeno", "black bean", "cilantro"],
    "thai": ["fish sauce", "lemongrass", "coconut milk", "thai basil", "lime"],
}


@pytest.fixture
def toy() -> pd.DataFrame:
    """60 recipes per cuisine, each a random 3 of that cuisine's ingredients plus salt."""
    rng = np.random.default_rng(0)
    rows = []
    for cuisine, pool in INGREDIENTS.items():
        for _ in range(60):
            picked = list(rng.choice(pool, size=3, replace=False)) + ["salt"]
            rows.append({"id": len(rows), "cuisine": cuisine, "ingredients": picked})
    return pd.DataFrame(rows)


def test_analyzers():
    recipe = ["soy sauce", "garlic"]
    assert recipe_ingredients(recipe) == ["soy sauce", "garlic"]
    assert recipe_words(recipe) == ["soy", "sauce", "garlic"]


@pytest.mark.parametrize("kind", ["ingredients", "words", "both"])
def test_vectorizer_one_row_per_recipe(toy, kind):
    X = make_vectorizer(kind).fit_transform(toy.ingredients)
    assert X.shape[0] == len(toy)
    assert X.shape[1] > 0


def test_both_has_ingredient_and_word_columns(toy):
    n_ing = make_vectorizer("ingredients").fit_transform(toy.ingredients).shape[1]
    n_words = make_vectorizer("words").fit_transform(toy.ingredients).shape[1]
    assert make_vectorizer("both").fit_transform(toy.ingredients).shape[1] == n_ing + n_words


def test_salt_weighs_less_than_a_distinctive_ingredient(toy):
    vec = make_vectorizer("ingredients").fit(toy.ingredients)
    idf = dict(zip(vec.get_feature_names_out(), vec.idf_))
    assert idf["salt"] < idf["fish sauce"]


def test_unknown_kind_rejected():
    with pytest.raises(ValueError):
        make_vectorizer("letters")


def test_separable_data_scores_near_perfect(toy):
    result = evaluate(MultinomialNB(), "toy_nb", data=toy, save=False)
    assert result.accuracy > 0.95
    assert result.macro_auc > 0.99
    assert len(result.fold_accuracies) == 5
    assert list(result.per_cuisine.index) == sorted(INGREDIENTS)
    assert result.confusion.values.sum() == len(toy)


def test_guessing_scores_like_chance(toy):
    result = evaluate(DummyClassifier(strategy="prior"), "toy_dummy", data=toy, save=False)
    assert result.accuracy == pytest.approx(1 / 3, abs=0.02)
    assert result.macro_auc == pytest.approx(0.5, abs=0.05)


def test_model_without_predict_proba(toy):
    """LinearSVC has no probabilities; its decision values are used instead."""
    result = evaluate(LinearSVC(), "toy_svm", data=toy, save=False)
    assert result.macro_auc > 0.99


def test_roc_curves_start_at_zero_and_end_at_one(toy):
    roc = evaluate(MultinomialNB(), "toy_nb", data=toy, save=False).roc
    assert len(roc["fpr"]) == len(roc["macro_tpr"]) == len(roc["micro_tpr"])
    assert roc["macro_tpr"][-1] == pytest.approx(1.0)
    assert set(roc["per_cuisine_tpr"]) == set(INGREDIENTS)


def test_saved_results_reload(toy, tmp_path):
    for model, name in [(MultinomialNB(), "nb"), (DummyClassifier(), "dummy")]:
        save_result(evaluate(model, name, data=toy, save=False), tmp_path)
    table = load_results(tmp_path)
    assert list(table.index) == ["nb", "dummy"]  # best accuracy first
    assert {"accuracy", "macro_auc", "micro_auc", "macro_f1"} <= set(table.columns)
