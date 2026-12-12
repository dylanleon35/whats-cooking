"""Tests for features.py and evaluate.py on a tiny made-up dataset (no Kaggle data needed)."""

import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import VotingClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from whats_cooking.evaluate import evaluate, find_reports_dir, load_results, save_result
from whats_cooking.features import (
    find_data_dir,
    load_train,
    make_vectorizer,
    recipe_ingredients,
    recipe_words,
)

REPO = Path(__file__).resolve().parents[1]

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


def test_predictions_come_from_predict_not_the_highest_score(toy):
    """A uniform guesser gives every cuisine the same score, so "highest score"
    would always pick the first cuisine. Its real predictions are spread out."""
    result = evaluate(
        DummyClassifier(strategy="uniform", random_state=0), "toy_uniform", data=toy, save=False
    )
    assert (result.confusion.sum(axis=0) > 0).all()  # every cuisine gets predicted
    assert result.accuracy == pytest.approx(1 / 3, abs=0.1)


def test_model_without_any_scores_is_rejected_clearly(toy):
    hard_vote = VotingClassifier([("nb", MultinomialNB()), ("svm", LinearSVC())], voting="hard")
    with pytest.raises(TypeError, match="predict_proba nor decision_function"):
        evaluate(hard_vote, "toy_vote", data=toy, save=False)


@pytest.mark.parametrize("model", [LinearSVC(), MultinomialNB()])
def test_two_cuisines(toy, model):
    two = toy[toy.cuisine != "thai"].reset_index(drop=True)
    result = evaluate(model, "toy_two", data=two, save=False)
    assert result.accuracy > 0.95
    assert result.macro_auc > 0.99
    assert list(result.per_cuisine.index) == ["italian", "mexican"]


def test_one_cuisine_is_rejected_clearly(toy):
    with pytest.raises(ValueError, match="at least 2 cuisines"):
        evaluate(MultinomialNB(), "toy_one", data=toy[toy.cuisine == "thai"], save=False)


@pytest.mark.filterwarnings("ignore:The least populated class")
@pytest.mark.parametrize("model", [LinearSVC(), MultinomialNB()])
def test_cuisine_missing_from_a_training_fold(toy, model):
    """With a single recipe, a cuisine is absent from training in the fold that tests it."""
    rare = pd.DataFrame([{"id": 999, "cuisine": "greek", "ingredients": ["feta", "salt"]}])
    data = pd.concat([toy, rare], ignore_index=True)
    result = evaluate(model, "toy_rare", data=data, save=False)
    assert list(result.per_cuisine.index) == ["greek", "italian", "mexican", "thai"]
    assert result.per_cuisine.loc["greek", "recipes"] == 1
    assert result.accuracy > 0.9


def test_reports_dir_does_not_depend_on_the_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert find_reports_dir().resolve() == REPO / "reports"
    assert not (tmp_path / "reports").exists()


def test_data_dir_does_not_depend_on_the_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    try:
        assert find_data_dir() == REPO / "data"
    except FileNotFoundError as error:  # no Kaggle data on this machine
        assert str(REPO / "data") in str(error)


def _write_data(data_dir: Path, processed_age: float) -> None:
    """Raw train.json plus a processed copy that says "stale", written
    `processed_age` seconds ago (negative: in the future, i.e. newer than the code)."""
    (data_dir / "processed").mkdir(parents=True)
    raw = pd.DataFrame([{"id": 1, "cuisine": "thai", "ingredients": ["Fish Sauce"]}])
    raw.to_json(data_dir / "train.json", orient="records")
    processed = data_dir / "processed" / "train.json"
    raw.assign(ingredients=[["stale"]]).to_json(processed, orient="records")
    stamp = time.time() - processed_age
    os.utime(processed, (stamp, stamp))


def test_out_of_date_processed_file_is_cleaned_again(tmp_path, capsys):
    _write_data(tmp_path, processed_age=3600)  # older than the raw file
    assert load_train(tmp_path).ingredients[0] == ["fish sauce"]
    assert "cleaning again" in capsys.readouterr().out


def test_up_to_date_processed_file_is_used(tmp_path, capsys):
    _write_data(tmp_path, processed_age=-3600)  # newer than the raw file and the code
    assert load_train(tmp_path).ingredients[0] == ["stale"]
    assert capsys.readouterr().out == ""


def test_importing_evaluate_leaves_matplotlib_alone():
    """A notebook that imports `evaluate` keeps its own backend and plot style."""
    code = (
        "import matplotlib\n"
        "before = dict(matplotlib.rcParams)\n"
        "import whats_cooking.evaluate\n"
        "assert matplotlib.get_backend().lower() == 'svg', matplotlib.get_backend()\n"
        "assert dict(matplotlib.rcParams) == before\n"
    )
    env = {**os.environ, "MPLBACKEND": "svg"}
    done = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr


def test_saving_figures_leaves_the_plot_style_alone(toy, tmp_path):
    import matplotlib

    from whats_cooking.evaluate import plot_confusion, plot_roc

    before = dict(matplotlib.rcParams)
    result = evaluate(MultinomialNB(), "toy_nb", data=toy, save=False)
    plot_roc(result, tmp_path / "roc.png")
    plot_confusion(result, tmp_path / "confusion.png")
    assert (tmp_path / "roc.png").stat().st_size > 0
    assert (tmp_path / "confusion.png").stat().st_size > 0
    assert dict(matplotlib.rcParams) == before
