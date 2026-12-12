"""Score every model the same way.

Everyone on the team calls one function with their model:

    from sklearn.linear_model import LogisticRegression
    from whats_cooking.evaluate import evaluate

    result = evaluate(LogisticRegression(max_iter=3000), name="logistic_regression")

That's all. `evaluate` handles the rest:

1. Loads the cleaned training data and turns it into TF-IDF features
   (`whats_cooking.features`).
2. Runs 5-fold stratified cross-validation: the recipes are split into 5 equal
   parts with the same mix of cuisines. The model trains on 4 parts and is
   tested on the 5th, five times, so every recipe is tested exactly once by a
   model that never saw it. The test set has no labels, so this is how we
   measure performance.
3. Computes the scores (see `Result`) and prints a summary.
4. Saves the ROC curve and confusion matrix figures to reports/figures/ and
   the scores to reports/results/<name>.json, which is what the comparison
   section reads.

Scores, in plain terms:

- accuracy: share of recipes given the right cuisine (the Kaggle metric).
- macro F1: the F1 score (balance of precision and recall) averaged over the
  20 cuisines equally, so small cuisines like Brazilian count as much as
  Italian. A model can have good accuracy but poor macro F1 if it ignores
  small cuisines.
- ROC curve: for one cuisine, e.g. "Italian vs. everything else", it plots the
  share of Italian recipes caught (true positive rate) against the share of
  other recipes wrongly flagged as Italian (false positive rate), as the model's
  confidence threshold moves from strict to loose. A good model's curve hugs
  the top-left corner; random guessing is the diagonal.
- AUC: the area under that curve, from 0.5 (random) to 1.0 (perfect).
  With 20 cuisines we report:
    * macro AUC: the AUC of each cuisine's curve, averaged equally;
    * micro AUC: one curve built from all recipe-cuisine pairs pooled together.
"""

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline

from whats_cooking.features import load_test, load_train, make_vectorizer
from whats_cooking.paths import from_here, repo_root
from whats_cooking.style import BLUE, LIGHT_BLUE, STYLE, TEXT_SECONDARY, save_figure

N_FOLDS = 5
RANDOM_STATE = 0  # same folds for every model, so the comparison is fair
ROC_GRID = np.linspace(0, 1, 101)  # false-positive rates the saved curves use


def find_reports_dir() -> Path:
    """reports/ at the repo root, whatever directory the code is run from."""
    return from_here(repo_root() / "reports")


@dataclass
class Result:
    """Everything `evaluate` measured for one model."""

    name: str
    features: str
    accuracy: float  # mean over the 5 folds
    accuracy_std: float  # spread between folds: how much luck is in the number
    macro_f1: float
    macro_auc: float
    micro_auc: float
    seconds: float  # total time for all 5 folds
    fold_accuracies: list[float]
    per_cuisine: pd.DataFrame = field(repr=False)  # precision, recall, f1, auc, recipes
    roc: dict = field(repr=False)  # saved curves, for the comparison plot
    confusion: pd.DataFrame = field(repr=False)  # rows: true cuisine, cols: predicted

    def summary(self) -> pd.Series:
        return pd.Series(
            {
                "accuracy": self.accuracy,
                "accuracy_std": self.accuracy_std,
                "macro_f1": self.macro_f1,
                "macro_auc": self.macro_auc,
                "micro_auc": self.micro_auc,
                "seconds": self.seconds,
            },
            name=self.name,
        ).round(4)


def _check_can_score(model) -> None:
    """ROC/AUC need a score per cuisine, not just a predicted cuisine."""
    if not (hasattr(model, "predict_proba") or hasattr(model, "decision_function")):
        raise TypeError(
            f"{type(model).__name__} has neither predict_proba nor decision_function, "
            "so ROC curves and AUC can't be computed for it. Use a model or setting "
            "that gives scores (e.g. VotingClassifier(voting='soft'))."
        )


def _scores(pipe, X, classes: np.ndarray) -> np.ndarray:
    """One score per cuisine per recipe, in the column order of `classes`.

    Probabilities if the model has them; otherwise (e.g. LinearSVC) its
    decision values, which rank just as well for ROC/AUC purposes.
    """
    has_proba = hasattr(pipe, "predict_proba")
    raw = np.asarray(pipe.predict_proba(X) if has_proba else pipe.decision_function(X), dtype=float)
    if raw.ndim == 1:
        # With two cuisines, decision_function gives one number per recipe:
        # positive means the second cuisine. Make it one column per cuisine.
        raw = np.column_stack([-raw, raw])
    fold_classes = np.asarray(pipe.classes_)
    if raw.shape[1] != len(fold_classes):
        raise ValueError(
            f"The model returned {raw.shape[1]} score columns for {len(fold_classes)} "
            "cuisines; expected one column per cuisine."
        )
    # A cuisine with very few recipes can be absent from a fold's training
    # part. The model has no column for it, so give it the lowest score.
    scores = np.full((len(raw), len(classes)), 0.0 if has_proba else raw.min())
    scores[:, np.searchsorted(classes, fold_classes)] = raw
    return scores


def cross_validate(model, recipes: pd.Series, labels: pd.Series, features: str = "both"):
    """Out-of-fold scores and predictions for every recipe, plus each fold's accuracy.

    The vectorizer is fitted inside each fold, on that fold's training part
    only, so no information from the held-out recipes leaks into training.

    Predictions come from the model's own `predict`, which is not always the
    cuisine with the highest score (e.g. SVC(probability=True)). The scores
    are only used for ROC/AUC.
    """
    _check_can_score(model)
    classes = np.array(sorted(labels.unique()))
    if len(classes) < 2:
        raise ValueError(f"Need at least 2 cuisines to score a model, got {len(classes)}.")
    scores = np.zeros((len(labels), len(classes)))
    predicted = np.empty(len(labels), dtype=object)
    fold_accuracies = []
    folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    for fold, (train_idx, test_idx) in enumerate(folds.split(recipes, labels), start=1):
        pipe = make_pipeline(make_vectorizer(features), clone(model))
        pipe.fit(recipes.iloc[train_idx], labels.iloc[train_idx])
        scores[test_idx] = _scores(pipe, recipes.iloc[test_idx], classes)
        predicted[test_idx] = pipe.predict(recipes.iloc[test_idx])
        fold_accuracies.append(accuracy_score(labels.iloc[test_idx], predicted[test_idx]))
        print(f"  fold {fold}/{N_FOLDS}: accuracy {fold_accuracies[-1]:.4f}")
    return classes, scores, predicted, fold_accuracies


def _roc_curves(y_true_onehot: np.ndarray, scores: np.ndarray, classes) -> dict:
    """ROC curves sampled at the same 101 false-positive rates, so they're
    small to save and easy to average or overlay."""
    per_cuisine = {}
    for k, cuisine in enumerate(classes):
        fpr, tpr, _ = roc_curve(y_true_onehot[:, k], scores[:, k])
        per_cuisine[cuisine] = np.interp(ROC_GRID, fpr, tpr)
    fpr, tpr, _ = roc_curve(y_true_onehot.ravel(), scores.ravel())
    return {
        "fpr": ROC_GRID.tolist(),
        "micro_tpr": np.interp(ROC_GRID, fpr, tpr).tolist(),
        "macro_tpr": np.mean(list(per_cuisine.values()), axis=0).tolist(),
        "per_cuisine_tpr": {c: t.tolist() for c, t in per_cuisine.items()},
    }


def score(name, labels, classes, scores, predicted, fold_accuracies, features, seconds) -> Result:
    """Turn out-of-fold scores and predictions into a `Result`."""
    # One 0/1 column per cuisine (also when there are only two cuisines).
    onehot = (np.asarray(labels)[:, None] == classes[None, :]).astype(int)
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, predicted, labels=classes, average=None, zero_division=0
    )
    per_cuisine = pd.DataFrame(
        {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "auc": [roc_auc_score(onehot[:, k], scores[:, k]) for k in range(len(classes))],
            "recipes": support,
        },
        index=pd.Index(classes, name="cuisine"),
    ).round(4)
    return Result(
        name=name,
        features=features,
        accuracy=float(np.mean(fold_accuracies)),
        accuracy_std=float(np.std(fold_accuracies)),
        macro_f1=float(f1_score(labels, predicted, average="macro", zero_division=0)),
        macro_auc=float(roc_auc_score(onehot, scores, average="macro")),
        micro_auc=float(roc_auc_score(onehot, scores, average="micro")),
        seconds=round(seconds, 1),
        fold_accuracies=[float(a) for a in fold_accuracies],
        per_cuisine=per_cuisine,
        roc=_roc_curves(onehot, scores, classes),
        confusion=pd.DataFrame(
            confusion_matrix(labels, predicted, labels=classes), index=classes, columns=classes
        ),
    )


def plot_roc(result: Result, path: Path) -> None:
    """Every cuisine's ROC curve (light) with the macro and micro averages."""
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(6, 5.5))
        fpr = result.roc["fpr"]
        for i, tpr in enumerate(result.roc["per_cuisine_tpr"].values()):
            ax.plot(fpr, tpr, color=LIGHT_BLUE, lw=0.8, alpha=0.7,
                    label="single cuisine vs. the rest" if i == 0 else None)
        ax.plot(fpr, result.roc["macro_tpr"], color=BLUE, lw=2.2,
                label=f"macro average (AUC {result.macro_auc:.3f})")
        ax.plot(fpr, result.roc["micro_tpr"], color="#191919", lw=1.6, ls="--",
                label=f"micro average (AUC {result.micro_auc:.3f})")
        ax.plot([0, 1], [0, 1], color=TEXT_SECONDARY, lw=1, ls=":", label="random guessing (AUC 0.5)")
        ax.set(xlim=(0, 1), ylim=(0, 1.01), xlabel="False positive rate", ylabel="True positive rate",
               title=f"ROC curves: {result.name}")
        ax.legend(loc="lower right", frameon=False, fontsize=9)
        save_figure(fig, path)


def plot_confusion(result: Result, path: Path) -> None:
    """Share of each true cuisine (row) predicted as each cuisine (column)."""
    with plt.rc_context(STYLE):
        shares = result.confusion.div(result.confusion.sum(axis=1), axis=0)
        fig, ax = plt.subplots(figsize=(8, 7))
        ax.imshow(shares.values, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(shares)), shares.columns, rotation=90)
        ax.set_yticks(range(len(shares)), shares.index)
        ax.grid(False)
        ax.set(xlabel="Predicted cuisine", ylabel="True cuisine",
               title=f"Confusion matrix (share of each row): {result.name}")
        for i in range(len(shares)):
            for j in range(len(shares)):
                if shares.iat[i, j] >= 0.05:
                    ax.text(j, i, f"{shares.iat[i, j]:.2f}".lstrip("0"), ha="center", va="center",
                            fontsize=6.5, color="white" if shares.iat[i, j] > 0.5 else "#191919")
        save_figure(fig, path)


def save_result(result: Result, reports_dir: Path) -> Path:
    path = reports_dir / "results" / f"{result.name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    data = asdict(result)
    data["per_cuisine"] = result.per_cuisine.reset_index().to_dict(orient="records")
    data["confusion"] = {"labels": list(result.confusion.index),
                         "counts": result.confusion.values.tolist()}
    path.write_text(json.dumps(data, indent=1))
    print(f"wrote {path}")
    return path


def evaluate(model, name: str, features: str = "both", data: pd.DataFrame | None = None,
             save: bool = True) -> Result:
    """Cross-validate `model` and report its scores.

    model:    any scikit-learn classifier with predict_proba or
              decision_function, unfitted (e.g. MultinomialNB()).
    name:     short name used in file names and tables, e.g. "naive_bayes".
    features: "both" (default), "words" or "ingredients"; see whats_cooking.features.
    data:     cleaned training recipes; loaded automatically if left out.
    save:     write figures and the results JSON under reports/.
    """
    data = load_train() if data is None else data
    print(f"Evaluating {name} on {len(data):,} recipes ({N_FOLDS}-fold CV, {features} features)")
    start = time.perf_counter()
    classes, scores, predicted, fold_accuracies = cross_validate(
        model, data.ingredients, data.cuisine, features
    )
    result = score(name, data.cuisine, classes, scores, predicted, fold_accuracies, features,
                   time.perf_counter() - start)
    print(f"accuracy {result.accuracy:.4f} ± {result.accuracy_std:.4f} | "
          f"macro F1 {result.macro_f1:.4f} | macro AUC {result.macro_auc:.4f} | "
          f"micro AUC {result.micro_auc:.4f} | {result.seconds:.0f}s")
    if save:
        reports = find_reports_dir()
        (reports / "figures").mkdir(parents=True, exist_ok=True)
        plot_roc(result, reports / "figures" / f"roc_{name}.png")
        plot_confusion(result, reports / "figures" / f"confusion_{name}.png")
        save_result(result, reports)
    return result


def load_results(reports_dir: Path | None = None) -> pd.DataFrame:
    """One row per model evaluated so far, from reports/results/*.json, best first."""
    reports_dir = reports_dir or find_reports_dir()
    rows = []
    for path in sorted((reports_dir / "results").glob("*.json")):
        r = json.loads(path.read_text())
        rows.append({k: r[k] for k in ("name", "features", "accuracy", "accuracy_std",
                                       "macro_f1", "macro_auc", "micro_auc", "seconds")})
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).set_index("name").sort_values("accuracy", ascending=False)


def make_submission(model, name: str, features: str = "both") -> Path:
    """Optional: train on all training recipes, predict the test set, and write
    a Kaggle submission file (submissions/<name>.csv) you can upload under
    "Late Submission" to get an official test-set accuracy."""
    train, test = load_train(), load_test()
    pipe = make_pipeline(make_vectorizer(features), clone(model)).fit(train.ingredients, train.cuisine)
    out = find_reports_dir().parent / "submissions" / f"{name}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": test.id, "cuisine": pipe.predict(test.ingredients)}).to_csv(out, index=False)
    print(f"wrote {out}")
    return out
