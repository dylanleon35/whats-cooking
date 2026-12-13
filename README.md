# What's Cooking? Predicting a recipe's cuisine from its ingredients

## 1. Introduction

A list of ingredients says a lot about where a dish comes from. Fish sauce,
lemongrass and lime point to Southeast Asia; tortillas, cumin and jalapeño point
to Mexico. This project asks how well a model can make that call from the
ingredient list alone, with no cooking instructions, quantities or recipe title.

The task comes from the Kaggle competition
[*What's Cooking?*](https://www.kaggle.com/competitions/whats-cooking), using
recipe data provided by Yummly. Each recipe is labeled with one of 20 cuisines,
and the goal is to predict the cuisine of unlabeled recipes. Submissions are
scored by **classification accuracy**, the share of test recipes assigned to the
correct cuisine.

This is a multi-class text classification problem with an unusual input. A
recipe is not a sentence but an unordered *set* of short phrases ("ground black
pepper", "low-fat plain greek yogurt"), so word order carries no meaning and the
same ingredient can be written in many ways. Two questions follow, and this
report addresses them in order:

1. **How should the ingredient text be represented?** The raw strings mix brands,
   diet labels, preparation notes and spelling variants. Section 2 describes the
   data and the cleaning that reduces each string to its base ingredient.
2. **Which model separates the cuisines best?** Later sections compare models on
   the cleaned data.

The bar any model must clear is the majority-class baseline. Always predicting
"italian", the most common cuisine, is right **19.7%** of the time.

## 2. Data

### 2.1 Source and format

The data is the competition's two JSON files, downloaded with the Kaggle CLI
into `data/` (which is git-ignored):

| File | Recipes | Fields |
|---|---|---|
| `train.json` | 39,774 | `id`, `cuisine`, `ingredients` |
| `test.json` | 9,944 | `id`, `ingredients` (no label) |

Each recipe is a list of ingredient strings, for example:

```json
{"id": 10259, "cuisine": "greek",
 "ingredients": ["romaine lettuce", "black olives", "grape tomatoes", "garlic",
                 "pepper", "purple onion", "seasoning", "garbanzo beans",
                 "feta cheese crumbles"]}
```

Test labels are not public, so all evaluation in this report uses
cross-validation on the training set.

### 2.2 Cuisines

The 20 classes are heavily imbalanced. Italian (19.7%) and Mexican (16.2%)
together make up more than a third of the training set, while nine cuisines
each have 2.1% or less. Brazilian is the smallest at 467 recipes (1.2%). This
matters for evaluation: a model can score well on accuracy while doing poorly on
the small cuisines, so per-class results should be read alongside overall
accuracy. Cross-validation folds are stratified by cuisine.

![Recipes per cuisine](reports/figures/cuisine_counts.png)

### 2.3 Recipes and ingredients

Recipes are short. The median recipe has 10 ingredients, and half have between
8 and 13. A few are extreme: 22 recipes list a single ingredient, and the
longest lists 65. The test set has the same shape (median 10, mean 10.8).

![Ingredients per recipe](reports/figures/recipe_length.png)

The ingredient vocabulary has a long tail. The training set contains 6,714
distinct ingredient strings, but most are rare. 1,759 appear in only one recipe,
and over half (3,652) appear in five or fewer. Only 78 appear in more than 1,000
recipes. Rare strings are a problem for any model, because there is too little
data to learn what they signal. Many of them are variants of common ingredients
rather than genuinely rare foods.

![Ingredient frequency](reports/figures/ingredient_frequency.png)

The most common ingredients are shared by almost every cuisine. Salt appears in
47% of recipes and garlic in 41%. On their own they say little about the
cuisine; their value lies in combination with more distinctive ingredients.

![Most common ingredients](reports/figures/top_ingredients.png)

### 2.4 Data quality and cleaning

The labels and ids are clean: no field is missing, no recipe is empty and no id
repeats. The ingredient text is
not clean, and it needed cleaning for four reasons:

- **Formatting noise.** Mixed case, accents ("crème fraîche"), trademark symbols
  ("Bertolli® Classico Olive Oil"), mis-decoded characters ("hellmannâ€™"),
  package sizes ("(14.5 oz.) diced tomatoes") and preparation notes after a comma
  ("cream cheese, soften").
- **Words that don't change the ingredient.** Brands ("Red Gold® diced
  tomatoes"), diet labels ("fat-free mayonnaise"), preparation and size
  ("uncook medium shrimp"), "<cuisine> style" ("greek-style vinaigrette") and
  plurals.
- **Words already stemmed in the raw data.** Some strings arrive truncated by a
  stemmer: "oyster-flavor sauc", "mayonnais", "red kidnei beans".
- **Strings naming two ingredients, or a choice between two.** "salt and ground
  black pepper", "sweet potatoes or yams".

Cleaning runs in two stages, implemented in `src/whats_cooking/`:

1. **Normalize** (`clean.py`) fixes the text: lowercase ASCII words, with symbols,
   sizes and comma notes removed.
2. **Reduce to the base ingredient** (`canonical.py`) drops brands, diet labels,
   preparation, size and plurals. It also repairs stemmed words, maps branded
   products to their generic name ("cool whip" → "whipped cream", margarine →
   "butter"), maps every pasta shape to "pasta", keeps the first option of
   "X or Y", and splits the few strings that name two ingredients.

| Raw | Cleaned |
|---|---|
| Hidden Valley® Original Ranch® Light dressing | ranch dressing |
| Red Gold® diced tomatoes | tomato |
| low-fat plain greek yogurt | greek yogurt |
| soft-shelled crabs | crab |
| oyster-flavor sauc | oyster sauce |
| tri color pasta twists, cooked and drained | pasta |
| salt and ground black pepper | salt, black pepper |

Some words that look like modifiers are kept because they change the
ingredient: "light soy sauce", "sun dried tomato", "dried shrimp", "frozen
yogurt", "roast beef". Some names that collapse to the same words are kept apart
because they are different things: "ground red pepper" becomes cayenne pepper,
and "crushed red pepper" becomes red pepper flakes.

Text normalization alone barely changes the data (6,714 → 6,655 distinct
strings). Reducing to the base ingredient merges about a quarter of them, down to
4,891. It also brings the test set closer to the training set: test ingredients
never seen in training drop from 423 to 306.

![Effect of cleaning on vocabulary size](reports/figures/cleaning_vocabulary.png)

The cleaning was verified in `notebooks/02_cleaning_checks.ipynb` and by 141
unit tests in `tests/test_clean.py`. The notebook checks that:

- the output is plain lowercase words, with no empty ingredients or recipes;
- ids and labels are unchanged;
- cleaning twice gives the same result as cleaning once;
- every ingredient a recipe loses is a duplicate of another one in the same
  recipe (e.g. "garlic" and "garlic cloves").

It also lists every merge (705 groups) for manual review.

As a first check that cleaning helps, the notebook trains a TF-IDF + logistic
regression model with 5-fold cross-validation. When each whole ingredient is one
feature, accuracy rises from 0.785 on the raw strings to 0.790 on the cleaned
ones. When the strings are split into words, it stays at 0.791, because splitting
into words already merges most variants.

**Duplicates.** 1,031 training recipes share their exact ingredient set with at
least one other recipe (500 distinct sets). In 14 of those sets the copies carry
different cuisines. They are generic lists that fit several cuisines, such as a
basic bread dough (yeast, flour, salt, sugar, warm water) labeled both French and
Vietnamese, or "butter" alone labeled both French and Indian. These are left in place: they are a small share of the data and
reflect real ambiguity rather than errors. Cross-validation scores may be very
slightly optimistic, because a duplicate can land in both the training and the
validation fold.

## 3. Features and evaluation

### 3.1 From recipes to features

A model needs numbers, so each cleaned recipe becomes a row of numbers with one
column per feature. The value in each column is a **TF-IDF** weight: high
when the feature is distinctive (few recipes use it) and low when it is
everywhere. "Fish sauce" gets a high weight; salt, in 47% of recipes, gets a
low one. Weights are also scaled so long and short recipes are comparable.

Two kinds of features are used side by side
(`src/whats_cooking/features.py`):

- **Whole ingredients.** Each cleaned ingredient is one feature ("soy sauce").
- **Words.** Each word is one feature ("soy", "sauce"), so related ingredients
  ("soy sauce", "dark soy sauce") share information.

Features that appear in only one recipe are dropped, since nothing can be
learned from a single example. That leaves **5,540 features**, of which a
typical recipe uses about 26; the rest are zero.

To choose between the two kinds, two quick, untuned models were run on each
option with the cross-validation described below. They were used only to
choose the features; the tuned models are in the next sections.

| Features | Naive Bayes accuracy | Logistic regression accuracy |
|---|---|---|
| Whole ingredients | 0.747 | 0.789 |
| Words | 0.736 | 0.791 |
| **Both** | **0.760** | **0.792** |

Using both kinds scored best for both models, so it is the default. The gain
was larger for Naive Bayes (+1.3 points) than for logistic regression
(+0.2 points).

### 3.2 How models are scored

Test labels are not public, so every model is scored with **5-fold stratified
cross-validation** on the training set (`src/whats_cooking/evaluate.py`). The
recipes are split into five parts with the same mix of cuisines. Each model
is trained on four parts and tested on the fifth, five times, so every recipe
is predicted once by a model that never saw it. All models use the **same five
splits**, so the comparison is fair. The features are built inside each split
from the training part only, so no information from the test part leaks in.

Each model is reported with four scores:

- **Accuracy**: the share of recipes assigned the right cuisine (the Kaggle
  metric), with its standard deviation across the five folds.
- **Macro F1**: precision and recall combined, averaged over the 20 cuisines
  equally. Because of the class imbalance (Section 2.2), this shows whether a
  model also does well on small cuisines and not only on Italian and Mexican.
- **ROC curves and AUC**: with 20 classes, each cuisine gets a
  "this cuisine vs. all others" ROC curve. It plots the share of that
  cuisine's recipes the model catches against the share of other recipes it
  wrongly flags as it becomes less strict. **AUC**, the area under the curve,
  runs from 0.5 (random guessing) to 1.0 (perfect).
  - **Macro AUC** averages the 20 cuisines' AUCs equally. This is the main AUC
    used to compare models.
  - **Micro AUC** pools all recipe and cuisine pairs into one curve.

Each model's ROC curves, confusion matrix and per-cuisine scores are saved to
`reports/figures/` and `reports/results/`.

### 3.3 Baseline

A model that always predicts the most common cuisine scores:

| Accuracy | Macro F1 | Macro AUC | Micro AUC |
|---|---|---|---|
| 0.197 | 0.016 | 0.500 | 0.749 |

The baseline shows why macro AUC is the main AUC. Micro AUC reaches 0.75
without looking at a single ingredient, because pooling the cuisines
rewards knowing that Italian is common. Macro AUC stays at 0.5, the level of
random guessing.

![Baseline ROC curves](reports/figures/roc_baseline_most_common.png)

Verified in `notebooks/03_features_and_scoring.ipynb` and by 12 unit tests in
`tests/test_evaluate.py`.


## 6. Model comparison and conclusion

This section will bring the individual model results together after they are
merged. The comparison notebook reads the saved results in
`reports/results/` and produces tables and figures without retraining the
models. Final findings are pending the remaining model results.

### 6.1 Evaluation overview

Use the shared five-fold stratified cross-validation procedure from Section 3.
Accuracy is the main metric; macro F1 and macro AUC help assess performance
across all 20 cuisines. Confirm that each result uses the same training data
and folds, and record the feature configuration for each model.

### 6.2 Overall model performance

- Add a table of mean accuracy, accuracy standard deviation, macro F1, macro
  AUC, micro AUC and feature configuration for each model.
- Report the accuracy gain over the majority-class baseline in percentage
  points.

### 6.3 ROC and fold consistency

- Compare the macro ROC curves and AUCs.
- Discuss variation across the five folds without treating small differences
  as proof that one model is better.

### 6.4 Per-cuisine performance and error analysis

- Compare F1 across cuisines, including the smaller classes.
- Identify frequent misclassifications and discuss possible ingredient
  overlap, supported by the confusion matrices.

### 6.5 Computational efficiency

- Compare accuracy with total cross-validation runtime.
- Note differences in hardware, settings or feature configurations.

### 6.6 Final model selection

- Identify the strongest model once all results are available.
- Explain the choice using accuracy, macro F1, macro AUC, fold consistency
  and observed trade-offs.

### 6.7 Limitations and conclusion

- Discuss class imbalance, ambiguous labels, duplicate ingredient sets,
  ingredient-only features and the lack of public test labels.
- Summarize the findings and suggest improvements based on the actual results.

Run `notebooks/06_model_comparison.ipynb` after the result files have been
merged. Set `SAVE_FIGURES = True` to save comparison figures in
`reports/figures/` for the final report. The notebook requires only the
saved JSON results, not the Kaggle data or model training.

## Reproducing

Requires [uv](https://docs.astral.sh/uv/) and a Kaggle API token in
`~/.kaggle/`.

```bash
uv sync
uv run kaggle competitions download -c whats-cooking -p data   # then unzip into data/
uv run python -m whats_cooking.clean     # writes data/processed/{train,test}.json
uv run python -m whats_cooking.figures   # writes reports/figures/*.png
uv run python -c "from sklearn.dummy import DummyClassifier; from whats_cooking.evaluate import evaluate; evaluate(DummyClassifier(), 'baseline_most_common')"
uv run pytest
```

Notebooks: `notebooks/01_eda.ipynb` (exploration),
`notebooks/02_cleaning_checks.ipynb` (cleaning verification) and
`notebooks/03_features_and_scoring.ipynb` (features and scoring).
