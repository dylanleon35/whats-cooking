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

## Reproducing

Requires [uv](https://docs.astral.sh/uv/) and a Kaggle API token in
`~/.kaggle/`.

```bash
uv sync
uv run kaggle competitions download -c whats-cooking -p data   # then unzip into data/
uv run python -m whats_cooking.clean     # writes data/processed/{train,test}.json
uv run python -m whats_cooking.figures   # writes reports/figures/*.png
uv run pytest
```

Notebooks: `notebooks/01_eda.ipynb` (exploration) and
`notebooks/02_cleaning_checks.ipynb` (cleaning verification).
