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

Throughout this report, a recipe's **cuisine** means the country or region its
dish comes from. Eighteen of the 20 cuisines are countries; two are regions of
the United States:

| Type | Cuisines |
|---|---|
| Countries (18) | Brazilian, British, Chinese, Filipino, French, Greek, Indian, Irish, Italian, Jamaican, Japanese, Korean, Mexican, Moroccan, Russian, Spanish, Thai, Vietnamese |
| US regions (2) | Southern US, Cajun/Creole (Louisiana) |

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

We downloaded the competition's two source files, `train.json` and
`test.json`, from Kaggle into `data/` (which is git-ignored):

| File | Recipes | Fields |
|---|---|---|
| `train.json` | 39,774 | `id`, `cuisine`, `ingredients` |
| `test.json` | 9,944 | `id`, `ingredients` (no cuisine) |

Each file is a list of recipes. Each recipe has an id, its cuisine (training
set only) and a list of ingredient strings. These are the first three recipes
of the training set, one per row:

| `id` | `cuisine` | `ingredients` |
|---:|---|---|
| 10259 | greek | romaine lettuce, black olives, grape tomatoes, garlic, pepper, purple onion, seasoning, garbanzo beans, feta cheese crumbles |
| 25693 | southern_us | plain flour, ground pepper, salt, tomatoes, ground black pepper, thyme, eggs, green tomatoes, yellow corn meal, milk, vegetable oil |
| 20130 | filipino | eggs, pepper, salt, mayonaise, cooking oil, green chilies, grilled chicken breasts, garlic powder, yellow onion, soy sauce, butter, chicken livers |

In the file itself, the first recipe looks like this:

```json
{
  "id": 10259,
  "cuisine": "greek",
  "ingredients": [
    "romaine lettuce", "black olives", "grape tomatoes", "garlic", "pepper",
    "purple onion", "seasoning", "garbanzo beans", "feta cheese crumbles"
  ]
}
```

Test recipes have the same form without `cuisine`, for example id 18009:
baking powder, eggs, all-purpose flour, raisins, milk, white sugar.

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

A model cannot read words; it needs numbers. So each cleaned recipe becomes a
row of numbers, with one column for every ingredient or word that appears in
the data. Each of these columns is called a **feature**. A recipe has a
non-zero number only in the columns for its own ingredients and zero
everywhere else.

The number in each column is a **TF-IDF** weight (*term frequency–inverse
document frequency*), a standard way to turn text into numbers. It answers the
question "how much does this ingredient tell us about this recipe?" and is the
product of two parts:

- **Term frequency (TF)**: how often the ingredient appears in this recipe.
  For ingredient lists this is almost always once, so TF mostly just records
  whether the ingredient is there.
- **Inverse document frequency (IDF)**: how rare the ingredient is across all
  recipes. An ingredient that almost every recipe uses gets a low IDF, because
  seeing it says little about the cuisine. A rare one gets a high IDF.

| Ingredient | Share of recipes that use it | IDF |
|---|---:|---:|
| salt | 47.3% | 1.75 |
| garlic | 41.3% | 1.88 |
| fish sauce | 3.1% | 4.46 |
| garam masala | 2.3% | 4.76 |
| lemongrass | 1.2% | 5.45 |

So in a recipe that contains both, fish sauce gets about two and a half times
the weight of salt. That matches intuition: fish sauce points strongly to
Southeast Asia, while salt could be from any cuisine. Finally, each recipe's row
is scaled to the same overall size, so a recipe with 30 ingredients does not
count as "more" than one with 5.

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

Verified in `notebooks/03_features_and_scoring.ipynb` and by 25 unit tests in
`tests/test_evaluate.py`.

### 3.4 Choice of models

We compared four models from two families, each with a simple model and a
stronger one. This lets the comparison answer two questions: which family
suits this data, and whether the stronger model helps within each family.

| Family | Simple model | Stronger model |
|---|---|---|
| Linear | Multinomial Naive Bayes | Logistic regression |
| Tree-based | Decision tree | Random forest |

A **linear** model gives every feature a weight for each cuisine and adds up
the weights of a recipe's ingredients; the cuisine with the highest total wins.
A **tree-based** model instead asks a series of yes/no questions ("does it
contain soy sauce?", then "does it contain ginger?") and follows the answers to
a prediction.

- **Multinomial Naive Bayes** is the classic first model for classifying text.
  It is designed for word counts and also works with TF-IDF weights. It trains
  in seconds and gives a strong, simple reference point.
- **Logistic regression** is a standard choice when there are thousands of
  features but each recipe uses only a few of them (here about 26 of 5,540),
  as in our data. Its weights are easy to read (which ingredients point to which
  cuisine), and it gives a probability for each cuisine.
- **A decision tree** works differently from the linear models and is easy to
  interpret. Because each question depends on the answers before it, it can
  learn combinations of ingredients, which the linear models only add up one
  at a time.
- **A random forest** fixes the single tree's main weakness. A single tree tends
  to memorize details of the recipes it was trained on that do not carry over to
  new recipes (**overfitting**). A forest averages many trees, each trained on a
  different random sample of the recipes, which smooths those details out.

All four give a score for each cuisine, not only a single answer, which the ROC
curves and AUC in Section 3.2 need. The shared scoring code rejects models that
cannot give such scores.

## 4. Logistic regression and Multinomial Naive Bayes

Both models use TF-IDF features for whole ingredients and individual words.
We evaluated them on the same five stratified folds of the 39,774 labeled
recipes, using the procedure in Section 3.2.

### 4.1 How the models work

**Multinomial Naive Bayes** learns how common each feature is within each
cuisine. It combines the evidence from a recipe's ingredients with the
training frequency of each cuisine to predict the most likely label. The
model assumes features are independent within a cuisine, so related features
such as "fish sauce" and "sauce" can reinforce the same evidence. Smoothing
gives unseen feature–cuisine combinations a nonzero probability. Of the five
smoothing values tested, `alpha=0.1` gave the best accuracy, macro F1, and
macro AUC. We selected it on the same folds used to report its scores, so
those scores may be slightly optimistic.

**Logistic regression** learns a weight for each feature and cuisine. For
each recipe, it combines the TF-IDF values with those weights, converts the
resulting scores to probabilities across the 20 cuisines, and predicts the
cuisine with the highest probability. We kept the default regularization
and set `max_iter=1000` to give the optimizer more iterations to converge.

### 4.2 Cross-validation results

| Model | Accuracy | Macro F1 | Macro AUC |
|---|---:|---:|---:|
| Multinomial Naive Bayes (`alpha=0.1`) | 76.08% | 0.6865 | 0.9697 |
| Logistic regression | **79.64%** | **0.7254** | **0.9771** |

Logistic regression scored higher on all three metrics, with a 3.56 percentage
point accuracy gain over Naive Bayes. Both models exceeded the 19.7%
majority-class baseline. Their macro F1 scores were lower than their overall
accuracy, reflecting weaker performance on some cuisines when each cuisine
counts equally.

**Kaggle test score.** We trained logistic regression on all 39,774 labeled
recipes, predicted the 9,944 test recipes (`make_submission` in
`src/whats_cooking/evaluate.py`) and submitted the predictions to Kaggle as a
late submission. It scored **79.37%** accuracy, 0.27 points below the
cross-validation estimate, so cross-validation predicts test performance well.

| | Accuracy |
|---|---:|
| Leaderboard #1 | 83.22% |
| Leaderboard #100 | 81.09% |
| **Our logistic regression (Kaggle test set)** | **79.37%** |
| Leaderboard median | 78.26% |

That score would rank about 312th of the competition's 1,388 teams (top 22%).
Late submissions are scored but not added to the leaderboard, which closed in
2015.

[Naive Bayes ROC curves](reports/figures/roc_naive_bayes.png) ·
[Logistic regression ROC curves](reports/figures/roc_logistic_regression.png)

### 4.3 Hardest cuisines

Recall measures the share of a cuisine's recipes that the model correctly
identifies. These were the five cuisines with the lowest logistic regression
recall, and Naive Bayes also struggled with them.

| Cuisine | Recipes | Naive Bayes recall | Logistic regression recall |
|---|---:|---:|---:|
| Russian | 489 | 46.22% | 42.94% |
| British | 804 | 44.90% | 44.90% |
| Spanish | 989 | 46.92% | 49.24% |
| Irish | 667 | 52.17% | 50.07% |
| Brazilian | 467 | 51.82% | 56.32% |

Each of these cuisines had fewer than 1,000 recipes. In the logistic
regression confusion matrix, common mix-ups included Russian recipes
predicted as French, Spanish as Italian, Brazilian as Mexican, and British
or Irish as Southern US or French. Shared ingredients may help explain
these errors.

[Logistic regression confusion matrix](reports/figures/confusion_logistic_regression.png)

## 5. Decision tree and random forest

Both models use the TF-IDF features and the same five
stratified folds (Section 3.2).

### 5.1 How the models work

**Decision tree** A tree learns a series of yes/no questions about the features and predicts the most common cuisine in the leaf a recipe ends up in. Unrestricted trees overfit, so we tuned `max_depth` and `min_samples_leaf`. The best accuracy (62.84%) came from no depth limit and `min_samples_leaf=1`. Macro AUC favored more restricted trees (up to 0.854, against 0.744 for the selected one), but we chose by accuracy.

**Random forest** A forest averages the probabilities of many trees, each trained on a random sample of recipes and limited to a random subset of features at each split. We tuned the number of trees and `max_features`; 300 trees with `"sqrt"` was best on all three metrics, though the differences between settings were small. Settings were chosen on the same folds used to report scores, so scores may be slightly optimistic.

### 5.2 Cross-validation results

| Model | Accuracy | Macro F1 | Macro AUC |
|---|---:|---:|---:|
| Decision tree (`max_depth=None`, `min_samples_leaf=1`) | 62.84% | 0.5140 | 0.7435 |
| Random forest (300 trees, `max_features="sqrt"`) | **75.91%** | **0.6654** | **0.9689** |

The forest scored higher on all three metrics, with a 13.07 percentage point
accuracy gain. The gap is largest for macro AUC, because a single tree's
probabilities take few distinct values while averaging trees smooths them. It
was also more stable across folds (accuracy standard deviation 0.0031 vs.
0.0058).

Total cross-validation time was 78s for the tree and 320s for the forest.
This includes feature building and prediction, and the forest used all CPU
cores, so the ratio depends on the machine.

![Decision tree ROC curves](reports/figures/roc_decision_tree.png)
![Random forest ROC curves](reports/figures/roc_random_forest.png)

### 5.3 Hardest cuisines

These are the five cuisines with the lowest random forest recall.

| Cuisine | Recipes | Decision tree recall | Random forest recall | Logistic regression recall |
|---|---:|---:|---:|---:|
| British | 804 | 27.36% | 26.62% | 44.90% |
| Russian | 489 | 24.54% | 26.99% | 42.94% |
| Spanish | 989 | 34.48% | 31.75% | 49.24% |
| Irish | 667 | 31.93% | 33.43% | 50.07% |
| Brazilian | 467 | 43.04% | 46.47% | 56.32% |

The forest is no better than the single tree on these cuisines (changes from -2.7 to +3.4 points). In its confusion matrix, these cuisines are mostly mistaken for larger ones: British and Irish for Southern US or French, Spanish for Italian or Mexican, Russian for Southern US, French or Italian, and Brazilian for Mexican or Italian. This suggests the forest favors common cuisines when unsure. It gains most on large cuisines such as Chinese, Southern US and Indian.

![Random forest confusion matrix](reports/figures/confusion_random_forest.png)

## 6. Model comparison and conclusion

### 6.1 Evaluation overview

We compared the four trained models and the majority-class baseline using
the five stratified cross-validation folds described in Section 3. Each
model used both whole-ingredient and individual-word TF-IDF features. The
results below come from the saved JSON files for all 39,774 labeled recipes.

Our main metric is accuracy since it is also the metric used by Kaggle.
We included macro F1 and macro AUC because the number of recipes varies
quite a bit between cuisines. The comparison was generated with
[`notebooks/06_model_comparison.ipynb`](notebooks/06_model_comparison.ipynb).

### 6.2 Overall model performance

| Model | Accuracy | Fold SD (pp) | Macro F1 | Macro AUC | Micro AUC | Gain over baseline (pp) |
|---|---:|---:|---:|---:|---:|---:|
| Logistic regression | **79.64%** | 0.28 | **0.7254** | **0.9771** | **0.9848** | +59.93 |
| Multinomial Naive Bayes | 76.08% | 0.32 | 0.6865 | 0.9697 | 0.9785 | +56.37 |
| Random forest | 75.91% | 0.31 | 0.6654 | 0.9689 | 0.9786 | +56.20 |
| Decision tree | 62.84% | 0.58 | 0.5140 | 0.7435 | 0.8046 | +43.13 |
| Majority-class baseline | 19.71% | 0.01 | 0.0165 | 0.4996 | 0.7493 | 0.00 |

SD is the standard deviation across folds; pp means percentage points.
The gains are calculated before rounding.

![Accuracy comparison](reports/figures/comparison_accuracy.png)

All four trained models performed better than the baseline. Logistic
regression had the highest accuracy, outperforming Naive Bayes by 3.56
percentage points. Random forest improved on the decision tree by 13.07
points, but still fell short of both logistic regression and Naive Bayes.
The difference between Naive Bayes and random forest was only 0.17 points,
so accuracy alone does not give us much reason to prefer one over the other.
Naive Bayes did have a higher macro F1 score.

One possible reason the two linear models did well is that the TF-IDF
representation is sparse and contains a large number of features. Logistic
regression can combine the weights of many features at once, while a tree
has to learn a series of individual splits. The improvement from a single
tree to a forest suggests that combining trees helps, although it was not
enough to outperform the other models in this experiment.

[Comparison of F1 and AUC](reports/figures/comparison_metrics.png)

### 6.3 ROC and fold consistency

![Macro ROC comparison](reports/figures/comparison_macro_roc.png)

Logistic regression also had the highest macro AUC at 0.9771. Naive Bayes
and random forest were fairly close, while the decision tree had a much
lower AUC of 0.7435. This suggests that the top three models generally
ranked recipes of the correct cuisine well, even when their final
predictions were wrong. The majority-class baseline had a macro AUC
close to 0.5 despite its higher micro AUC, which is why looking at both
types of AUC is useful.

Logistic regression was also the most consistent of the four trained
models. Its accuracy ranged from 79.26% to 80.13% across the five folds,
with a standard deviation of 0.28 points. The decision tree varied the
most (0.58 points). These values describe the spread across the folds;
they are not confidence intervals or proof of statistical significance.

[Accuracy across the five folds](reports/figures/comparison_fold_accuracy.png)

### 6.4 Per-cuisine performance and error analysis

![F1 scores by cuisine and model](reports/figures/comparison_per_cuisine_f1.png)

The overall accuracy does not tell the whole story. For logistic regression,
the F1 scores for Mexican, Indian and Italian were 0.9176, 0.8904 and 0.8531,
respectively. Russian and British had F1 scores of only 0.5192 and 0.5205.
Russian, British and Spanish were also the three cuisines with the lowest
F1 scores in both Naive Bayes and random forest. These smaller classes
have fewer examples for the models to learn from.

The confusion matrix shows that cuisines are not misclassified evenly.
Below are the five most frequent errors made by logistic regression.

| Actual cuisine | Predicted cuisine | Recipes | Share of actual cuisine |
|---|---|---:|---:|
| French | Italian | 502 | 18.97% |
| Italian | French | 331 | 4.22% |
| Cajun/Creole | Southern US | 256 | 16.56% |
| Greek | Italian | 206 | 17.53% |
| Spanish | Italian | 185 | 18.71% |

![Logistic regression confusion matrix, normalized by actual cuisine](reports/figures/comparison_leading_confusion.png)

French and Italian were frequently confused in both directions. Italian
was also a common incorrect prediction for Greek and Spanish recipes.
Cajun/Creole and Southern US were another recurring mix-up. Some of these
errors may be related to shared ingredients and the imbalance between
classes, although the confusion matrices alone cannot confirm the cause.
For example, random forest incorrectly classified 346 Spanish recipes as
Italian (34.98% of the Spanish recipes), compared with 185 for logistic
regression.

### 6.5 Computational efficiency

| Model | Total CV evaluation time |
|---|---:|
| Majority-class baseline | 1.8 s |
| Multinomial Naive Bayes | 2.8 s |
| Logistic regression | 10.3 s |
| Decision tree | 78.2 s |
| Random forest | 320.0 s |

Naive Bayes had the shortest recorded evaluation time among the trained
models. Logistic regression took 10.3 seconds, which was still relatively
short compared with the decision tree and random forest. Random forest
took more than five minutes and did not offer an accuracy improvement
over logistic regression or Naive Bayes.

These times include feature extraction, model fitting and scoring over
the five folds. They do not measure the time needed to predict a single
recipe or the time spent tuning parameters. The runs may also have been
performed on different computers, so the times are useful for a rough
comparison rather than a controlled benchmark.

[Accuracy versus evaluation time](reports/figures/comparison_runtime.png)

### 6.6 Final model selection

Based on the four models evaluated, we would select logistic regression.
It had the highest accuracy, macro F1 and macro AUC, as well as the lowest
variation in accuracy among the trained models. Its evaluation time was
also reasonable. Naive Bayes would be a good alternative if speed was
the main concern.

As reported in Section 4.2, logistic regression scored 79.37% on the
Kaggle test set. This was only 0.27 percentage points below its
cross-validation accuracy, giving us additional evidence that the model
generalized well to unseen recipes. We do not have comparable Kaggle
test scores for the other models in the saved results, so our overall
comparison is based on cross-validation.

### 6.7 Limitations and conclusion

There are some limitations to our results. The class distribution is
uneven, some cuisines share similar ingredients, and a recipe's ingredient
list does not always give enough information to determine its cuisine.
Duplicate ingredient sets can also appear in different validation folds,
as discussed in Section 2.4. In addition, several model settings were
selected using the same folds used to report their results, which may
make the scores slightly optimistic.

For future work, we could test class weighting or other ways of
addressing the smaller cuisines and compare the results using macro F1.
Keeping duplicate ingredient sets in the same fold and using separate
validation for parameter selection would give us a more reliable estimate
of performance. Testing another linear classifier or adding ingredient
combinations could also be useful.

Overall, the results show that ingredient lists contain enough
information to predict a recipe's cuisine with fairly good accuracy.
Logistic regression performed best out of the four models we compared,
reaching 79.64% cross-validation accuracy compared with 19.71% for the
baseline. There is still room for improvement, especially for cuisines
with fewer recipes or ingredients in common with other cuisines.

## Environment setup

The project uses [uv](https://docs.astral.sh/uv/) to manage Python and its
packages. `uv sync` installs the exact versions recorded in `uv.lock`, so
everyone runs the same code on the same library versions.

**Quick start:** run the setup script from the top folder of the repo. It
installs uv if needed, installs the packages, then walks you through getting
the Kaggle data, cleaning it and checking that everything works. It's safe to
run again at any time, e.g. after a `git pull`; finished steps are skipped.

- Windows: double-click `setup.bat`, or run `.\setup.bat` in a terminal.
- macOS or Linux: run `./setup.sh`.

The steps below do the same by hand.

### 1. Install uv

macOS or Linux:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Windows (PowerShell, no admin rights needed):

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

or `winget install --id=astral-sh.uv -e`. Close and reopen the terminal
afterwards so `uv` is on your PATH.

### 2. Create the environment

From the top folder of the repo:

```bash
uv sync
```

This downloads Python 3.13 if needed and installs every package into a `.venv`
folder. There is no environment to activate: put `uv run` in front of a
command to run it inside the environment, e.g. `uv run pytest`.

### 3. Get the data

Put a Kaggle API token (kaggle.com → Settings → API → Create New Token) at
`~/.kaggle/kaggle.json`, or `%USERPROFILE%\.kaggle\kaggle.json` on Windows,
and accept the competition's rules on its Kaggle page. Then:

```bash
uv run kaggle competitions download -c whats-cooking -p data
uv run python -m zipfile -e data/whats-cooking.zip data   # unzip; works on every OS
uv run python -m whats_cooking.clean                      # writes data/processed/{train,test}.json
```

If the download unpacks to `train.json.zip` and `test.json.zip`, unzip those
the same way, so that `data/train.json` and `data/test.json` exist. Or copy
those two files into `data/` by hand before the last step.

### 4. Open the notebooks

```bash
uv run jupyter lab
```

In VS Code, choose `.venv/bin/python` (`.venv\Scripts\python.exe` on Windows)
as the notebook kernel instead.

### Tips

- **Coming from Anaconda:** run `conda deactivate` until no environment name
  such as `(base)` shows in the prompt. uv doesn't need conda, and mixing the
  two makes it unclear which Python is running.
- **Windows and OneDrive:** keep the repo outside OneDrive-synced folders such
  as Documents or Desktop. Syncing the thousands of files in `.venv` is slow and
  can lock files during installs.
- **After every `git pull`:** run `uv sync` again in case the packages changed.
  If the cleaning code (`clean.py`, `canonical.py`) changed, also rerun
  `uv run python -m whats_cooking.clean` once; until then, loading the data
  re-cleans it from scratch each time (about 20 seconds).

## Reproducing

Set up the environment and download the data first (see
[Environment setup](#environment-setup)).

```bash
uv sync
uv run python -m whats_cooking.clean     # writes data/processed/{train,test}.json
uv run python -m whats_cooking.figures   # writes reports/figures/*.png
uv run python -c "from sklearn.dummy import DummyClassifier; from whats_cooking.evaluate import evaluate; evaluate(DummyClassifier(), 'baseline_most_common')"
uv run pytest
```

Notebooks: `notebooks/01_eda.ipynb` (exploration),
`notebooks/02_cleaning_checks.ipynb` (cleaning verification) and
`notebooks/03_features_and_scoring.ipynb` (features and scoring).
