import pandas as pd
import pytest

from whats_cooking.canonical import singularize
from whats_cooking.clean import (
    clean_dataframe,
    clean_ingredient,
    clean_recipe,
    normalize_ingredient,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        # already clean
        ("salt", "salt"),
        ("olive oil", "olive oil"),
        # case and surrounding whitespace
        ("  Shaoxing Wine ", "shaoxing wine"),
        # accents
        ("crème fraîche", "creme fraiche"),
        ("tomato purée", "tomato puree"),
        ("Niçoise olives", "nicoise olives"),
        # trademark symbols dropped, brand words kept
        ("Bertolli® Classico Olive Oil", "bertolli classico olive oil"),
        ("Old El Paso™ chopped green chiles", "old el paso chopped green chiles"),
        # apostrophes, including curly and mis-encoded ones
        ("Campbell's Condensed Tomato Soup", "campbells condensed tomato soup"),
        ("sheep’s milk cheese", "sheeps milk cheese"),
        (
            "hellmannâ€™ or best food canola cholesterol free mayonnais",
            "hellmann or best food canola cholesterol free mayonnais",
        ),
        # hyphens and other punctuation become spaces
        ("extra-virgin olive oil", "extra virgin olive oil"),
        ("Spring! Water", "spring water"),
        ("Mrs. Dash", "mrs dash"),
        # ampersand
        ("half & half", "half and half"),
        # percentages
        ("2% reduced-fat milk", "reduced fat milk"),
        ("40% less sodium taco seasoning", "less sodium taco seasoning"),
        # package sizes, in or out of parentheses
        ("(14.5 oz.) diced tomatoes", "diced tomatoes"),
        ("(    oz.) tomato sauce", "tomato sauce"),
        ("8 ounc ziti pasta, cook and drain", "ziti pasta"),
        ("2 1/2 to 3 lb. chicken, cut into serving pieces", "chicken"),
        # other parenthetical notes
        ("kielbasa (not low fat)", "kielbasa"),
        ("asafetida (powder)", "asafetida"),
        # preparation notes after a comma
        ("cream cheese, soften", "cream cheese"),
        ("lasagna noodles, cooked and drained", "lasagna noodles"),
        ("pork chops, 1 inch thick", "pork chops"),
        ("frozen mixed thawed vegetables,", "frozen mixed thawed vegetables"),
        # a comma that is part of the name
        ("boneless, skinless chicken breast", "boneless skinless chicken breast"),
        # digits that are part of the name
        ("7 Up", "7 up"),
        ("v8", "v8"),
        ("mexican style 4 cheese blend", "mexican style 4 cheese blend"),
    ],
)
def test_normalize_ingredient(raw, expected):
    assert normalize_ingredient(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        # brands and product lines
        ("Hidden Valley® Original Ranch® Light dressing", ["ranch dressing"]),
        ("Red Gold® diced tomatoes", ["tomato"]),
        ("Bertolli® Classico Olive Oil", ["olive oil"]),
        ("knorr chicken flavor rice sides", ["chicken rice"]),
        # branded products become their generic name
        ("cool whip", ["whipped cream"]),
        ("frozen whip topping, thaw", ["whipped cream"]),
        ("Kraft Miracle Whip Dressing", ["mayonnaise"]),
        ("velveeta", ["processed cheese"]),
        ("I Can't Believe It's Not Butter!® Spread", ["butter"]),
        ("margarine", ["butter"]),
        ("Earth Balance Natural Buttery Spread", ["butter"]),
        # diet labels
        ("low-fat plain greek yogurt", ["greek yogurt"]),
        ("fat-free mayonnaise", ["mayonnaise"]),
        ("fat free less sodium chicken broth", ["chicken broth"]),
        ("2% reduced-fat milk", ["milk"]),
        # preparation, state and size
        ("soft-shelled crabs", ["crab"]),
        ("boneless skinless chicken breast halves", ["chicken breast"]),
        ("frozen chopped spinach, thawed and squeezed dry", ["spinach"]),
        ("fresh basil leaves", ["basil"]),
        ("garlic cloves", ["garlic"]),
        ("uncook medium shrimp, peel and devein", ["shrimp"]),
        ("raw prawn", ["prawn"]),
        ("roast red peppers, drain", ["red pepper"]),
        ("unsalted dry roast peanuts", ["peanut"]),
        ("roast beef", ["roast beef"]),
        ("(14 oz.) sweetened condensed milk", ["condensed milk"]),
        ("unsweetened cocoa powder", ["cocoa powder"]),
        ("chicken-flavored soup powder", ["soup powder"]),
        ("olive oil flavored cooking spray", ["cooking spray"]),
        ("Knorr® Beef flavored Bouillon Cube", ["beef bouillon"]),
        ("2% low-fat cottage cheese", ["cottage cheese"]),
        ("whole peel tomatoes, undrain and chop", ["tomato"]),
        ("low-fat vanilla yogurt", ["yogurt"]),
        ("nonfat vanilla greek yogurt", ["greek yogurt"]),
        ("vanilla frozen yogurt", ["vanilla frozen yogurt"]),
        ("petit pois", ["pea"]),
        ("cummin", ["cumin"]),
        ("green chiles", ["green chili"]),
        ("bertolli olive oil & garlic sauc", ["olive oil", "garlic sauce"]),
        ("deep-fried tofu", ["tofu"]),
        ("french fried onions", ["onion"]),
        ("fried rice", ["fried rice"]),
        ("chuck roast", ["chuck roast"]),
        ("shredded low-fat jarlsberg cheese", ["jarlsberg cheese"]),
        ("gluten-free baking powder", ["baking powder"]),
        # every pasta shape is pasta; filled pasta, noodles and sauces are not
        ("tri color pasta twists, cooked and drained", ["pasta"]),
        ("bow-tie pasta", ["pasta"]),
        ("penne pasta", ["pasta"]),
        ("spaghetti", ["pasta"]),
        ("lasagna noodles, cooked and drained", ["pasta"]),
        ("whole wheat penne rigate", ["pasta"]),
        ("jumbo shells", ["pasta"]),
        ("Barilla Oven-Ready Lasagne", ["pasta"]),
        ("cheese tortellini", ["cheese tortellini"]),
        ("egg noodles", ["egg noodle"]),
        ("rice vermicelli", ["rice vermicelli"]),
        ("spaghetti squash", ["spaghetti squash"]),
        ("spaghetti sauce", ["spaghetti sauce"]),
        ("taco shells", ["taco shell"]),
        ("pasta sauce", ["pasta sauce"]),
        ("extra-virgin olive oil", ["olive oil"]),
        # cuisine "style"
        ("greek-style vinaigrette", ["vinaigrette"]),
        ("greek style plain yogurt", ["greek yogurt"]),
        ("italian style seasoning", ["italian seasoning"]),
        ("dijon style mustard", ["dijon mustard"]),
        # words already stemmed in the raw data
        ("oyster-flavor sauc", ["oyster sauce"]),
        ("mayonnais", ["mayonnaise"]),
        # synonyms
        ("heavy whipping cream", ["heavy cream"]),
        ("mozzarella cheese", ["mozzarella"]),
        # alternatives and pairs
        ("sweet potatoes & yams", ["sweet potato"]),
        ("regular or convert rice", ["rice"]),
        ("hellmann' or best food real mayonnais", ["mayonnaise"]),
        ("salt and ground black pepper", ["salt", "black pepper"]),
        ("Ro-Tel Diced Tomatoes & Green Chilies", ["tomato", "green chili"]),
        # words that look like modifiers but change the ingredient
        ("half & half", ["half and half"]),
        ("light soy sauce", ["light soy sauce"]),
        ("light corn syrup", ["light corn syrup"]),
        ("light cream cheese", ["cream cheese"]),
        ("light red kidney beans", ["light red kidney bean"]),
        ("sun-dried tomatoes", ["sun dried tomato"]),
        ("whole wheat flour", ["whole wheat flour"]),
        ("baby corn", ["baby corn"]),
        ("dried shrimp", ["dried shrimp"]),
        ("raw sugar", ["raw sugar"]),
        ("peanut butter", ["peanut butter"]),
        ("ground red pepper", ["cayenne pepper"]),
        ("crushed red pepper", ["red pepper flake"]),
        ("dry mustard", ["mustard powder"]),
        ("nonfat dry milk", ["milk powder"]),
        # nothing would be left: keep the text
        ("®", []),
        ("frozen", ["frozen"]),
    ],
)
def test_clean_ingredient(raw, expected):
    assert clean_ingredient(raw) == expected


@pytest.mark.parametrize(
    ("plural", "singular"),
    [
        ("tomatoes", "tomato"),
        ("crabs", "crab"),
        ("berries", "berry"),
        ("cookies", "cookie"),
        ("leaves", "leaf"),
        ("olives", "olive"),
        ("radishes", "radish"),
        ("peaches", "peach"),
        ("chilies", "chili"),
        ("oats", "oat"),
        ("molasses", "molasses"),
        ("hummus", "hummus"),
        ("grits", "grits"),
        ("swiss", "swiss"),
        ("rice", "rice"),
    ],
)
def test_singularize(plural, singular):
    assert singularize(plural) == singular


def test_clean_recipe_drops_empty_and_duplicates_keeping_order():
    raw = ["Salt", "onions", "salt", "®", "garlic", "onions"]
    assert clean_recipe(raw) == ["salt", "onion", "garlic"]


def test_clean_recipe_merges_variants_that_clean_to_the_same_string():
    assert clean_recipe(["low-fat milk", "whole milk", "milk"]) == ["milk"]


def test_clean_recipe_splits_pairs_and_dedupes_across_them():
    raw = ["salt and ground black pepper", "salt", "olive oil"]
    assert clean_recipe(raw) == ["salt", "black pepper", "olive oil"]


def test_clean_dataframe_cleans_ingredients_without_touching_input():
    df = pd.DataFrame(
        {
            "id": [1, 2],
            "cuisine": ["italian", "mexican"],
            "ingredients": [["Olive Oil", "salt"], ["(15 oz.) refried beans"]],
        }
    )
    out = clean_dataframe(df)
    assert out["ingredients"].tolist() == [["olive oil", "salt"], ["refried bean"]]
    assert out[["id", "cuisine"]].equals(df[["id", "cuisine"]])
    assert df["ingredients"].tolist()[0] == ["Olive Oil", "salt"]
