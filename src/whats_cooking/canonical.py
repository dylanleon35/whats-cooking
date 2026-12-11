"""Reduce a normalized ingredient string to its base ingredient.

`whats_cooking.clean` makes the text uniform (lowercase ASCII words). This module
then removes what does not change which ingredient it is:

- brand and product-line names: "red gold diced tomatoes" -> "tomato";
- diet labels: "fat free mayonnaise" -> "mayonnaise";
- preparation, state and size: "soft shelled crabs" -> "crab";
- "<cuisine> style": "greek style vinaigrette" -> "vinaigrette";
- plurals: "tomatoes" -> "tomato".

It also repairs words that are already Porter-stemmed in the raw data
("oyster flavor sauc" -> "oyster sauce"), maps branded products to their generic
name ("cool whip" -> "whipped cream"), takes the first of "X or Y" alternatives
and splits the few strings that name two ingredients ("salt and ground black
pepper" -> "salt", "black pepper").
"""

import re

# Words already Porter-stemmed (or misspelled) in the raw data, mapped to the full word.
_SPELLING = {
    "activ": "active",
    "artichok": "artichoke",
    "asafetida": "asafoetida",
    "bai": "bay",
    "beansprouts": "bean sprouts",
    "blueberri": "blueberry",
    "breadcrumbs": "bread crumbs",
    "burgundi": "burgundy",
    "calamata": "kalamata",
    "cardamon": "cardamom",
    "chees": "cheese",
    "cheesi": "cheesy",
    "chilegarlic": "chile garlic",
    "coars": "coarse",
    "collect": "collection",
    "convert": "converted",
    "cooki": "cookie",
    "cottag": "cottage",
    "creami": "creamy",
    "crimini": "cremini",
    "dillweed": "dill",
    "doubl": "double",
    "dri": "dried",
    "fatfree": "fat free",
    "fettucine": "fettuccine",
    "filo": "phyllo",
    "firmli": "firmly",
    "gingerroot": "ginger",
    "guacamol": "guacamole",
    "hellmanns": "hellmann",
    "hoagi": "hoagie",
    "homestyl": "homestyle",
    "ic": "ice",
    "jalape": "jalapeno",
    "jelli": "jelly",
    "jonshonville": "johnsonville",
    "kidnei": "kidney",
    "leav": "leaves",
    "lettuc": "lettuce",
    "linguini": "linguine",
    "lowfat": "low fat",
    "lowsodium": "low sodium",
    "mayonais": "mayonnaise",
    "mayonaise": "mayonnaise",
    "mayonnais": "mayonnaise",
    "noodl": "noodle",
    "oliv": "olive",
    "orang": "orange",
    "parmagiano": "parmigiano",
    "parslei": "parsley",
    "petit": "petite",
    "piecrust": "pie crust",
    "piecrusts": "pie crust",
    "pinenuts": "pine nuts",
    "portabello": "portobello",
    "prepar": "prepared",
    "preserv": "preserved",
    "purpos": "purpose",
    "quickcooking": "quick cooking",
    "raspberri": "raspberry",
    "recip": "recipe",
    "reduc": "reduced",
    "romain": "romaine",
    "rosemari": "rosemary",
    "sauc": "sauce",
    "sausag": "sausage",
    "secret": "secrets",
    "soi": "soy",
    "strawberri": "strawberry",
    "sundried": "sun dried",
    "tradit": "traditional",
    "tumeric": "turmeric",
    "turkei": "turkey",
    "uncook": "uncooked",
    "blackpepper": "black pepper",
    "bellpepper": "bell pepper",
    "cummin": "cumin",
    "cuminseed": "cumin seed",
    "proscuitto": "prosciutto",
    "nappa": "napa",
    "chile": "chili",
    "chiles": "chilies",
    "chilli": "chili",
    "chillies": "chilies",
    "yoghurt": "yogurt",
    "unsalt": "unsalted",
    "unsweeten": "unsweetened",
    "vinaigrett": "vinaigrette",
}

# Whole-phrase rewrites, applied in order after spelling repair. Mostly branded
# products whose brand *is* the product name, and synonyms for one ingredient.
_REWRITES = [
    (r"\blemon grass?\b", "lemongrass"),
    (r"\bpetite? pois\b", "peas"),
    (r"\bwhole peel\b", ""),
    (r"\bsweet potatoes? (?:and|or) yams?\b", "sweet potato"),
    (r"\bgreek style (?:plain )?yogurt\b", "greek yogurt"),
    (r"\bdijon style\b", "dijon"),
    (r"\b(\w+) style seasoning\b", r"\1 seasoning"),
    # Same name, different ingredients: keep them apart before "ground" etc. go.
    (r"\bground red pepper\b", "cayenne pepper"),
    (r"\bcrushed red pepper(?: flakes)?\b", "red pepper flakes"),
    (r"^(?:freshly )?ground pepper$", "black pepper"),
    (r"\b(?:dry|ground) mustard\b", "mustard powder"),
    (r"\b(?:dry|dried|powdered) milk(?: powder)?\b", "milk powder"),
    (r"\b(?:small|large) curd cottage\b", "cottage"),
    (r"\bwhole milk (?=\w)", ""),
    (r"\bcut up\b", ""),
    # "chicken flavored soup powder" -> "soup powder"; bouillon keeps its flavor.
    (r"\b(?:olive oil|\w+) flavored (?!bouillon)(?=\w)", ""),
    # "roast red peppers" is a cooking method; "roast beef", "chuck roast" are meats.
    (r"\broast (?!beef|chicken|duck|lamb|pork|turkey)(?=\w)", ""),
    (r"\b(rice|pasta) sides\b", r"\1"),
    (r"\belmlea single\b.*", "single cream"),
    # "<cheese> cheese" -> "<cheese>", so "mozzarella" and "mozzarella cheese" merge.
    (
        (
            r"\b(asiago|brie|camembert|cheddar|cotija|emmenthal|feta|fontina|gorgonzola|"
            r"gouda|gruyere|halloumi|havarti|manchego|mascarpone|monterey jack|"
            r"mozzarella|neufchatel|paneer|parmesan|pecorino romano|pecorino|"
            r"pepper jack|provolone|queso fresco|ricotta|romano) cheese\b"
        ),
        r"\1",
    ),
    # Whipped toppings stand in for whipped cream.
    (
        (
            r"^(?:.* )?(?:cool whip|dream whip|top whip|"
            r"(?:whip|whipped)(?: dessert)? topping|cream sweetened whip)\b.*$"
        ),
        "whipped cream",
    ),
    (r"^(?:heavy )?whipping(?: heavy)? cream$", "heavy cream"),
    (r"\bmiracle whip\b.*", "mayonnaise"),
    (r"^velveeta\b.*", "processed cheese"),
    (r"^splenda\b.*|^truvia\b.*", "sweetener"),
    (r"^(?:jell o|jello)\b.*", "gelatin"),
    (r"^bisquick\b.*", "baking mix"),
    (r"^crisco(?: shortening)?$", "shortening"),
    (r"^karo\b.*", "corn syrup"),
    (r"^accent(?: seasoning)?$", "msg"),
    (r"^bacardi(?: superior)?$", "white rum"),
    (r"^mrs dash\b.*", "herb seasoning"),
    # Margarine and buttery spreads stand in for butter.
    (
        (
            r"^(?:.* )?(?:margarine|buttery|butter margarine|country crock|"
            r"earth balance|flora|i cant believe its not butter|"
            r"i cant believ it not butter|promise|promis)\b.*$"
        ),
        "butter",
    ),
    (r"^(?:ro tel|rotel)(?: diced)? tomatoes\b.*", "diced tomatoes and green chilies"),
    (r"\bminicub\b", "bouillon cube"),
    (r"\bsoft shelled\b", ""),
]

_BRANDS = [
    "a taste of thai",
    "bertolli",
    "best food",
    "best foods",
    "bragg",
    "breyers",
    "barilla",
    "campbells",
    "cholula",
    "crisco",
    "earth balance",
    "fisher",
    "knudsen",
    "crystal farms",
    "del monte",
    "diamond crystal",
    "domino",
    "egglands best",
    "emerils",
    "franks",
    "goya",
    "green giant",
    "heinz",
    "hellmann",
    "herdez",
    "hidden valley",
    "honeysuckle white",
    "imperial sugar",
    "jimmy dean",
    "johnsonville",
    "kewpie",
    "kikkoman",
    "knorr",
    "knox",
    "kraft",
    "la victoria",
    "land o lakes",
    "lea and perrins",
    "lipton",
    "mae ploy",
    "mazola",
    "mccormick",
    "morton",
    "nestle",
    "old el paso",
    "oreo",
    "ortega",
    "oscar mayer",
    "pace",
    "pepperidge farm",
    "philadelphia",
    "pillsbury",
    "pompeian",
    "prego",
    "progresso",
    "ragu",
    "redhot",
    "red gold",
    "ritz",
    "sargento",
    "simply organic",
    "smart balance",
    "soy vay",
    "spice islands",
    "stonefire",
    "swanson",
    "taco bell",
    "tapatio",
    "thai kitchen",
    "uncle bens",
    "delallo",
    "dreamfield",
    "ronzoni",
    "wish bone",
    "yoplait",
]

# Product-line words that ride along with brands.
_PRODUCT_LINES = [
    "artisan blends",
    "classico",
    "classic",
    "crescent recipe creations",
    "family size",
    "cup size",
    "farmhouse originals",
    "fiesta sides",
    "home originals",
    "homestyle",
    "niblets",
    "old world",
    "originals",
    "original",
    "premium",
    "ready rice",
    "real",
    "recipe secrets",
    "robusto",
    "steamers",
    "thick and chunky",
    "thick n chunky",
    "traditional cut",
    "traditional",
    "veri veri",
    "vineyard",
    "collection",
    "with a touch of",
    "with a hint of",
]

_DIET = [
    "all natural",
    "sweetened",
    "unsweetened",
    "unflavored",
    "fat reduced",
    "low moisture",
    "no salt",
    "sodium reduced",
    "cage free",
    "calorie free",
    "cholesterol free",
    "diet",
    "extra lean",
    "fat free",
    "fat skimmed",
    "free range",
    "gluten free",
    "grass fed",
    "lean",
    "less fat",
    "less sodium",
    "light",
    "lite",
    "low calorie",
    "low fat",
    "low salt",
    "low sodium",
    "low sugar",
    "natural",
    "no calorie",
    "no salt added",
    "no sugar added",
    "non fat",
    "nonfat",
    "nondairy",
    "organic",
    "part skim",
    "reduced calorie",
    "reduced fat",
    "reduced sodium",
    "reduced sugar",
    "salt free",
    "salted",
    "skim",
    "sodium free",
    "sugar free",
    "unsalted",
    "vegan",
    "vegetarian",
]

_PREPARATION = [
    "baby",
    "beaten",
    "bone in",
    "boneless",
    "canned",
    "center cut",
    "chilled",
    "chopped",
    "cleaned",
    "coarse",
    "coarsely",
    "cold",
    "cooked",
    "crumbled",
    "crushed",
    "cubed",
    "cut",
    "deveined",
    "diced",
    "dried",
    "drained",
    "dry",
    "converted",
    "extra firm",
    "extra large",
    "extra virgin",
    "finely",
    "firm",
    "firmly",
    "flaked",
    "flavor",
    "flavored",
    "fresh",
    "freshly",
    "frozen",
    "fully",
    "granulated",
    "grated",
    "ground",
    "halved",
    "halves",
    "jumbo",
    "large",
    "lightly",
    "mashed",
    "medium",
    "melted",
    "mini",
    "minced",
    "packed",
    "peeled",
    "petite",
    "pitted",
    "plain",
    "precooked",
    "prepared",
    "pure",
    "quartered",
    "deep fried",
    "french fried",
    "fried",
    "quick cooking",
    "raw",
    "refrigerated",
    "regular",
    "rinsed",
    "roasted",
    "roughly",
    "seeded",
    "shelled",
    "shredded",
    "sifted",
    "skin on",
    "skinless",
    "sliced",
    "small",
    "softened",
    "thawed",
    "thick",
    "thin",
    "thinly",
    "toasted",
    "trimmed",
    "unbleached",
    "uncooked",
    "virgin",
    "whipped",
    "whole",
]

# Phrases that would lose their meaning if a word inside them were removed.
_PROTECTED = [
    r"half and half",
    r"light corn syrup",
    r"light cream(?! cheese)",
    r"light rum",
    r"light soy sauce",
    r"sun dried",
    r"dried shrimp",
    r"whole wheat",
    r"whole grain",
    r"baby back",
    r"frozen yogurt",
    r"whipped cream",
    r"heavy cream",
    r"baby corn",
    r"light (?:red )?kidney",
    r"ground round",
    r"dried beef",
    r"raw sugar",
    r"fried rice",
]

# "<cuisine or place> style Y" -> "Y".
_STYLE = re.compile(
    r"\b(?:adobo|burger|cajun|chunky|country|creole|european|french|greek|"
    r"hong kong|italian|japanese|mexican|new york|old world|ranch|shanghai) style\b"
)

# Counting words that name a part of the ingredient: "garlic cloves" -> "garlic".
_PARTS = re.compile(
    r"\b(?:cloves?|florets?|sprigs?|stalks?|wedges?|slices?|chunks?|pieces?|"
    r"strips|spears?|segments?|cubes?|granules?|kernels?|fillets?|links?)\b"
)
_HERB_LEAVES = re.compile(
    r"\b(basil|cilantro|coriander|dill|mint|oregano|parsley|rosemary|sage|"
    r"spinach|tarragon|thyme) lea(?:f|ves)\b"
)

# Strings that name two ingredients, after canonicalization.
_SPLITS = {
    "salt and black pepper": ["salt", "black pepper"],
    "salt and pepper": ["salt", "black pepper"],
    "pea and carrot": ["pea", "carrot"],
    "pepper and onion": ["pepper", "onion"],
    "milk and cream": ["milk", "cream"],
    "tomato and green chili": ["tomato", "green chili"],
    "olive oil and garlic sauce": ["olive oil", "garlic sauce"],
}

# Words ending in "s" that are not plurals, or whose singular would mislead.
_NOT_PLURAL = {
    "aminos",
    "bitters",
    "brussels",
    "couscous",
    "gras",
    "grits",
    "haricots",
    "herbes",
    "hummus",
    "jus",
    "molasses",
    "ras",
    "schnapps",
    "swiss",
    "verts",
}
_IES_TO_IE = {"brownies", "cookies", "pies", "veggies", "calories", "smoothies"}
_IRREGULAR = {
    "chilies": "chili",
    "chillies": "chili",
    "halves": "half",
    "leaves": "leaf",
    "loaves": "loaf",
}


# Every dried or fresh Italian pasta shape is "pasta". Filled pasta (ravioli,
# tortellini), gnocchi, vermicelli (often rice or Indian) and noodles stay apart.
_PASTA_SHAPES = (
    "acini di pepe|alphabet|angel hair|bigoli|bow tie|bucatini|campanelle|"
    "cannelloni|capellini|cavatappi|cavatelli|conchiglie|corkscrew|ditali|ditalini|"
    "elbow|elbow macaroni|farfalle|fettuccine|fettuccini|fideo|fideos|fregola|fusilli|"
    "gemelli|lasagna|lasagne|linguine|macaroni|manicotti|mostaccioli|orecchiette|"
    "orzo|paccheri|pappardelle|pastina|penn|penne|perciatelli|rigatoni|rotel|rotelle|"
    "rotini|shell|spaghetti|spaghettini|spiral|strozzapreti|tagliatelle|tubetti|"
    "tubettini|twist|wagon wheel|ziti"
)
_PASTA = re.compile(
    r"(?:(?:whole wheat|whole grain|multi grain|brown rice|egg|tri color|ridged|"
    r"oven ready|small|short|long|soup|golden veggie|plus) )*"
    rf"(?:(?:{_PASTA_SHAPES}) )*(?:pasta|{_PASTA_SHAPES})"
    rf"(?: (?:pasta|noodle|sheet|shape|rigate|small|{_PASTA_SHAPES}))*"
)
_YOGURT_KIND = re.compile(r"\b(?:greek|soy|coconut|goat|sheep)\b")


def _phrase_pattern(phrases: list[str]) -> re.Pattern[str]:
    alternatives = sorted(phrases, key=len, reverse=True)
    return re.compile(r"\b(?:" + "|".join(map(re.escape, alternatives)) + r")\b")


_BRAND_RE = _phrase_pattern(_BRANDS + _PRODUCT_LINES)
_MODIFIER_RE = _phrase_pattern(_DIET + _PREPARATION)
_PROTECTED_RE = re.compile(r"\b(?:" + "|".join(_PROTECTED) + r")\b")
_SPELLING_RE = re.compile(r"\b(?:" + "|".join(map(re.escape, _SPELLING)) + r")\b")
_REWRITES_RE = [(re.compile(p), r) for p, r in _REWRITES]


def singularize(word: str) -> str:
    """Return the singular of an English plural noun, or the word unchanged."""
    if len(word) <= 3 or word in _NOT_PLURAL or word.endswith(("ss", "us", "is")):
        return word
    if word in _IRREGULAR:
        return _IRREGULAR[word]
    if word.endswith("ies"):
        return word[:-1] if word in _IES_TO_IE else word[:-3] + "y"
    if word.endswith(("oes", "sses", "ches", "shes", "xes")):
        return word[:-2]
    if word.endswith("s"):
        return word[:-1]
    return word


def _squash(text: str) -> str:
    return " ".join(text.split())


def _reduce(text: str) -> str:
    text = _SPELLING_RE.sub(lambda m: _SPELLING[m.group()], text)
    for pattern, replacement in _REWRITES_RE:
        text = pattern.sub(replacement, text)
    text = _STYLE.sub(" ", text)
    text = _BRAND_RE.sub(" ", _squash(text))
    text = _PROTECTED_RE.sub(lambda m: m.group().replace(" ", "_"), _squash(text))
    # Removing one modifier can expose another ("low fat low sodium").
    while True:
        reduced = _squash(_MODIFIER_RE.sub(" ", text))
        if reduced == text:
            break
        text = reduced
    text = _HERB_LEAVES.sub(r"\1", text)
    text = _squash(_PARTS.sub(" ", text))
    words = [w if "_" in w else singularize(w) for w in text.split()]
    text = " ".join(words).replace("_", " ")
    return "pasta" if _PASTA.fullmatch(text) else _plain_yogurt(text)


def _plain_yogurt(text: str) -> str:
    """Flavored yogurt is yogurt; keep only the kinds that differ (greek, soy...)."""
    if not text.endswith("yogurt") or text.endswith("frozen yogurt"):
        return text
    kind = _YOGURT_KIND.search(text)
    return f"{kind.group()} yogurt" if kind else "yogurt"


def canonical_ingredient(text: str) -> list[str]:
    """Reduce one normalized ingredient string to its base ingredient(s).

    Returns one name, two for the few strings that name two ingredients, and the
    input unchanged if reducing it would leave nothing.
    """
    result = ""
    for alternative in text.split(" or "):
        # Repeat until stable: one pass can expose a word the next pass removes.
        result, previous = _reduce(alternative), alternative
        while result and result != previous:
            result, previous = _reduce(result), result
        if result:
            break
    if not result:
        return [text] if text else []
    return _SPLITS.get(result, [result])
