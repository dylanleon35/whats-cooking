"""Clean ingredient strings.

Cleaning has two stages:

1. `normalize_ingredient` fixes the text: the raw strings mix case, accents,
   trademark symbols, package sizes, percentages and preparation notes
   ("cream cheese, soften"); it returns lowercase ASCII words.
2. `whats_cooking.canonical` reduces that to the base ingredient, dropping
   brands, diet labels, preparation and plurals ("Red Gold® diced tomatoes"
   -> "tomato").

Run as a script to write cleaned copies of the competition data:

    uv run python -m whats_cooking.clean
"""

import re
import unicodedata
from pathlib import Path

import pandas as pd

from whats_cooking.canonical import canonical_ingredient

# Applied before Unicode normalization. "™" must go first: NFKD expands it to "TM".
_CHAR_FIXES = {
    "â€™": "'",  # UTF-8 right quote mis-decoded as cp1252
    "’": "'",
    "‘": "'",
    "®": "",
    "™": "",
}

_PARENTHETICAL = re.compile(r"\([^)]*\)")
_PERCENT = re.compile(r"\d+(?:\.\d+)?\s*%")

# Amounts with a unit: "14.5 oz.", "8 ounc", "1 inch", "2 1/2 to 3 lb."
_NUMBER = r"\d+(?:[ ./]+\d+)*"
_QUANTITY = re.compile(
    rf"\b{_NUMBER}(?:\s*(?:to|-)\s*{_NUMBER})?\s*"
    r"(?:oz|ounc\w*|ounce\w*|lbs?|pounds?|inch\w*|g|kg|ml)\b\.?"
)

# Text after a comma is dropped when it is a preparation note. Prefixes match
# both full and pre-stemmed forms in the data ("drained"/"drain", "rinse"/"rins").
_PREP_NOTE = re.compile(
    r"\b(?:undrain|drain|chop|slic|soft|uncook|cook|peel|devein|thaw|crush|"
    r"rins|scrub|crumbl|cut|squeez|toast|split|dic|minc|shred|grat|halv|"
    r"quarter|trim|thick|beat|melt|serving|crisp)"
)

_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def _strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _drop_prep_note(text: str) -> str:
    head, sep, tail = text.partition(",")
    if not sep:
        return text
    if head.strip() and (not tail.strip() or _PREP_NOTE.search(tail)):
        return head
    # The comma is part of the name ("boneless, skinless chicken breast").
    return f"{head} {tail}"


def normalize_ingredient(raw: str) -> str:
    """Return one ingredient string as lowercase ASCII words ("" if nothing is left)."""
    text = raw
    for bad, good in _CHAR_FIXES.items():
        text = text.replace(bad, good)
    text = _strip_accents(text).lower()
    text = _PARENTHETICAL.sub(" ", text)
    text = _PERCENT.sub(" ", text)
    text = _QUANTITY.sub(" ", text)
    text = _drop_prep_note(text)
    text = text.replace("'", "").replace("&", " and ")
    return _NON_ALNUM.sub(" ", text).strip()


def clean_ingredient(raw: str) -> list[str]:
    """Return the base ingredient(s) one raw ingredient string names."""
    return canonical_ingredient(normalize_ingredient(raw))


def clean_recipe(ingredients: list[str]) -> list[str]:
    """Clean every ingredient, dropping empty results and duplicates (first one wins)."""
    cleaned = (c for i in ingredients for c in clean_ingredient(i))
    return list(dict.fromkeys(c for c in cleaned if c))


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of a train/test frame with its `ingredients` column cleaned."""
    out = df.copy()
    out["ingredients"] = out["ingredients"].map(clean_recipe)
    return out


def main(data_dir: Path = Path("data")) -> None:
    out_dir = data_dir / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in ("train", "test"):
        raw = pd.read_json(data_dir / f"{name}.json")
        cleaned = clean_dataframe(raw)
        cleaned.to_json(out_dir / f"{name}.json", orient="records", indent=1)

        def vocab(frame: pd.DataFrame) -> set[str]:
            return {i for recipe in frame["ingredients"] for i in recipe}

        print(
            f"{name}: {len(raw)} recipes, "
            f"{len(vocab(raw))} -> {len(vocab(cleaned))} distinct ingredients, "
            f"written to {out_dir / f'{name}.json'}"
        )


if __name__ == "__main__":
    main()
