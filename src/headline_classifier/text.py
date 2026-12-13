"""Text normalisation shared by training and prediction."""

from __future__ import annotations

import re
import unicodedata

# Two or more word characters, same idea as scikit-learn's default pattern.
# \w covers Urdu letters too.
TOKEN_RE = re.compile(r"\b\w\w+\b")

# Arabic-script letters that have Urdu twins and get typed either way.
_URDU_FOLD = str.maketrans({
    "ي": "ی",  # Arabic yeh -> Farsi yeh
    "ى": "ی",  # alef maksura -> Farsi yeh
    "ك": "ک",  # Arabic kaf -> keheh
    "ه": "ہ",  # heh -> heh goal
    "ۀ": "ہ",
    "ة": "ۃ",
})
# harakat and other combining marks that some sites add and others don't
_MARKS = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭ]")
# AG News comes from RSS feeds with HTML entities and "(Reuters)" style tags
_ENTITY = re.compile(r"&(?:#\d+|\w+);|#\d+;")
_SOURCE_TAG = re.compile(r"\((?:AP|AFP|Reuters|SPACE\.com|Canadian Press|NewsFactor|Ziff Davis|PC World|TechWeb|washingtonpost\.com)\)", re.I)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = _ENTITY.sub(" ", text)
    text = _SOURCE_TAG.sub(" ", text)
    text = text.translate(_URDU_FOLD)
    text = _MARKS.sub("", text)
    return text.lower()


def tokens(text: str) -> list[str]:
    return TOKEN_RE.findall(normalize(text))


def is_urdu_script(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return False
    arabic = sum(1 for c in letters if "؀" <= c <= "ۿ" or "ݐ" <= c <= "ݿ")
    return arabic / len(letters) > 0.5
