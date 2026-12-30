"""Keyword retrieval: BM25 ranking with light stemming and business synonyms.

Pure Python and dependency-free, so it runs anywhere (including a phone).

- Stemming folds simple English endings so "roofs", "roofing" and "roof"
  match, and "costs" matches "cost".
- Synonyms widen the *question* with common small-business equivalents
  ("guarantee" also searches "warranty"). Synonym matches count for less
  than the customer's own words.
- BM25 weights rare words above common ones, so a word that appears in
  every document barely moves the ranking.
"""

import math
import re
from collections import Counter
from collections.abc import Iterable, Sequence

STOPWORDS = frozenset("""
a about an and any are as at be been but by can could did do does for from
get had has have how i if in into is it its just me my of on or our please
so some than that the their them then there these they this those to too us
was we were what when where which who whom why will with would you your
""".split())

# Groups of interchangeable terms. Written as plain words; stemmed on load.
SYNONYM_GROUPS = (
    ("price", "cost", "costs", "quote", "estimate", "rate", "charge", "fee",
     "much", "pricing"),
    ("warranty", "guarantee", "guaranteed", "coverage"),
    ("financing", "finance", "payment", "pay", "monthly", "installment", "credit"),
    ("leak", "leaking", "drip", "dripping", "water"),
    ("emergency", "urgent", "asap", "tonight", "immediately"),
    ("hours", "open", "closed", "weekday", "weekend", "saturday", "sunday",
     "monday", "friday"),
    ("serve", "service area", "area", "near", "location", "county"),
    ("repair", "fix", "mend", "patch"),
    ("install", "installation", "new"),
    ("inspect", "inspection", "assessment", "check"),
    ("schedule", "book", "appointment", "visit", "come"),
    ("damage", "hail", "storm", "wind"),
    ("call", "phone", "contact", "reach"),
    ("roof", "roofing"),
    ("shingle", "asphalt"),
)

SYNONYM_WEIGHT = 0.4


def stem(word: str) -> str:
    """Fold common English endings. Deliberately conservative."""
    if len(word) <= 3 or not word.isalpha():
        return word
    # Longest endings first, so "installations" and "install" agree.
    for suffix, replacement in (
        ("ations", "e"), ("ation", "e"), ("ions", ""), ("ion", ""),
        ("ies", "y"), ("ing", ""), ("ed", ""), ("es", ""), ("s", ""),
        ("ly", ""),
    ):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            word = word[: -len(suffix)] + replacement
            break
    # "installe" -> "install"; "dripp" -> "drip".
    if word.endswith("e") and len(word) > 4 and word[-2] not in "aeiou":
        word = word[:-1]
    if len(word) > 4 and word[-1] == word[-2] and word[-1] not in "lsz":
        word = word[:-1]
    return word


def tokens(text: str) -> list[str]:
    """Lower-case words with stopwords removed, then stemmed."""
    return [
        stem(word)
        for word in re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.casefold())
        if word not in STOPWORDS
    ]


def _build_synonyms() -> dict[str, set[str]]:
    table: dict[str, set[str]] = {}
    for group in SYNONYM_GROUPS:
        stems = {t for phrase in group for t in tokens(phrase)}
        for term in stems:
            table.setdefault(term, set()).update(stems - {term})
    return table


SYNONYMS = _build_synonyms()


def expand(query: str) -> dict[str, float]:
    """Query terms with weights: the question's own words count fully."""
    weights: dict[str, float] = {}
    own = tokens(query)
    for term in own:
        weights[term] = 1.0
    for term in own:
        for synonym in SYNONYMS.get(term, ()):
            weights.setdefault(synonym, SYNONYM_WEIGHT)
    return weights


def bm25(
    query: str,
    documents: Sequence[str],
    k1: float = 1.2,
    b: float = 0.75,
) -> list[float]:
    """BM25 score of each document for the query (0 = no match)."""
    terms = expand(query)
    if not terms or not documents:
        return [0.0] * len(documents)

    bags = [Counter(tokens(text)) for text in documents]
    lengths = [sum(bag.values()) for bag in bags]
    average = (sum(lengths) / len(lengths)) or 1.0
    count = len(bags)

    scores = []
    for bag, length in zip(bags, lengths):
        score = 0.0
        for term, weight in terms.items():
            frequency = bag.get(term, 0)
            if not frequency:
                continue
            containing = sum(1 for other in bags if term in other)
            idf = math.log(1 + (count - containing + 0.5) / (containing + 0.5))
            score += weight * idf * (
                frequency * (k1 + 1)
                / (frequency + k1 * (1 - b + b * length / average))
            )
        scores.append(score)
    return scores


def fuse(rankings: Iterable[Sequence[str]], k: int = 60) -> list[str]:
    """Reciprocal rank fusion: merge several ranked id lists into one."""
    totals: dict[str, float] = {}
    for ranking in rankings:
        for position, item in enumerate(ranking):
            totals[item] = totals.get(item, 0.0) + 1.0 / (k + position + 1)
    return sorted(totals, key=lambda item: (-totals[item], item))
