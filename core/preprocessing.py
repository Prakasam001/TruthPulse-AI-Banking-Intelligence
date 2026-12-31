"""NLP preprocessing, tokenization, negation-preserving stopword handling, and N-gram utilities."""

from __future__ import annotations

import re
from typing import List, Set

from core.text_normalizer import normalize_text

# Meaningful words that MUST be preserved (never stripped as stopwords)
PRESERVED_WORDS: Set[str] = {
    "not",
    "no",
    "nor",
    "never",
    "neither",
    "none",
    "nothing",
    "nowhere",
    "hardly",
    "barely",
    "scarcely",
    "without",
    "failed",
    "fail",
    "unable",
    "cannot",
    "but",
    "however",
    "although",
    "though",
    "yet",
    "still",
    "despite",
    "except",
    "only",
    "against",
    "too",
    "very",
}

# Fallback English stopwords if NLTK corpus is unavailable offline
_FALLBACK_STOPWORDS: Set[str] = {
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your",
    "yours", "yourself", "yourselves", "he", "him", "his", "himself", "she",
    "her", "hers", "herself", "it", "its", "itself", "they", "them", "their",
    "theirs", "themselves", "what", "which", "who", "whom", "this", "that",
    "these", "those", "am", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "having", "do", "does", "did", "doing", "a", "an",
    "the", "and", "if", "or", "because", "as", "until", "while", "of", "at",
    "by", "for", "with", "about", "between", "into", "through", "during",
    "before", "after", "above", "below", "to", "from", "up", "down", "in",
    "out", "on", "off", "over", "under", "again", "further", "then", "once",
    "here", "there", "when", "where", "why", "how", "all", "any", "both",
    "each", "few", "more", "most", "other", "some", "such", "own", "same",
    "so", "than", "s", "t", "can", "will", "just", "now", "d", "ll", "m",
    "o", "re", "ve", "y",
}


def get_stopwords() -> Set[str]:
    """Return English stopwords excluding negation and banking-critical terms."""
    try:
        from nltk.corpus import stopwords
        sw = set(stopwords.words("english"))
    except Exception:
        sw = set(_FALLBACK_STOPWORDS)
    return sw - PRESERVED_WORDS


def tokenize(text: str) -> List[str]:
    """Tokenize normalized text using NLTK word_tokenize with regex fallback."""
    if not text:
        return []
    try:
        from nltk.tokenize import word_tokenize
        tokens = word_tokenize(text)
    except Exception:
        tokens = re.findall(r"[a-z0-9_\[\]]+", text)
    return [t for t in tokens if len(t) > 1 or t.isdigit()]


def preprocess_text(text: str, remove_stopwords: bool = True, redact: bool = True) -> str:
    """Full NLP preprocessing pipeline returning space-joined clean tokens."""
    normalized = normalize_text(text, redact=redact)
    if not normalized:
        return ""

    tokens = tokenize(normalized)
    if remove_stopwords:
        sw = get_stopwords()
        tokens = [tok for tok in tokens if tok not in sw]

    return " ".join(tokens)


def extract_ngrams(tokens: List[str], n: int = 2) -> List[str]:
    """Extract n-grams from a token list."""
    if n <= 1 or len(tokens) < n:
        return list(tokens) if n == 1 else []
    return [" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
