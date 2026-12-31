"""Text normalization and PII redaction utilities for TruthPulse.

Protects against accidental exposure of account numbers, card numbers,
phone numbers, email addresses, and transaction identifiers before storage
and analysis.
"""

from __future__ import annotations

import re
from typing import Dict, Tuple

# PII redaction patterns (order matters: more specific patterns first)
EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
CARD_PATTERN = re.compile(r"\b(?:\d[ -]*?){13,19}\b")
TXN_ID_PATTERN = re.compile(
    r"\b(?:TXN|UTR|REF|UPI|IMPS|NEFT|RTGS|ORD|TRN)[-_#:\s]?[A-Z0-9]{6,22}\b",
    re.IGNORECASE,
)
PHONE_PATTERN = re.compile(r"(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3,5}\)?[-.\s]?)?\d{3,5}[-.\s]?\d{4}\b")
ACCOUNT_PATTERN = re.compile(
    r"\b(?:a/c|acct|account|acc)\s*(?:no\.?|number|#|:)?\s*[:#-]?\s*\d{6,18}\b",
    re.IGNORECASE,
)
LONG_DIGIT_PATTERN = re.compile(r"\b\d{9,18}\b")

# Negation-preserving contraction expansions
CONTRACTIONS: Dict[str, str] = {
    "can't": "cannot",
    "won't": "will not",
    "don't": "do not",
    "doesn't": "does not",
    "didn't": "did not",
    "isn't": "is not",
    "aren't": "are not",
    "wasn't": "was not",
    "weren't": "were not",
    "haven't": "have not",
    "hasn't": "has not",
    "hadn't": "had not",
    "wouldn't": "would not",
    "couldn't": "could not",
    "shouldn't": "should not",
    "mustn't": "must not",
    "needn't": "need not",
    "ain't": "is not",
    "it's": "it is",
    "i'm": "i am",
    "i've": "i have",
    "they're": "they are",
    "we're": "we are",
    "you're": "you are",
}

_CONTRACTION_RE = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in CONTRACTIONS) + r")\b",
    re.IGNORECASE,
)


def redact_pii(text: str) -> Tuple[str, Dict[str, int]]:
    """Redact sensitive banking/personal identifiers from review text.

    Returns the redacted text and a dictionary of redaction counts by type.
    """
    if not isinstance(text, str):
        return "", {}

    counts: Dict[str, int] = {}
    cleaned = text

    for label, pattern, token in [
        ("emails", EMAIL_PATTERN, "[REDACTED_EMAIL]"),
        ("account_numbers", ACCOUNT_PATTERN, "[REDACTED_ACCOUNT]"),
        ("transaction_ids", TXN_ID_PATTERN, "[REDACTED_TXN_ID]"),
        ("card_numbers", CARD_PATTERN, "[REDACTED_CARD]"),
        ("phone_numbers", PHONE_PATTERN, "[REDACTED_PHONE]"),
        ("long_numbers", LONG_DIGIT_PATTERN, "[REDACTED_ID]"),
    ]:
        cleaned, n = pattern.subn(token, cleaned)
        if n > 0:
            counts[label] = n

    return cleaned, counts


def expand_contractions(text: str) -> str:
    """Expand English contractions while preserving negations."""
    def _replace(match: re.Match) -> str:
        word = match.group(0).lower()
        return CONTRACTIONS.get(word, word)

    return _CONTRACTION_RE.sub(_replace, text)


def normalize_text(text: str, redact: bool = True) -> str:
    """Normalize review text for downstream NLP processing.

    Steps:
    1. Optional PII redaction.
    2. Lowercasing & contraction expansion (preserving 'not').
    3. Removing URLs and non-informative special characters while keeping
       alphanumeric tokens and redaction markers.
    4. Collapsing extra whitespace.
    """
    if not isinstance(text, str):
        return ""

    cleaned = text.strip()
    if redact:
        cleaned, _ = redact_pii(cleaned)

    # Remove URLs
    cleaned = re.sub(r"https?://\S+|www\.\S+", " ", cleaned)
    cleaned = expand_contractions(cleaned)
    cleaned = cleaned.lower()

    # Keep letters, digits, spaces, and redaction brackets/underscores
    cleaned = re.sub(r"[^a-z0-9\s_\[\]]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned
