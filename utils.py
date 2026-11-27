"""
TruthCheck – Shared Text Preprocessing Utilities
This module keeps text cleaning in one place so both train_model.py (training)
and app.py (live prediction) process news text in the exact same way.
"""

import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Regex patterns compiled once for fast reuse across thousands of articles.
# 1. Leading dateline prefix at the start of an article, e.g. "WASHINGTON (Reuters) - "
LEADING_DATELINE_RE = re.compile(
    r"^\s*[A-Z][A-Z\s/,.-]{0,50}\([A-Za-z.\s]{2,30}\)\s*[-–—:]\s*"
)
# 2. City + agency dateline even when preceded by a headline (title + text),
#    e.g. "Title here WASHINGTON (Reuters) - Article body..."
INLINE_DATELINE_RE = re.compile(
    r"\b[A-Z]{2,}(?:[\s/,.-]+[A-Z]{2,})*\s*\((?:Reuters|AP|AFP|UPI|Bloomberg|CNN|BBC)\)\s*[-–—:]?\s*"
)
# 3. Any standalone "(Reuters)" or agency source tag
AGENCY_TAG_RE = re.compile(
    r"\(\s*(?:reuters|ap|afp|upi|bloomberg)\s*\)|\breuters\b",
    re.IGNORECASE,
)
# 4. URLs (http://, https://, www., and Twitter image links)
URL_RE = re.compile(r"(https?://\S+|www\.\S+|pic\.twitter\.com/\S+)", re.IGNORECASE)
# 5. Non-letter characters (punctuation, digits, special symbols)
NON_ALPHA_RE = re.compile(r"[^a-z\s]")


def clean_text(text):
    """
    Clean raw news headline/article text for TF-IDF feature extraction.

    Steps:
    1. Handle missing or non-string inputs safely.
    2. Remove leading/inline news-agency datelines (e.g., "WASHINGTON (Reuters) - ")
       and "(Reuters)" leakage clues so the classifier does not memorize sources.
    3. Remove URLs.
    4. Convert all text to lowercase.
    5. Remove punctuation, numbers, and symbols (keep only a-z letters and spaces).
    6. Remove common English stopwords using scikit-learn's built-in stopword list.
    """
    if not isinstance(text, str):
        return ""

    # Step 2: Strip source datelines and "(Reuters)" tags before lowercasing
    # because dateline city names are typically uppercase.
    cleaned = LEADING_DATELINE_RE.sub(" ", text)
    cleaned = INLINE_DATELINE_RE.sub(" ", cleaned)
    cleaned = AGENCY_TAG_RE.sub(" ", cleaned)

    # Step 3: Remove website and social media URLs.
    cleaned = URL_RE.sub(" ", cleaned)

    # Step 4: Normalize text to lowercase so "News" and "news" match.
    cleaned = cleaned.lower()

    # Step 5: Remove numbers and punctuation, leaving only lowercase letters and spaces.
    cleaned = NON_ALPHA_RE.sub(" ", cleaned)

    # Step 6: Split into words and drop common stopwords (e.g., "the", "is", "and").
    tokens = [word for word in cleaned.split() if word not in ENGLISH_STOP_WORDS]

    return " ".join(tokens)
