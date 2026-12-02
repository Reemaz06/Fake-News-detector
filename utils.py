"""
TruthCheck / VeriNews AI – Shared Text Preprocessing Utilities
This module keeps text cleaning in one place so data preparation, model training,
and live prediction process news text in the exact same way.
"""

import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# 1. Leading dateline prefix at the start of an article, e.g. "WASHINGTON (Reuters) - "
LEADING_DATELINE_RE = re.compile(
    r"^\s*[A-Z][A-Z\s/,.-]{0,50}\([A-Za-z.\s]{2,30}\)\s*[-–—:]\s*"
)
# 2. City + agency dateline even when preceded by a headline (title + text)
#    Bounded {1,4} avoids regex backtracking on long uppercase headlines.
INLINE_DATELINE_RE = re.compile(
    r"\b(?:[A-Z]{2,15}[\s/,.-]+){1,4}\((?:Reuters|AP|AFP|UPI|Bloomberg|CNN|BBC|PTI|ANI|IANS)\)\s*[-–—:]?\s*"
)
# 3. Standalone wire-agency source tags
AGENCY_TAG_RE = re.compile(
    r"\(\s*(?:reuters|ap|afp|upi|bloomberg|pti|ani|ians)\s*\)|\breuters\b",
    re.IGNORECASE,
)
# 4. Dataset-specific fact-check prefixes & outlet/photo-credit giveaways
LEADING_LABEL_PREFIX_RE = re.compile(
    r"^\s*(?:fact[\s-]*check(?:ed)?|fake\s*alert|fake|false|viral|watch|video)\s*[:\-–—]\s*",
    re.IGNORECASE,
)
BOILERPLATE_GIVEAWAY_RE = re.compile(
    r"(?:"
    r"featured\s+image\s+via\s+[a-z0-9\s/._-]{1,40}|"
    r"photo\s+(?:by|credit|via)\s+[a-z0-9\s/._-]{1,40}|"
    r"image\s+via\s+[a-z0-9\s/._-]{1,40}|"
    r"\bgetty\s+images?\b|"
    r"\b21st\s+century\s+wire\b|\b21wire\b|"
    r"\balt\s+news\b|\bboom\s+live\b|\bboom\s+factcheck\b|"
    r"\bfact[\s-]*check(?:ed|ers?)?\b|"
    r"follow\s+us\s+on\s+(?:twitter|facebook|instagram)|"
    r"\[\s*video\s*\]|\(\s*video\s*\)"
    r")",
    re.IGNORECASE,
)
# 5. Twitter retweet prefixes & @mentions
RETWEET_RE = re.compile(r"^\s*RT\s+@\w+\s*:?\s*", re.IGNORECASE)
MENTION_RE = re.compile(r"@\w+")
# 6. URLs (http://, https://, www., and Twitter image links)
URL_RE = re.compile(r"(https?://\S+|www\.\S+|pic\.twitter\.com/\S+)", re.IGNORECASE)
# 7. Non-letter characters (punctuation, digits, special symbols)
NON_ALPHA_RE = re.compile(r"[^a-z\s]")


def clean_text(text):
    """
    Clean raw news headline/article text for TF-IDF feature extraction.

    Steps:
    1. Handle missing or non-string inputs safely.
    2. Strip leading/inline news-agency datelines, wire tags, fact-check/label prefixes,
       photo/wire boilerplate giveaways, Twitter RT/@mentions, and URLs.
    3. Convert all text to lowercase.
    4. Remove punctuation, numbers, and symbols (keep only a-z letters and spaces).
    5. Remove common English stopwords using scikit-learn's built-in stopword list.
    """
    if not isinstance(text, str):
        return ""

    # Strip datelines and RT/@handles before lowercasing so uppercase city/prefix matching works.
    cleaned = text
    if ":" in cleaned or "-" in cleaned:
        cleaned = LEADING_LABEL_PREFIX_RE.sub(" ", cleaned)
    if "@" in cleaned:
        cleaned = RETWEET_RE.sub(" ", cleaned)
        cleaned = MENTION_RE.sub(" ", cleaned)
    if "(" in cleaned:
        cleaned = LEADING_DATELINE_RE.sub(" ", cleaned)
        cleaned = INLINE_DATELINE_RE.sub(" ", cleaned)
    lowered_probe = cleaned.lower()
    if "reuters" in lowered_probe or "(" in lowered_probe:
        cleaned = AGENCY_TAG_RE.sub(" ", cleaned)
    if any(
        kw in lowered_probe
        for kw in ("image", "photo", "getty", "21st", "21wire", "alt", "boom", "fact", "follow", "video")
    ):
        cleaned = BOILERPLATE_GIVEAWAY_RE.sub(" ", cleaned)
    if "http" in lowered_probe or "www." in lowered_probe or "pic.twitter" in lowered_probe:
        cleaned = URL_RE.sub(" ", cleaned)

    cleaned = cleaned.lower()
    cleaned = NON_ALPHA_RE.sub(" ", cleaned)

    tokens = [word for word in cleaned.split() if word not in ENGLISH_STOP_WORDS]
    return " ".join(tokens)
