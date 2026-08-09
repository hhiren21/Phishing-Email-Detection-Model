"""
features.py
------------
Engineered features that complement TF-IDF text features for phishing
detection: URL characteristics, suspicious keywords, urgency language,
and basic structural signals.
"""

import re
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

URL_PATTERN = re.compile(r"https?://[^\s]+")

SUSPICIOUS_KEYWORDS = [
    "verify", "suspend", "urgent", "immediately", "confirm", "click here",
    "login", "password", "account", "update your", "limited time",
    "act now", "winner", "won", "gift card", "free", "claim", "refund",
    "security alert", "unusual activity", "locked", "expire", "final notice",
    "congratulations", "reward", "cashback", "bank", "credit card",
]

URGENCY_WORDS = [
    "urgent", "immediately", "now", "today", "24 hours", "expire",
    "final notice", "act now", "warning", "alert", "asap",
]

SHORTENERS = ["bit.ly", "tinyurl", "goo.gl", "t.co", "ow.ly", "is.gd"]

SUSPICIOUS_TLDS = [".biz", ".info", ".xyz", ".top", ".click", ".club"]


def _extract_urls(text: str):
    return URL_PATTERN.findall(text)


def _has_ip_url(urls):
    ip_pattern = re.compile(r"https?://\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}")
    return any(ip_pattern.match(u) for u in urls)


def _has_suspicious_tld(urls):
    return any(any(tld in u for tld in SUSPICIOUS_TLDS) for u in urls)


def _has_shortener(urls):
    return any(any(s in u for s in SHORTENERS) for u in urls)


def _looks_like_lookalike_domain(urls):
    """Heuristic: digits substituted for letters (paypa1, amaz0n) or many hyphens."""
    suspicious = 0
    for u in urls:
        domain = re.sub(r"https?://", "", u).split("/")[0]
        if re.search(r"\d", domain.split(".")[0]):
            suspicious += 1
        if domain.count("-") >= 2:
            suspicious += 1
    return suspicious


def extract_row_features(text: str) -> dict:
    text_lower = text.lower()
    urls = _extract_urls(text)

    keyword_hits = sum(1 for kw in SUSPICIOUS_KEYWORDS if kw in text_lower)
    urgency_hits = sum(1 for w in URGENCY_WORDS if w in text_lower)

    return {
        "num_urls": len(urls),
        "has_url": int(len(urls) > 0),
        "has_ip_url": int(_has_ip_url(urls)),
        "has_suspicious_tld": int(_has_suspicious_tld(urls)),
        "has_shortener": int(_has_shortener(urls)),
        "lookalike_domain_score": _looks_like_lookalike_domain(urls),
        "keyword_hits": keyword_hits,
        "urgency_hits": urgency_hits,
        "exclamation_count": text.count("!"),
        "num_capital_words": sum(1 for w in text.split() if w.isupper() and len(w) > 2),
        "text_length": len(text),
        "has_dollar_sign": int("$" in text),
    }


class EmailFeatureExtractor(BaseEstimator, TransformerMixin):
    """Sklearn-compatible transformer: raw text -> engineered numeric feature matrix."""

    FEATURE_NAMES = [
        "num_urls", "has_url", "has_ip_url", "has_suspicious_tld",
        "has_shortener", "lookalike_domain_score", "keyword_hits",
        "urgency_hits", "exclamation_count", "num_capital_words",
        "text_length", "has_dollar_sign",
    ]

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        rows = [extract_row_features(t) for t in X]
        return np.array([[r[f] for f in self.FEATURE_NAMES] for r in rows], dtype=float)

    def get_feature_names_out(self, input_features=None):
        return np.array(self.FEATURE_NAMES)
