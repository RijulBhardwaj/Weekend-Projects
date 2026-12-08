"""Scam Shield: SMS spam classifier (TF-IDF + logistic regression) with explanations.

Pure module, no Streamlit imports. Data: UCI SMS Spam Collection (``Spam_Detection/sms_spam.csv``).
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split

from weekend_apps import scam_signals as sig

DATA_PATH = Path(__file__).resolve().parent.parent / "Spam_Detection" / "sms_spam.csv"
MODERN_PATH = Path(__file__).resolve().parent / "data" / "modern_scams_eval.csv"
FROZEN_PATH = Path(__file__).resolve().parent / "data" / "frozen_eval.csv"   # never tune on this file
RANDOM_STATE = 42
TEST_SIZE = 0.2


# --------------------------------------------------------------------------- data
def load_data(path: Path | str = DATA_PATH) -> pd.DataFrame:
    """Return the dataset with columns ``label`` (0 ham / 1 spam) and ``text``."""
    df = pd.read_csv(path)
    df = df.dropna(subset=["text", "label"])
    df["label"] = df["label"].astype(int)
    df["text"] = df["text"].astype(str)
    return df.reset_index(drop=True)


# ------------------------------------------------------------------------- model
class SpamModel:
    """Word (1-2 gram) + character n-gram TF-IDF features into a logistic regression."""

    def __init__(self, C: float = 20.0):
        self.word = TfidfVectorizer(ngram_range=(1, 2), lowercase=True, sublinear_tf=True, min_df=1)
        self.char = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(2, 5), lowercase=True, sublinear_tf=True, min_df=2
        )
        self.clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced")

    def _features(self, texts, fit: bool = False):
        if fit:
            w, c = self.word.fit_transform(texts), self.char.fit_transform(texts)
        else:
            w, c = self.word.transform(texts), self.char.transform(texts)
        return hstack([w, c]).tocsr()

    def fit(self, texts, y) -> SpamModel:
        self.clf.fit(self._features(list(texts), fit=True), np.asarray(y))
        return self

    def predict_proba(self, texts) -> np.ndarray:
        """Probability of spam for each text."""
        return self.clf.predict_proba(self._features(list(texts)))[:, 1]

    def explain(self, text: str, top_k: int = 8) -> list[tuple[str, float]]:
        """Top word/bigram features by contribution (coef * tf-idf) to the spam logit.

        Positive pushes toward spam, negative toward ham. Character n-grams also feed the
        model but are not listed because they are not readable.
        """
        w = self.word.transform([text])
        n_word = len(self.word.vocabulary_)
        coefs = self.clf.coef_[0][:n_word]
        names = self.word.get_feature_names_out()
        idx = w.indices
        contrib = w.data * coefs[idx]
        order = np.argsort(-np.abs(contrib))[:top_k]
        return [(str(names[idx[i]]), float(contrib[i])) for i in order]


@dataclass
class Trained:
    model: SpamModel
    n_train: int
    n_test: int
    y_test: np.ndarray
    p_test: np.ndarray
    test_texts: list


def train(df: pd.DataFrame | None = None) -> Trained:
    """Train on a stratified 80% split; keep the 20% held-out split for honest metrics."""
    df = load_data() if df is None else df
    Xtr, Xte, ytr, yte = train_test_split(
        df["text"], df["label"], test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=df["label"]
    )
    model = SpamModel().fit(Xtr, ytr)
    return Trained(model, len(Xtr), len(Xte), yte.to_numpy(), model.predict_proba(Xte), list(Xte))


def metrics_at(y_true, p, threshold: float = 0.5) -> dict:
    """Held-out metrics for spam (positive class) at a decision threshold."""
    pred = (np.asarray(p) >= threshold).astype(int)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, pred, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "accuracy": float(accuracy_score(y_true, pred)),
        "confusion": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def pr_curve(y_true, p) -> dict:
    prec, rec, thr = precision_recall_curve(y_true, p)
    return {
        "precision": prec,
        "recall": rec,
        "thresholds": thr,
        "average_precision": float(average_precision_score(y_true, p)),
    }


# ------------------------------------------------------------------- rule signals
URL_RE = re.compile(r"(?:https?://|www\.)\S+|\b[\w-]+\.(?:com|net|org|co\.uk|info|biz|ly|tk|xyz)\b\S*", re.I)
PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d[\d \-]{7,}\d)(?!\d)")
MONEY_RE = re.compile(
    r"[£$€₹]\s?\d[\d,]*(?:\.\d+)?|\b(?:rs\.?|inr)\s?\d[\d,]*(?:\.\d+)?|\b\d[\d,]*(?:\.\d+)?\s?(?:pounds|gbp|usd|dollars|rupees|p\b)",
    re.I,
)
PRIZE_WORDS = (
    "win",
    "won",
    "winner",
    "prize",
    "free",
    "claim",
    "cash",
    "congratulations",
    "reward",
    "bonus",
    "guaranteed",
)
URGENT_WORDS = (
    "urgent",
    "immediately",
    "now",
    "today",
    "expires",
    "expire",
    "last chance",
    "asap",
    "hurry",
    "final",
    "act now",
)


def _find_words(text: str, words) -> list[str]:
    low = text.lower()
    return [w for w in words if re.search(rf"\b{re.escape(w)}\b", low)]


def red_flags(text: str) -> list[dict]:
    """Simple, explainable rule signals. Independent of the model."""
    flags = []
    urls = URL_RE.findall(text)
    if urls:
        flags.append({"signal": "Link", "detail": ", ".join(u.strip(".,)") for u in urls)})
    phones = [p.strip() for p in PHONE_RE.findall(text)]
    if phones:
        flags.append({"signal": "Phone number", "detail": ", ".join(phones)})
    money = [m.strip() for m in MONEY_RE.findall(text)]
    if money:
        flags.append({"signal": "Money amount", "detail": ", ".join(money)})
    prize = _find_words(text, PRIZE_WORDS)
    if prize:
        flags.append({"signal": "Prize / free-offer wording", "detail": ", ".join(prize)})
    urgent = _find_words(text, URGENT_WORDS)
    if urgent:
        flags.append({"signal": "Urgency wording", "detail": ", ".join(urgent)})
    return flags


# ------------------------------------------------------------------- highlighting
def highlight_html(text: str, contributions: list[tuple[str, float]]) -> str:
    """HTML of ``text`` with explained tokens marked (red = spam-ward, green = ham-ward)."""
    spans = []  # (start, end, positive)
    for feat, c in sorted(contributions, key=lambda t: -len(t[0])):
        pat = r"\b" + r"\W+".join(re.escape(p) for p in feat.split()) + r"\b"
        for m in re.finditer(pat, text, flags=re.I):
            if not any(m.start() < e and s < m.end() for s, e, _ in spans):
                spans.append((m.start(), m.end(), c > 0))
    spans.sort()
    out, pos = [], 0
    for s, e, positive in spans:
        out.append(html.escape(text[pos:s]))
        color = "#fecaca" if positive else "#bbf7d0"
        out.append(
            f'<mark style="background:{color};padding:0 2px;border-radius:3px">{html.escape(text[s:e])}</mark>'
        )
        pos = e
    out.append(html.escape(text[pos:]))
    return "".join(out)


def verdict(prob: float, threshold: float = 0.5) -> str:
    return "SPAM" if prob >= threshold else "LEGIT"


def score_dataframe(
    model: SpamModel, df: pd.DataFrame, text_col: str, threshold: float = 0.5, sender_col: str | None = None
) -> pd.DataFrame:
    """Add ``spam_probability`` (model + rules), its parts, and ``verdict`` columns to a copy of ``df``."""
    out = df.copy()
    texts = out[text_col].fillna("").astype(str)
    p_model = model.predict_proba(texts)
    senders = out[sender_col].fillna("").astype(str).tolist() if sender_col else [None] * len(texts)
    rules = [sig.rule_score(t, snd) for t, snd in zip(texts, senders, strict=True)]
    out["model_probability"] = np.round(p_model, 4)
    out["rule_score"] = [r.score for r in rules]
    out["signals"] = ["; ".join(s.name for s in r.signals) for r in rules]
    out["spam_probability"] = np.round(sig.combined_probability(p_model, texts, senders), 4)
    out["verdict"] = np.where(out["spam_probability"] >= threshold, "SPAM", "LEGIT")
    return out


def load_modern(path: Path | str = MODERN_PATH) -> pd.DataFrame:
    """Hand-written set of modern (India-focused, English/Hinglish/Hindi) scams and legit notices."""
    df = pd.read_csv(path)
    return df.dropna().reset_index(drop=True)


def load_frozen(path: Path | str = FROZEN_PATH) -> pd.DataFrame:
    """Frozen held-out set (genuine bank / OTP / delivery / telecom notices with sender ids, plus new scams)."""
    return pd.read_csv(path).fillna({"sender": ""})


def modern_comparison(model: SpamModel, df: pd.DataFrame | None = None, threshold: float = 0.5,
                      use_sender: bool = True) -> dict:
    """Metrics of model-only vs rules-only vs combined on a labelled set (default: the modern tuning set).

    If ``df`` has a ``sender`` column and ``use_sender`` is true, senders feed the genuine-notice check.
    """
    df = load_modern() if df is None else df
    texts = df["text"].tolist()
    senders = df["sender"].tolist() if use_sender and "sender" in df.columns else None
    p_model = model.predict_proba(texts)
    p_rules = np.array([sig.rule_score(t, snd).score for t, snd in zip(texts, senders or [None] * len(texts), strict=True)])
    p_comb = np.array(sig.combined_probability(p_model, texts, senders))
    return {name: metrics_at(df["label"].to_numpy(), p, threshold)
            for name, p in (("model", p_model), ("rules", p_rules), ("combined", p_comb))} | {"n": len(df)}
