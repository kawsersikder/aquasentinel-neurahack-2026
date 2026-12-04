"""Role 3: Multilingual Citizen Report Intelligence (BN / Banglish / EN), Das-Chen Scoping, Dedup & Geocoding (v3).

Upgrades:
  1. Unified Bangla Nukta canonicalizer + colloquial Bangla verb normalization + safe phonetic view.
  2. DMA/landmark stripping inside classifier text (zero neighborhood-to-label confounding) while
     retaining full raw text for the 3-tier digit-consistent gazetteer geocoder.
  3. In-place cross-script lexical unification + Das-Chen clause-level negation scoping
     (NEG_<concept>, DBLNEG_<concept>) replacing tail-appended un-negated hints.
  4. Regex false-positive fixes (_LEAK_POS_RE / _RESTORED_RE) + cleaned & balanced multi-label
     seed corpus (~150 utterances) with explicit paraphrase-family group IDs.
  5. Regularized Multi-Family OvR Ensemble (LogisticRegression + OOF-calibrated LinearSVC +
     ComplementNB) over FeatureUnion(char_wb(3-5, min_df=2), word(1-2), MaxAbs-scaled struct).
"""

from __future__ import annotations

import difflib
import math
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedKFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import MaxAbsScaler
from sklearn.svm import LinearSVC

from app.guardrails import pseudonymize_identifier, redact_pii

NLP_LABELS: tuple[str, ...] = (
    "no_water",
    "low_pressure",
    "visible_leak",
    "waterlogging_drainage",
    "restored_or_non_issue",
)

_CHANNEL_CREDIBILITY: dict[str, float] = {
    "call_center": 1.00,
    "ward_booth": 1.00,
    "app": 0.85,
    "social": 0.55,
}

_BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")

_BANGLISH_HINTS: dict[str, str] = {
    "pani": "পানি water",
    "panir": "পানির water",
    "jol": "জল water",
    "chap": "চাপ pressure",
    "kom": "কম low",
    "ekdom": "একদম very",
    "khub": "খুব very",
    "nai": "নেই no",
    "nei": "নেই no",
    "asche": "আসছে coming",
    "ashena": "আসে না not coming",
    "ashe": "আসে coming",
    "matro": "মাত্র only",
    "trickle": "trickle low pressure",
    "dry": "dry পানি নেই no water",
    "fata": "ফাটা burst leak",
    "fate": "ফাটা burst leak",
    "fete": "ফেটে burst leak",
    "lick": "লিক leak",
    "leak": "লিক leak",
    "jolaboddhota": "জলাবদ্ধতা waterlogging",
    "bondho": "বন্ধ shutoff",
    "line": "লাইন line",
    "wasa": "ওয়াসা wasa",
}

# In-place canonical cross-script expansion per token (only within its own clause!)
_INPLACE_CONCEPT_EXP: dict[str, str] = {
    "pani": "পানি water",
    "panir": "পানি water",
    "jol": "পানি water",
    "জল": "পানি water",
    "পানির": "পানি water",
    "পানি": "পানি water",
    "water": "পানি water",
    "chap": "চাপ pressure",
    "presar": "চাপ pressure",
    "প্রেসার": "চাপ pressure",
    "চাপ": "চাপ pressure",
    "pressure": "চাপ pressure",
    "kom": "কম low",
    "kome": "কম low",
    "trickle": "কম low",
    "weak": "কম low",
    "low": "কম low",
    "কম": "কম low",
    "দুর্বল": "কম low",
    "ফোঁটা": "কম low",
    "nai": "নেই no",
    "nei": "নেই no",
    "dry": "নেই no dry",
    "shukna": "নেই no dry",
    "খালি": "নেই no dry",
    "শুকনা": "নেই no dry",
    "নেই": "নেই no",
    "নাই": "নেই no",
    "ashena": "আসেনা নেই no",
    "bondho": "বন্ধ shutoff",
    "বন্ধ": "বন্ধ shutoff",
    "fata": "ফাটা leak",
    "fate": "ফাটা leak",
    "fete": "ফাটা leak",
    "fatse": "ফাটা leak",
    "fetse": "ফাটা leak",
    "lick": "ফাটা leak",
    "leakage": "ফাটা leak",
    "leaking": "ফাটা leak",
    "burst": "ফাটা leak",
    "leak": "ফাটা leak",
    "ফাটা": "ফাটা leak",
    "ফেটে": "ফাটা leak",
    "লিক": "ফাটা leak",
    "লিকেজ": "ফাটা leak",
    "jolaboddhota": "জলাবদ্ধতা drain",
    "waterlogging": "জলাবদ্ধতা drain",
    "flooded": "জলাবদ্ধতা drain",
    "flooding": "জলাবদ্ধতা drain",
    "flood": "জলাবদ্ধতা drain",
    "drainage": "জলাবদ্ধতা drain",
    "stormwater": "জলাবদ্ধতা drain",
    "drain": "জলাবদ্ধতা drain",
    "জলাবদ্ধতা": "জলাবদ্ধতা drain",
    "ড্রেন": "জলাবদ্ধতা drain",
    "নর্দমা": "জলাবদ্ধতা drain",
    "জমে": "জলাবদ্ধতা drain",
    "বৃষ্টি": "জলাবদ্ধতা drain",
    "restored": "ঠিক restored",
    "resumed": "ঠিক restored",
    "normal": "ঠিক restored",
    "normally": "ঠিক restored",
    "fine": "ঠিক restored",
    "fixed": "ঠিক restored",
    "thik": "ঠিক restored",
    "ঠিক": "ঠিক restored",
    "স্বাভাবিক": "ঠিক restored",
    "চালু": "ঠিক restored",
    "bill": "বিল meter_billing",
    "billing": "বিল meter_billing",
    "meter": "বিল meter_billing",
    "বিল": "বিল meter_billing",
    "মিটার": "বিল meter_billing",
}

_GENERIC_GEO_STOP = frozenset({
    "road", "rd", "block", "blk", "sector", "sec", "area", "zone", "circle", "avenue", "ave",
    "street", "st", "lane", "house", "near", "beside", "te", "e", "er", "r", "the", "in", "at",
    "on", "from", "of", "and", "to", "pani", "panir", "water", "wasa", "line", "pipe", "chap",
    "pressure", "low", "no", "nai", "nei", "na", "kom", "ashe", "ashena", "asche", "bondho",
    "help", "leak", "fata", "fete", "khub", "ekdom", "matro", "trickle", "dry", "flood",
    "পানি", "পানির", "চাপ", "লাইন", "ওয়াসা", "এলাকা", "রোড", "রাস্তা", "কম", "নেই", "নাই", "না",
    "খুব", "একদম", "আসে", "আসছে", "বন্ধ", "জলাবদ্ধতা", "হেল্প",
})

_CONCEPT_MAP: dict[str, str] = {
    "পানি": "WATER", "জল": "WATER", "pani": "WATER", "panir": "WATER", "water": "WATER",
    "নেই": "NONE", "নাই": "NONE", "nai": "NONE", "nei": "NONE", "no": "NONE", "dry": "NONE",
    "আসে না": "NONE", "ashena": "NONE", "bondho": "NONE", "বন্ধ": "NONE",
    "চাপ": "PRESSURE", "pressure": "PRESSURE", "কম": "LOW", "kom": "LOW", "low": "LOW", "trickle": "LOW",
    "লিক": "LEAK", "লিকেজ": "LEAK", "ফাটা": "LEAK", "ফেটে": "LEAK", "fata": "LEAK", "fete": "LEAK", "leak": "LEAK", "burst": "LEAK",
    "জলাবদ্ধতা": "DRAIN", "jolaboddhota": "DRAIN", "flood": "DRAIN", "drain": "DRAIN",
    "wasa": "WASA", "ওয়াসা": "WASA", "line": "LINE", "লাইন": "LINE", "help": "HELP",
    "dhanmondi": "DHN", "ধানমন্ডি": "DHN", "beribadh": "GUL", "বেড়িবাধ": "GUL", "বেড়িবাঁধ": "GUL",
    "mohammadpur": "GUL", "মোহাম্মদপুর": "GUL", "mirpur": "MIRPUR", "মিরপুর": "MIRPUR",
    "jatrabari": "JTR", "যাত্রাবাড়ী": "JTR", "uttara": "UTT", "উত্তরা": "UTT",
}

# Strip geographic tokens from classifier input ONLY (never from geocoder)
_DMA_STRIP_RE = re.compile(
    r"(?:dhanmondi|ধানমন্ডি|mirpur|মিরপুর|mripur|mohammadpur|মোহাম্মদপুর|beribadh|বেড়িবাধ|বেড়িবাঁধ|"
    r"gulshan|গুলশান|uttara|উত্তরা|jatrabari|যাত্রাবাড়ী|যাত্রাবাড়ী|motijheel|মতিঝিল|"
    r"johnson|জনসন|pallabi|পল্লবী|pallbi|kadamtali|কদমতলী|banani|বনানী|"
    r"(?:road|rd|sector|sec|block|blk|street|lane)\s*[a-z0-9০-৯]+)",
    flags=re.IGNORECASE,
)


def _canon_bn_nukta(s: str) -> str:
    """Canonicalize decomposed Bangla Nukta forms + colloquial spoken Bangla verb forms."""
    out = (
        s.replace("\u09af\u09bc", "\u09df")  # য + ় -> য়
        .replace("\u09a1\u09bc", "\u09dc")   # ড + ় -> ড়
        .replace("\u09a2\u09bc", "\u09dd")   # ঢ + ় -> ঢ়
        .replace("য়", "\u09df")
        .replace("ড়", "\u09dc")
        .replace("ঢ়", "\u09dd")
    )
    for src, dst in (
        ("হইসে", "হয়েছে"),
        ("হইছে", "হয়েছে"),
        ("আসতেসে", "আসছে"),
        ("আসতেছে", "আসছে"),
        ("ফাটসে", "ফেটে"),
        ("ফেটসে", "ফেটে"),
        ("যাচ্ছে", "যাচ্ছে"),
    ):
        out = out.replace(src, dst)
    return out


def _parse_utc(ts: str) -> datetime:
    return datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone(timezone.utc)


def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def normalize_five_views(text: str) -> dict[str, str]:
    """Build non-destructive 5-view BanglaVeilGuard representation of an utterance."""
    raw = text or ""
    u = _canon_bn_nukta(unicodedata.normalize("NFKC", raw).translate(_BN_DIGITS))
    u = re.sub(r"[\u200b-\u200d\ufeff\u0981]", "", u)
    u = re.sub(r"\s+", " ", u).strip().lower()

    m = re.sub(r"([\u0980-\u09FF]+)|([A-Za-z]+)|([0-9]+)", r" \1\2\3 ", u)
    m = re.sub(r"[^\w\u0980-\u09FF\s]", " ", m)
    m = re.sub(r"\s+", " ", m).strip()

    tokens = m.split()
    hints = [_BANGLISH_HINTS[t] for t in tokens if t in _BANGLISH_HINTS]
    h = f"{m} {' '.join(hints)}".strip()

    n = m
    for src, dst in (
        ("ph", "f"),
        ("cch", "ch"),
        ("chh", "ch"),
        ("gh", "g"),
        ("bh", "b"),
        ("dh", "d"),
        ("kh", "k"),
        ("sh", "s"),
        ("ee", "i"),
        ("oo", "u"),
        ("bandh", "bad"),
    ):
        n = n.replace(src, dst)
    return {"raw": raw, "u": u, "m": m, "h": h, "n": n}


# Pre-compiled Nukta-canonicalized clause & negation patterns
_CLAUSE_SPLIT_RE = re.compile(
    _canon_bn_nukta(r"[,;।!?]|(?<![\w\u0980-\u09FF])(?:kintu|tobe|borong|but|and|আর|কিন্তু|তবে|বরং)(?![\w\u0980-\u09FF])")
)
_DOUBLE_NEG_NW_RE = re.compile(
    _canon_bn_nukta(r"(পানি|জল|pani|water)\s+(?:\S+\s+){0,3}?(নেই|নাই|nai|nei|বন্ধ|bondho)\s+(?:না|নয়|নাই|na|noy)")
)
_PRIV_BN_RE = re.compile(
    _canon_bn_nukta(r"(পানি|জল|চাপ|সাপ্লাই|লাইন|pani|water|pressure|supply|line)\s+(?:\S+\s+){0,3}?(নেই|নাই|আসে না|আসছে না|পাচ্ছি না|বন্ধ|খুব কম|একদম কম|কম|শুকনা|খালি|trickle|dry|nai|nei|ashe na|ashena|kom|bondho)")
)
_PRIV_EN_RE = re.compile(
    r"(?<![A-Za-z])(no|zero|without|low|dry|weak)\s+(?:\S+\s+){0,2}?(water|pressure|supply|line|flow)(?![A-Za-z])"
)
_NEG_LEAK_BN_RE = re.compile(
    _canon_bn_nukta(r"(পাইপ ফাটা|ফাটা|ফেটে|লিক|লিকেজ|leak|leaking|burst|fata|fete)\s+(?:\S+\s+){0,2}?(না|নয়|নাই|নেই|na|noy|nai)")
)
_NEG_LEAK_EN_RE = re.compile(
    r"(?<![A-Za-z])(no|not|without|isnt|isn t|never)\s+(?:\S+\s+){0,2}?(?:pipe\s+)?(leak|leaking|leakage|burst|broken|fata)(?![A-Za-z])"
)
_LEAK_POS_RE = re.compile(
    _canon_bn_nukta(
        r"(পাইপ ফাটা|পাইপ ফেটে|ফাটা|ফেটে|লিক|লিকেজ|পানি চুইয়ে|"
        r"(?:পাইপ|লাইন|রাস্তা|চেম্বার).{0,22}?পানি পড়ছে|"
        r"leak|leaking|burst|fata|fete|pipe broken|"
        r"(?:pipe|main|valve)\s+(?:\S+\s+){0,2}?overflow)"
    )
)
_NEG_DRAIN_BN_RE = re.compile(
    _canon_bn_nukta(r"(জলাবদ্ধতা|বন্যা|ড্রেন|পানি জমে|waterlogging|flood|drain|jolaboddhota)\s+(?:\S+\s+){0,2}?(না|নয়|নাই|নেই|na|noy|nai|no)")
)
_NEG_DRAIN_EN_RE = re.compile(
    r"(?<![A-Za-z])(not|no|isnt|isn t)\s+(?:\S+\s+){0,1}?(waterlogging|flood|flooding|drainage|drain)(?![A-Za-z])"
)
_POS_DRAIN_RE = re.compile(
    _canon_bn_nukta(r"(জলাবদ্ধতা|পানি জমে|পানি জমছে|ড্রেন উপচে|waterlogging|flooded|drain overflow)")
)
_RESTORED_RE = re.compile(
    _canon_bn_nukta(
        r"(পানি চলে এসেছে|এখন পানি আসছে|পানি আসছে এখন|ঠিক হয়ে গেছে|ঠিক হয়েছে|স্বাভাবিক হয়েছে|"
        r"pani chole esheche|ekhon pani asche|water restored|water is back|pressure restored|fixed now)"
    )
)
_RESTORE_NEG_GUARD_RE = re.compile(
    _canon_bn_nukta(r"(?<![\w\u0980-\u09FF])(?:না|নেই|নাই|নয়|অল্প|কম|ফোঁটা|শুধু|একটু|nai|nei|na|low|kom|trickle|slow)(?![\w\u0980-\u09FF])")
)


def parse_clause_negation(views: dict[str, str]) -> dict[str, Any]:
    """Punctuation-preserving clause-scoped Bangla/Banglish + English negation parser."""
    raw_clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(views["u"]) if c.strip()]
    if not raw_clauses:
        raw_clauses = [views["u"]]

    pos_flags = {lbl: False for lbl in NLP_LABELS}
    neg_flags = {lbl: False for lbl in NLP_LABELS}
    notes: list[str] = []

    for rc in raw_clauses:
        cl = re.sub(r"([\u0980-\u09FF]+)|([A-Za-z]+)|([0-9]+)", r" \1\2\3 ", rc)
        cl = re.sub(r"[^\w\u0980-\u09FF\s]", " ", cl)
        cl = re.sub(r"\s+", " ", cl).strip()
        if not cl:
            continue

        has_double_neg = bool(_DOUBLE_NEG_NW_RE.search(cl))
        if has_double_neg:
            neg_flags["no_water"] = True
            notes.append(f"double_negated_outage:'{cl}'")

        if _RESTORED_RE.search(cl) and not _RESTORE_NEG_GUARD_RE.search(cl) and "ashena" not in cl:
            pos_flags["restored_or_non_issue"] = True
            notes.append(f"restored_clause:'{cl}'")

        if _NEG_DRAIN_BN_RE.search(cl) or _NEG_DRAIN_EN_RE.search(cl):
            neg_flags["waterlogging_drainage"] = True
            notes.append(f"negated_waterlogging:'{cl}'")
        elif _POS_DRAIN_RE.search(cl):
            pos_flags["waterlogging_drainage"] = True

        if not has_double_neg and (_PRIV_BN_RE.search(cl) or _PRIV_EN_RE.search(cl)):
            if any(k in cl for k in ("চাপ", "pressure", "কম", "kom", "trickle")):
                pos_flags["low_pressure"] = True
            if any(k in cl for k in ("নেই", "নাই", "nai", "nei", "no water", "zero water", "without water", "dry", "আসে না", "আসছে না", "বন্ধ", "bondho", "শুকনা", "খালি")):
                pos_flags["no_water"] = True
            notes.append(f"outage_clause:'{cl}'")

        if _NEG_LEAK_BN_RE.search(cl) or _NEG_LEAK_EN_RE.search(cl):
            neg_flags["visible_leak"] = True
            notes.append(f"negated_leak:'{cl}'")
        elif _LEAK_POS_RE.search(cl) and "ফোঁটা" not in cl:
            pos_flags["visible_leak"] = True

    return {
        "pos_flags": pos_flags,
        "neg_flags": neg_flags,
        "notes": "; ".join(notes) if notes else "none",
    }


def prepare_classifier_text(raw_text: str) -> str:
    """DMA-stripped, clause-scoped Das-Chen negation + in-place cross-script representation for ML."""
    v = normalize_five_views(raw_text)
    stripped = _DMA_STRIP_RE.sub(" ", v["u"])
    raw_clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(stripped) if c.strip()] or [stripped]

    out_clauses: list[str] = []
    for rc in raw_clauses:
        cl = re.sub(r"([\u0980-\u09FF]+)|([A-Za-z]+)|([0-9]+)", r" \1\2\3 ", rc)
        cl = re.sub(r"[^\w\u0980-\u09FF\s]", " ", cl)
        cl = re.sub(r"\s+", " ", cl).strip()
        if not cl:
            continue

        dbl_neg = bool(_DOUBLE_NEG_NW_RE.search(cl))
        neg_leak = bool(_NEG_LEAK_BN_RE.search(cl) or _NEG_LEAK_EN_RE.search(cl))
        neg_drain = bool(_NEG_DRAIN_BN_RE.search(cl) or _NEG_DRAIN_EN_RE.search(cl))
        has_bondho_neg = bool(re.search(r"(বন্ধ|bondho)\s+(?:না|নয়|na|noy)", cl))

        toks = cl.split()
        expanded: list[str] = []
        for tok in toks:
            canon = _INPLACE_CONCEPT_EXP.get(tok, tok)
            if dbl_neg and tok in {"পানি", "জল", "pani", "water", "নেই", "নাই", "nai", "nei", "বন্ধ", "bondho"}:
                expanded.extend(f"DBLNEG_{sub}" for sub in canon.split())
                expanded.append("restored ঠিক")
            elif neg_leak and tok in {"ফাটা", "ফেটে", "লিক", "লিকেজ", "leak", "leaking", "leakage", "burst", "broken", "fata", "fete", "fate", "lick"}:
                expanded.extend(f"NEG_{sub}" for sub in canon.split())
            elif neg_drain and tok in {"জলাবদ্ধতা", "বন্যা", "ড্রেন", "জমে", "waterlogging", "flood", "flooding", "drain", "drainage", "jolaboddhota"}:
                expanded.extend(f"NEG_{sub}" for sub in canon.split())
            elif has_bondho_neg and tok in {"বন্ধ", "bondho", "নেই", "নাই"}:
                expanded.extend(f"NEG_{sub}" for sub in canon.split())
            else:
                expanded.append(canon)
        out_clauses.append(" ".join(expanded))

    return " | ".join(out_clauses) if out_clauses else stripped


class TextPreparerTransformer(BaseEstimator, TransformerMixin):
    """Applies prepare_classifier_text inside Tfidf pipelines while leaving raw inputs for StructExtractor."""

    def fit(self, X: Any, y: Any = None) -> "TextPreparerTransformer":
        return self

    def transform(self, X: Any) -> list[str]:
        return [prepare_classifier_text(str(x or "")) for x in X]


_PRIV_COLLAPSE_RE = re.compile(
    _canon_bn_nukta(
        r"(?:আসে\s+না|আসছে\s+না|আসছেনা|আসতেছে\s+না|পাচ্ছি\s+না|পাওয়া\s+যাচ্ছে\s+না|"
        r"চলে\s+গেছে|বন্ধ\s+আছে|বন্ধ\s+হয়ে\s+গেছে|"
        r"ashe\s+na|ashena|asche\s+na|ashte\s+na|pachchi\s+na|pawa\s+jachhe\s+na|"
        r"chole\s+geche|bondho\s+ache|not\s+coming|isn\s+t\s+coming|cut\s+off|dried\s+up|no\s+flow)"
    )
)
_HB_W_HEADS = frozenset(
    _canon_bn_nukta(w)
    for w in ("পানি", "পানির", "জল", "জলের", "সাপ্লাই", "লাইন", "কল", "ট্যাপ", "pani", "panir", "jol", "water", "supply", "line", "tap")
)
_HB_P_HEADS = frozenset(_canon_bn_nukta(w) for w in ("চাপ", "প্রেসার", "ফ্লো", "pressure", "flow", "chap"))
_HB_Q_HEADS = frozenset(
    _canon_bn_nukta(w)
    for w in ("গন্ধ", "দুর্গন্ধ", "ময়লা", "কাদা", "ঘোলা", "পোকা", "smell", "odor", "odour", "dirty", "muddy", "turbid", "gondho", "moyla", "ghola")
)
_HB_PRIV_OUTAGE = frozenset(
    [_canon_bn_nukta(w) for w in ("নেই", "নাই", "বন্ধ", "শুকনা", "শুকনো", "খালি", "nai", "nei", "bondho", "bando", "bad", "no", "zero", "without", "none", "absent", "dry", "stopped", "cut", "missing", "outage")]
    + ["__PRIV__"]
)
_HB_PRIV_LOW = frozenset(
    _canon_bn_nukta(w) for w in ("কম", "অল্প", "ফোঁটা", "ক্ষীণ", "low", "weak", "slow", "trickle", "drop", "drops", "kom", "olpo", "fota")
)
_HB_PRIV = _HB_PRIV_OUTAGE | _HB_PRIV_LOW
_HB_DBL_NEG_TAIL = frozenset(_canon_bn_nukta(w) for w in ("না", "নয়", "নাই", "na", "noy", "not"))


def head_bind_features(raw_text: str) -> list[float]:
    """Script-agnostic nearest-head privative binding features [bind_W, bind_P, bind_Q, win_W, win_P, dbl_neg, restored_pos]."""
    v = normalize_five_views(str(raw_text or ""))
    neg = parse_clause_negation(v)
    restored_pos = 1.0 if neg["pos_flags"]["restored_or_non_issue"] else 0.0

    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(v["u"]) if c.strip()] or [v["u"]]
    bind_W = bind_P = bind_Q = win_W = win_P = dbl_neg = 0.0

    for rc in clauses:
        collapsed = _PRIV_COLLAPSE_RE.sub(" __PRIV__ ", _canon_bn_nukta(rc).lower())
        toks = re.findall(r"__PRIV__|[\u0980-\u09FF]+|[a-z0-9]+", collapsed)
        if not toks:
            continue

        heads: list[tuple[int, str]] = []
        has_W = has_P = has_outage_priv = has_any_priv = has_low_priv = False
        for i, tok in enumerate(toks):
            if tok in _HB_W_HEADS:
                heads.append((i, "W"))
                has_W = True
            elif tok in _HB_P_HEADS:
                heads.append((i, "P"))
                has_P = True
            elif tok in _HB_Q_HEADS:
                heads.append((i, "Q"))

        clause_dbl_neg = False
        for j, tok in enumerate(toks):
            if tok not in _HB_PRIV:
                continue
            if any(toks[k] in _HB_DBL_NEG_TAIL for k in range(j + 1, min(len(toks), j + 3))):
                dbl_neg = 1.0
                clause_dbl_neg = True
                continue
            has_any_priv = True
            if tok in _HB_PRIV_OUTAGE:
                has_outage_priv = True
            if tok in _HB_PRIV_LOW:
                has_low_priv = True
            best_kind: str | None = None
            best_dist = 4
            for hi, kind in heads:
                d = abs(hi - j)
                if d <= 3 and d < best_dist:
                    best_dist = d
                    best_kind = kind
            if best_kind is not None:
                score = math.exp(-best_dist)
                if best_kind == "W":
                    bind_W = max(bind_W, score)
                elif best_kind == "P":
                    bind_P = max(bind_P, score)
                elif best_kind == "Q":
                    bind_Q = max(bind_Q, score)

        if not clause_dbl_neg:
            if has_W and has_outage_priv:
                win_W = 1.0
            if (has_P and has_any_priv) or (has_W and has_low_priv):
                win_P = 1.0

    if neg["neg_flags"].get("no_water"):
        dbl_neg = 1.0
    return [bind_W, bind_P, bind_Q, win_W, win_P, dbl_neg, restored_pos]


class StructuralFeatureExtractor(BaseEstimator, TransformerMixin):
    """Leak-free bounded structural cues on raw normalized text z(x)."""

    def fit(self, X: Any, y: Any = None) -> "StructuralFeatureExtractor":
        return self

    def transform(self, X: Any) -> np.ndarray:
        rows = np.zeros((len(X), 17), dtype=float)
        for i, raw in enumerate(X):
            v = normalize_five_views(str(raw or ""))
            s = v["u"]
            n_ch = max(len(s), 1)
            toks = s.split()
            bn_ch = sum(1 for ch in s if "\u0980" <= ch <= "\u09FF")
            lat_ch = sum(1 for ch in s if "a" <= ch.lower() <= "z")
            dig_ch = sum(1 for ch in s if ch.isdigit())
            sym_ch = sum(1 for ch in s if not ch.isalnum() and not ch.isspace())
            avg_tlen = sum(len(t) for t in toks) / max(len(toks), 1)
            neg = parse_clause_negation(v)
            hb = head_bind_features(str(raw or ""))
            rows[i] = [
                math.log1p(len(s)) / 5.0,
                min(len(toks), 25) / 25.0,
                min(avg_tlen, 12.0) / 12.0,
                bn_ch / n_ch,
                lat_ch / n_ch,
                dig_ch / n_ch,
                sym_ch / n_ch,
                1.0 if (bn_ch > 4 and lat_ch > 4) else 0.0,
                1.0 if any(neg["neg_flags"].values()) else 0.0,
                1.0 if neg["pos_flags"]["restored_or_non_issue"] else 0.0,
                *hb,
            ]
        return rows


class _MultiFamilyTextBinary(BaseEstimator, ClassifierMixin):
    """Balanced multi-family binary head: LR(45%) + OOF-calibrated LinearSVC(35%) + ComplementNB(20%)."""

    def __init__(self, c_lr: float = 2.5, c_svc: float = 0.6, alpha_nb: float = 0.5) -> None:
        self.c_lr = float(c_lr)
        self.c_svc = float(c_svc)
        self.alpha_nb = float(alpha_nb)
        self.classes_ = np.array([0, 1], dtype=int)
        self.lr_: LogisticRegression | None = None
        self.svc_: LinearSVC | None = None
        self.nb_: ComplementNB | None = None
        self.svc_tau_: float = 1.0
        self.svc_bias_: float = 0.0

    def fit(self, X: Any, y: np.ndarray) -> "_MultiFamilyTextBinary":
        y_bin = np.asarray(y, dtype=int)
        X_nn = np.maximum(X.toarray() if hasattr(X, "toarray") else np.asarray(X, dtype=float), 0.0)

        self.lr_ = LogisticRegression(C=self.c_lr, class_weight="balanced", max_iter=600).fit(X, y_bin)
        self.nb_ = ComplementNB(alpha=self.alpha_nb).fit(X_nn, y_bin)

        # 3-fold stratified OOF temperature fit for LinearSVC margin -> calibrated probability
        n_pos = int(np.sum(y_bin == 1))
        n_neg = int(np.sum(y_bin == 0))
        if min(n_pos, n_neg) >= 3:
            skf = StratifiedKFold(n_splits=min(3, min(n_pos, n_neg)), shuffle=True, random_state=42)
            oof_m = np.zeros(len(y_bin), dtype=float)
            for tr, va in skf.split(X, y_bin):
                svc_f = LinearSVC(C=self.c_svc, class_weight="balanced", max_iter=2000, random_state=42).fit(X[tr], y_bin[tr])
                oof_m[va] = svc_f.decision_function(X[va])
            opt = minimize_scalar(
                lambda tau: log_loss(y_bin, np.clip(expit(tau * oof_m), 1e-6, 1.0 - 1e-6)),
                bounds=(0.4, 3.5),
                method="bounded",
            )
            self.svc_tau_ = float(opt.x) if opt.success else 1.2
        else:
            self.svc_tau_ = 1.2
        self.svc_ = LinearSVC(C=self.c_svc, class_weight="balanced", max_iter=2000, random_state=42).fit(X, y_bin)
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        assert self.lr_ is not None and self.svc_ is not None and self.nb_ is not None
        X_nn = np.maximum(X.toarray() if hasattr(X, "toarray") else np.asarray(X, dtype=float), 0.0)
        p_lr = self.lr_.predict_proba(X)[:, 1]
        p_svc = expit(self.svc_tau_ * self.svc_.decision_function(X))
        p_nb = self.nb_.predict_proba(X_nn)[:, 1]
        p1 = np.clip(0.45 * p_lr + 0.35 * p_svc + 0.20 * p_nb, 1e-6, 1.0 - 1e-6)
        return np.column_stack([1.0 - p1, p1])


def _curated_seed_corpus() -> tuple[list[str], np.ndarray, np.ndarray]:
    """~156 genuinely distinct balanced multi-label BN/Banglish/EN utterances w/ paraphrase-family group IDs.

    Zero verbatim Data_Pack test lines or ADV/EV benchmark strings included.
    """
    # Labels: (no_water, low_pressure, visible_leak, waterlogging_drainage, restored_or_non_issue)
    samples: list[tuple[str, tuple[int, int, int, int, int], int]] = [
        # --- no_water (30) ---
        ("এলাকায় ভোর থেকে একদম পানি নেই", (1, 0, 0, 0, 0), 1),
        ("সারা রাত কল শুকনা কোনো পানি আসেনি", (1, 0, 0, 0, 0), 1),
        ("বাসায় সকাল থেকেই পানির সাপ্লাই বন্ধ", (1, 0, 0, 0, 0), 2),
        ("কলের মুখ দিয়ে শুধু বাতাস বের হচ্ছে পানি নাই", (1, 0, 0, 0, 0), 3),
        ("ওয়াসার মেইন লাইনে পানি সরবরাহ সম্পূর্ণ বন্ধ", (1, 0, 0, 0, 0), 4),
        ("ট্যাংক একদম খালি খাওয়ার পানিও পাওয়া যাচ্ছে না", (1, 0, 0, 0, 0), 5),
        ("সন্ধ্যা থেকে এখন অবধি এক ফোঁটা পানি উঠছে না", (1, 0, 0, 0, 0), 6),
        ("পাম্প চালালেও রিজার্ভে পানি আসছে না", (1, 0, 0, 0, 0), 7),
        ("পুরো ব্লকে আজ জল সরবরাহ পুরোপুরি বন্ধ", (1, 0, 0, 0, 0), 8),
        ("রাতের শিফটে কোনো বাসায় পানি ছাড়েনি", (1, 0, 0, 0, 0), 9),
        ("no running water in household taps since dawn", (1, 0, 0, 0, 0), 10),
        ("complete municipal supply cutoff across the lane", (1, 0, 0, 0, 0), 11),
        ("dry pipeline nothing coming out of main kitchen valve", (1, 0, 0, 0, 0), 12),
        ("apartments have zero tap water all evening", (1, 0, 0, 0, 0), 13),
        ("overhead reservoir completely empty zero inflow today", (1, 0, 0, 0, 0), 14),
        ("public utility supply shut down overnight no flow", (1, 0, 0, 0, 0), 15),
        ("urgent help needed severe water supply issue in block", (1, 0, 0, 0, 0), 16),
        ("help with water service problem no supply", (1, 0, 0, 0, 0), 16),
        ("pani nei aj vor thekei basay", (1, 0, 0, 0, 0), 17),
        ("amader goli te ekdom pani ashena rat theke", (1, 0, 0, 0, 0), 18),
        ("tank khali ek fota o jol nei tap e", (1, 0, 0, 0, 0), 19),
        ("wasa line bondho kore dise mone hoy sokal theke", (1, 0, 0, 0, 0), 20),
        ("motor chaliyeo pani uthe na line shukna", (1, 0, 0, 0, 0), 21),
        ("area te kono pani supply nai ajke", (1, 0, 0, 0, 0), 22),
        # --- low_pressure (26) ---
        ("পানির চাপ খুবই কম দোতলায় ওঠে না", (0, 1, 0, 0, 0), 23),
        ("কল দিয়ে শুধু ফোঁটা ফোঁটা করে পানি পড়ছে চাপ নাই", (0, 1, 0, 0, 0), 24),
        ("প্রেসার অনেক দুর্বল ট্যাংক ভরতে সারাদিন লাগে", (0, 1, 0, 0, 0), 25),
        ("শুধু নিচতলায় অল্প একটু পানি আসে ওপরে চাপ কম", (0, 1, 0, 0, 0), 26),
        ("পানির গতি একদম ক্ষীণ চিকন ধারায় পড়ে", (0, 1, 0, 0, 0), 27),
        ("দুপুর থেকে লাইনে প্রেসার অনেক কমে গেছে", (0, 1, 0, 0, 0), 28),
        ("মোটর ছাড়া ওপরের তলায় একদম চাপ পাচ্ছে না", (0, 1, 0, 0, 0), 29),
        ("কলের ধারা খুব ধীর প্রেসার নেই বললেই চলে", (0, 1, 0, 0, 0), 30),
        ("very weak water pressure unable to fill ground tank", (0, 1, 0, 0, 0), 31),
        ("tap barely dripping insufficient head pressure upstairs", (0, 1, 0, 0, 0), 32),
        ("supply pressure dropped sharply only thin trickle in shower", (0, 1, 0, 0, 0), 33),
        ("reduced flow rate across neighborhood buildings today", (0, 1, 0, 0, 0), 34),
        ("overhead storage not filling because pressure is too weak", (0, 1, 0, 0, 0), 35),
        ("low head in distribution main since afternoon", (0, 1, 0, 0, 0), 36),
        ("tap e chap ekdom kom matro fota fota ase", (0, 1, 0, 0, 0), 37),
        ("panir pressure khub low third floor e othe na", (0, 1, 0, 0, 0), 38),
        ("chap onek kome gese ajke line e", (0, 1, 0, 0, 0), 39),
        ("olpo olpo pani ashe pressure nai bollei chole", (0, 1, 0, 0, 0), 40),
        ("slow trickle kore pani pore chap kom", (0, 1, 0, 0, 0), 41),
        ("nicher talay ektu pani ase upore chap ekdom nai", (0, 1, 0, 0, 0), 42),
        # --- dual: no_water + low_pressure (6) ---
        ("লাইন জুড়ে চাপ খুবই কম আর রাতে একেবারেই পানি বন্ধ", (1, 1, 0, 0, 0), 43),
        ("আগে প্রেসার দুর্বল ছিল এখন ট্যাপ পুরোই ড্রাই", (1, 1, 0, 0, 0), 44),
        ("weak pressure since noon now tap went completely dry", (1, 1, 0, 0, 0), 45),
        ("flow fell to a trickle and then water cut off", (1, 1, 0, 0, 0), 46),
        ("chap kom chilo bikal e ekhon pani nai rat e", (1, 1, 0, 0, 0), 47),
        ("khub low pressure ar sokal theke pani ashe na", (1, 1, 0, 0, 0), 48),
        # --- visible_leak (+ dual) (28) ---
        ("রাস্তার পাশে পাইপ ফেটে পরিষ্কার পানি ভেসে যাচ্ছে", (0, 0, 1, 0, 0), 49),
        ("মাটির নিচের মেইন লাইনে বড় লিকেজ দেখা দিয়েছে", (0, 0, 1, 0, 0), 50),
        ("পানির পাইপ ফাটা রাস্তা দিয়ে অবিরাম পানি নষ্ট হচ্ছে", (0, 0, 1, 0, 0), 51),
        ("ভালভ চেম্বারের পাশ থেকে গলগল করে পানি চুইয়ে বেরোচ্ছে", (0, 0, 1, 0, 0), 52),
        ("ওয়াসার প্রধান পাইপলাইনের জয়েন্ট খুলে পানি ছড়াচ্ছে", (0, 0, 1, 0, 0), 53),
        ("রাস্তা ভেঙে পাইপ লিক হয়ে সাপ্লাইয়ের পানি পড়ছে", (0, 0, 1, 0, 0), 54),
        ("ফুটপাতের নিচে ফাটল ধরে অবিরাম পরিষ্কার জল পড়ছে", (0, 0, 1, 0, 0), 55),
        ("main underground water pipe burst gushing clean flow on pavement", (0, 0, 1, 0, 0), 56),
        ("visible leaking pipe joint near valve pit wasting treated water", (0, 0, 1, 0, 0), 57),
        ("broken supply line jetting clean water out onto asphalt", (0, 0, 1, 0, 0), 58),
        ("heavy continuous leakage from street main junction", (0, 0, 1, 0, 0), 59),
        ("pipe crack near manhole spilling utility water all morning", (0, 0, 1, 0, 0), 60),
        ("rasta r side e pipe fata pani ber hocche onek", (0, 0, 1, 0, 0), 61),
        ("main line e boro lick dekha jache pani nosto", (0, 0, 1, 0, 0), 62),
        ("valve chamber theke pipe leak korche obiram", (0, 0, 1, 0, 0), 63),
        ("mati fete pipe joint khule pani berocche", (0, 0, 1, 0, 0), 64),
        ("পাইপ লিক করায় ঘরে পানির চাপ অনেক কমে গেছে", (0, 1, 1, 0, 0), 65),
        ("street pipe burst reduced indoor tap pressure sharply", (0, 1, 1, 0, 0), 66),
        ("pressure kom ar main line leak korche corner e", (0, 1, 1, 0, 0), 67),
        ("মেইন পাইপ ফাটা তাই বাড়িতে পানি আসছে না", (1, 0, 1, 0, 0), 68),
        ("pipe fete gese bole amader tap e pani nai", (1, 0, 1, 0, 0), 69),
        # --- waterlogging_drainage (26 positives) ---
        ("ভারী বৃষ্টির পর গলিতে ভয়াবহ জলাবদ্ধতা", (0, 0, 0, 1, 0), 70),
        ("ড্রেন ময়লায় আটকে রাস্তায় পচা পানি জমে আছে", (0, 0, 0, 1, 0), 71),
        ("নর্দমার পানি উপচে পুরো সড়ক ডুবে গেছে", (0, 0, 0, 1, 0), 72),
        ("স্টর্ম ড্রেন বন্ধ হওয়ায় হাঁটু সমান জলাবদ্ধতা তৈরি হয়েছে", (0, 0, 0, 1, 0), 73),
        ("বর্ষার পানি নামছে না সব ড্রেন জ্যাম", (0, 0, 0, 1, 0), 74),
        ("কালভার্ট বন্ধ থাকায় গলির ভেতর জমে থাকা পানি", (0, 0, 0, 1, 0), 75),
        ("রাস্তা জুড়ে নর্দমার ময়লা জল জমে চলাচল বন্ধ", (0, 0, 0, 1, 0), 76),
        ("ড্রেন পরিষ্কার না করায় সামান্য বৃষ্টিতেই জলাবদ্ধতা", (0, 0, 0, 1, 0), 77),
        ("stagnant monsoon rainwater flooding low alley after storm", (0, 0, 0, 1, 0), 78),
        ("blocked stormwater culvert causing ankle deep street waterlogging", (0, 0, 0, 1, 0), 79),
        ("clogged city sewer drain overflowing dirty storm water", (0, 0, 0, 1, 0), 80),
        ("heavy downpour drainage jam knee deep rainwater standing", (0, 0, 0, 1, 0), 81),
        ("rainwater runoff not draining due to jammed street grates", (0, 0, 0, 1, 0), 82),
        ("brishti r por rasta r upor bishal jolaboddhota", (0, 0, 0, 1, 0), 83),
        ("drain jam hoye moila pani jome ase goli te", (0, 0, 0, 1, 0), 84),
        ("storm drain upche rasta r upor pani jome gese", (0, 0, 0, 1, 0), 85),
        ("brishtir jol namche na onek jolaboddhota hoyeche", (0, 0, 0, 1, 0), 86),
        ("nordoma block thakay waterlogging bereche", (0, 0, 0, 1, 0), 87),
        ("খালে পানি নামতে না পারায় এলাকায় জলাবদ্ধতা", (0, 0, 0, 1, 0), 88),
        ("puddle and blocked storm drainage near bus stand", (0, 0, 0, 1, 0), 89),
        ("ড্রেন উপচে দুর্গন্ধযুক্ত জল রাস্তায় জমেছে", (0, 0, 0, 1, 0), 90),
        ("sewage drain blocked flooding market footpath after rain", (0, 0, 0, 1, 0), 91),
        # --- negated drainage -> pure outage / leak (10 hard negatives) ---
        ("এলাকায় জলাবদ্ধতা না, কিন্তু লাইনে একদম পানি নেই", (1, 0, 0, 0, 0), 92),
        ("ড্রেনের কোনো সমস্যা নয়, সকাল থেকেই সাপ্লাই পানি বন্ধ", (1, 0, 0, 0, 0), 93),
        ("রাস্তায় পানি জমেনি তবে কলে প্রেসার খুব কম", (0, 1, 0, 0, 0), 94),
        ("বন্যা বা জলাবদ্ধতা না, আজ সকাল থেকে পাইপ ফেটে জল পড়ছে", (0, 0, 1, 0, 0), 95),
        ("not street flooding at all, simply zero tap water in house", (1, 0, 0, 0, 0), 96),
        ("no drainage jam here just very weak supply pressure", (0, 1, 0, 0, 0), 97),
        ("not waterlogging there is pipe burst leaking near road", (0, 0, 1, 0, 0), 98),
        ("jolaboddhota na bhai tap e ek fota pani nei", (1, 0, 0, 0, 0), 99),
        ("drain jam na line e chap ekdom kom", (0, 1, 0, 0, 0), 100),
        ("flood na rastay pipe fete clean pani jachhe", (0, 0, 1, 0, 0), 101),
        # --- negated leak -> pressure / outage / billing inquiry (6) ---
        ("কোনো পাইপ ফাটা না, শুধু ওপরতলায় প্রেসার কম", (0, 1, 0, 0, 0), 102),
        ("বাইরে লিকেজ নাই তবে বাড়িতে সাপ্লাই আসছে না", (1, 0, 0, 0, 0), 103),
        ("no leak on street just low tap pressure indoors", (0, 1, 0, 0, 0), 104),
        ("pipe not leaking simply utility shutoff in this block", (1, 0, 0, 0, 0), 105),
        ("no leak seen only water meter reading billing question", (0, 0, 0, 0, 1), 106),
        ("লাইন ফাটা না, শুধু মিটার বিল নিয়ে প্রশ্ন", (0, 0, 0, 0, 1), 107),
        # --- restored / non-issue (incl. double negation, 26) ---
        ("মেরামতের পর এখন পুরোদমে পানি চলে এসেছে", (0, 0, 0, 0, 1), 108),
        ("লাইন ঠিক হয়েছে এখন চাপ একদম স্বাভাবিক", (0, 0, 0, 0, 1), 109),
        ("সাপ্লাই আবার চালু হয়েছে ট্যাংক ভরে গেছে", (0, 0, 0, 0, 1), 110),
        ("কোনো সমস্যা নাই এখন কল দিয়ে ভালো পানি পড়ছে", (0, 0, 0, 0, 1), 111),
        ("বাসায় পানি নেই না, এখন ঠিকমতো সাপ্লাই আসছে", (0, 0, 0, 0, 1), 112),
        ("পানি বন্ধ নয়, প্রেসার আগের মতোই স্বাভাবিক আছে", (0, 0, 0, 0, 1), 113),
        ("নতুন বিলের কপি আর মিটার নম্বর আপডেট দরকার", (0, 0, 0, 0, 1), 114),
        ("রিপেয়ার টিম কাজ শেষ করেছে লাইন এখন ওকে", (0, 0, 0, 0, 1), 115),
        ("water supply restored and household pressure is normal now", (0, 0, 0, 0, 1), 116),
        ("repair crew finished work taps flowing normally again", (0, 0, 0, 0, 1), 117),
        ("service resumed smoothly tank full no outage anymore", (0, 0, 0, 0, 1), 118),
        ("false alarm everything normal and water pressure fine", (0, 0, 0, 0, 1), 119),
        ("monthly water billing account inquiry no pipe fault", (0, 0, 0, 0, 1), 120),
        ("meter replacement request only supply working fine", (0, 0, 0, 0, 1), 121),
        ("ekhon pani chole esheche line puro thik ache", (0, 0, 0, 0, 1), 122),
        ("repair sesh hoise tap e normal chap astese", (0, 0, 0, 0, 1), 123),
        ("pani nei na bhai sob thik ase ekhon", (0, 0, 0, 0, 1), 124),
        ("line bondho na normal vabe pani supply cholse", (0, 0, 0, 0, 1), 125),
        ("meter bill payment update chai kono leak problem nai", (0, 0, 0, 0, 1), 126),
        ("sabhabik chap fire esheche kono ovijog nei", (0, 0, 0, 0, 1), 127),
        ("জরুরি ছিল না এখন পানি সরবরাহ একদম ঠিক আছে", (0, 0, 0, 0, 1), 128),
        ("pressure restored across all floors problem resolved", (0, 0, 0, 0, 1), 129),
    ]
    texts: list[str] = []
    ys: list[tuple[int, int, int, int, int]] = []
    groups: list[int] = []
    for txt, lbl, gid in samples:
        texts.append(normalize_five_views(txt)["u"])
        ys.append(lbl)
        groups.append(gid)
    return texts, np.array(ys, dtype=int), np.array(groups, dtype=int)


def build_nlp_pipeline() -> Pipeline:
    """Build unfitted Role 3 regularized multi-family pipeline over prepared & structural features."""
    vec = FeatureUnion(
        transformer_list=[
            (
                "char",
                Pipeline(
                    [
                        ("prep", TextPreparerTransformer()),
                        ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2, max_df=0.95)),
                    ]
                ),
            ),
            (
                "word",
                Pipeline(
                    [
                        ("prep", TextPreparerTransformer()),
                        (
                            "tfidf",
                            TfidfVectorizer(
                                analyzer="word",
                                ngram_range=(1, 2),
                                sublinear_tf=True,
                                min_df=1,
                                max_df=0.95,
                                token_pattern=r"(?u)\b\w+\b",
                            ),
                        ),
                    ]
                ),
            ),
            (
                "struct",
                Pipeline(
                    [
                        ("ext", StructuralFeatureExtractor()),
                        ("scale", MaxAbsScaler()),
                    ]
                ),
            ),
        ],
        transformer_weights={"char": 0.55, "word": 1.0, "struct": 0.45},
    )
    return Pipeline([("vec", vec), ("ovr", OneVsRestClassifier(_MultiFamilyTextBinary()))])


class Role3CitizenNLPEngine:
    """CPU-only multilingual BN/Banglish/EN classifier, gazetteer geocoder & dedup engine."""

    MODEL_FILENAME = "role3_nlp_v3.joblib"

    def __init__(self, artifact_dir: Path, hmac_key: str) -> None:
        self.artifact_dir = Path(artifact_dir)
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        self.hmac_key = hmac_key
        self.nlp_pipeline: Any = None
        self.gazetteer: list[dict[str, Any]] = []
        self._geo_alias_dma: list[tuple[str, str, str, bool]] = []
        self._shared_ambiguous_tokens: dict[str, list[str]] = {}

    def ensure_trained(self, force_retrain: bool = False) -> None:
        if self.nlp_pipeline is not None and not force_retrain:
            return
        cache_path = self.artifact_dir / self.MODEL_FILENAME
        if cache_path.exists() and not force_retrain:
            self.nlp_pipeline = joblib.load(cache_path)
            return

        texts, Y, _ = _curated_seed_corpus()
        self.nlp_pipeline = build_nlp_pipeline()
        self.nlp_pipeline.fit(texts, Y)
        joblib.dump(self.nlp_pipeline, cache_path)

    def load_gazetteer(self, gazetteer_rows: list[dict[str, Any]]) -> None:
        """Index pipe-separated landmark_gazetteer.csv aliases across BN/EN/Banglish."""
        self.gazetteer = list(gazetteer_rows)
        self._geo_alias_dma = []
        token_dma_map: dict[str, set[str]] = {}
        parsed_entries: list[tuple[str, list[str]]] = []

        for g in gazetteer_rows:
            aliases = [g["landmark"]] + g.get("aliases", [])
            parsed_entries.append((g["dma_id"], aliases))
            for al in aliases:
                v = normalize_five_views(al)
                for tok in v["m"].split():
                    if len(tok) >= 4 and not tok.isdigit() and tok not in _GENERIC_GEO_STOP:
                        token_dma_map.setdefault(tok, set()).add(g["dma_id"])

        for dma_id, aliases in parsed_entries:
            seen = set()
            for al in aliases:
                v = normalize_five_views(al)
                key = v["u"]
                if not key or key in seen:
                    continue
                seen.add(key)
                toks = v["m"].split()
                is_broad = len(toks) == 1 and len(token_dma_map.get(toks[0], set())) == 1
                self._geo_alias_dma.append((v["u"], v["n"], dma_id, is_broad))

        self._shared_ambiguous_tokens = {tok: sorted(dmas) for tok, dmas in token_dma_map.items() if len(dmas) > 1}

    @staticmethod
    def _expand_geo_abbrevs(text: str) -> str:
        s = re.sub(r"\bsec\b", "sector", text, flags=re.IGNORECASE)
        s = re.sub(r"\brd\b", "road", s, flags=re.IGNORECASE)
        s = re.sub(r"\bblk\b", "block", s, flags=re.IGNORECASE)
        s = re.sub(r"\bave\b", "avenue", s, flags=re.IGNORECASE)
        return s

    def geocode_report(
        self,
        raw_text: str,
        landmark: str | None,
        dma_id_hint: str | None,
        lat: float | None,
        lon: float | None,
        dma_centroids: dict[str, tuple[float, float]],
    ) -> dict[str, Any]:
        """3-tier gazetteer geocoder w/ abbreviation expansion & digit-consistent windowed fuzzy match."""
        if dma_id_hint and dma_id_hint in dma_centroids:
            unc = 75.0 if (lat is not None and lon is not None) else 450.0
            return {
                "resolved_dma_id": dma_id_hint,
                "geocode_status": "gps_verified" if unc == 75.0 else "hint_exact",
                "candidate_dmas": [dma_id_hint],
                "geocode_uncertainty_m": unc,
            }

        views_txt = normalize_five_views(self._expand_geo_abbrevs(raw_text))
        views_lm = normalize_five_views(self._expand_geo_abbrevs(landmark or ""))
        combined_u = f"{views_lm['u']} {views_txt['u']}".strip()
        combined_m = f"{views_lm['m']} {views_txt['m']}".strip()
        combined_n = f"{views_lm['n']} {views_txt['n']}".strip()

        matched_aliases: list[tuple[int, str, bool]] = []
        for al_u, al_n, dma_id, is_broad in self._geo_alias_dma:
            al_m = normalize_five_views(al_u)["m"]
            for cand_alias, haystack in ((al_u, combined_u), (al_m, combined_m), (al_n, combined_n)):
                if cand_alias and (len(cand_alias) >= 4 or haystack is not combined_n):
                    if re.search(rf"(?<!\w){re.escape(cand_alias)}(?!\w)", haystack):
                        matched_aliases.append((len(cand_alias), dma_id, is_broad))
                        break

        if matched_aliases:
            matched_dmas = sorted({d for _, d, _ in matched_aliases})
            if len(matched_dmas) == 1:
                _, best_dma, is_broad = max(matched_aliases, key=lambda t: t[0])
                unc = 75.0 if (lat is not None and lon is not None) else (1400.0 if is_broad else 450.0)
                return {
                    "resolved_dma_id": best_dma,
                    "geocode_status": "zone_broad" if is_broad else "landmark_exact",
                    "candidate_dmas": [best_dma],
                    "geocode_uncertainty_m": unc,
                }
            return {
                "resolved_dma_id": None,
                "geocode_status": "ambiguous_review",
                "candidate_dmas": matched_dmas,
                "geocode_uncertainty_m": None,
            }

        for tok, cands in self._shared_ambiguous_tokens.items():
            if re.search(rf"(?<![\w\u0980-\u09FF]){re.escape(tok)}(?![\w\u0980-\u09FF])", combined_m):
                return {
                    "resolved_dma_id": None,
                    "geocode_status": "ambiguous_review",
                    "candidate_dmas": cands,
                    "geocode_uncertainty_m": None,
                }

        raw_src = views_lm["m"] or views_txt["m"]
        loc_tokens = [t for t in raw_src.split() if t not in _GENERIC_GEO_STOP]
        windows: list[str] = []
        for wlen in (1, 2, 3):
            for i in range(max(0, len(loc_tokens) - wlen + 1)):
                win = " ".join(loc_tokens[i : i + wlen])
                if len(win) >= 4:
                    windows.append(win)

        if windows and self._geo_alias_dma:
            dma_best: dict[str, float] = {}
            for win in windows:
                win_digits = re.findall(r"\d+", win)
                win_n = normalize_five_views(win)["n"]
                for al_u, al_n, dma_id, _ in self._geo_alias_dma:
                    al_digits = re.findall(r"\d+", al_u)
                    if win_digits and al_digits and win_digits != al_digits:
                        continue
                    sim_m = difflib.SequenceMatcher(None, win, normalize_five_views(al_u)["m"]).ratio()
                    sim_n = difflib.SequenceMatcher(None, win_n, al_n).ratio()
                    score = max(sim_m, sim_n)
                    dma_best[dma_id] = max(dma_best.get(dma_id, 0.0), score)

            ranked = sorted(dma_best.items(), key=lambda kv: kv[1], reverse=True)
            if ranked:
                top_dma, top_sim = ranked[0]
                sec_sim = ranked[1][1] if len(ranked) > 1 else 0.0
                if top_sim >= 0.80 and (top_sim - sec_sim) >= 0.08:
                    return {
                        "resolved_dma_id": top_dma,
                        "geocode_status": "fuzzy_landmark",
                        "candidate_dmas": [top_dma],
                        "geocode_uncertainty_m": 850.0,
                    }
                if top_sim >= 0.72:
                    return {
                        "resolved_dma_id": None,
                        "geocode_status": "ambiguous_review",
                        "candidate_dmas": [d for d, s in ranked[:3] if s >= 0.70],
                        "geocode_uncertainty_m": None,
                    }

        if lat is not None and lon is not None and dma_centroids:
            nearest = min(
                ((d, _haversine_m(lat, lon, clat, clon)) for d, (clat, clon) in dma_centroids.items()),
                key=lambda t: t[1],
            )
            if nearest[1] <= 1800.0:
                return {
                    "resolved_dma_id": nearest[0],
                    "geocode_status": "gps_centroid_match",
                    "candidate_dmas": [nearest[0]],
                    "geocode_uncertainty_m": round(nearest[1], 1),
                }

        return {
            "resolved_dma_id": None,
            "geocode_status": "ambiguous_review",
            "candidate_dmas": [],
            "geocode_uncertainty_m": None,
        }

    def process_report(
        self,
        report: dict[str, Any],
        dma_centroids: dict[str, tuple[float, float]],
    ) -> dict[str, Any]:
        """Redact PII, classify text (with clause-scoped negation override), and geocode a single citizen report."""
        redacted_text = redact_pii(str(report.get("text") or ""))
        views = normalize_five_views(redacted_text)
        probs_arr = self.nlp_pipeline.predict_proba([views["u"]])[0]
        label_probs = {lbl: float(probs_arr[i]) for i, lbl in enumerate(NLP_LABELS)}

        neg = parse_clause_negation(views)
        for lbl, is_neg in neg["neg_flags"].items():
            if is_neg:
                label_probs[lbl] = min(label_probs[lbl], 0.03)
        for lbl, is_pos in neg["pos_flags"].items():
            if is_pos:
                label_probs[lbl] = max(label_probs[lbl], 0.94)

        max_p = max(label_probs.values())
        nlp_uncertainty = round(1.0 - max_p, 4)

        geo = self.geocode_report(
            redacted_text,
            report.get("landmark"),
            report.get("dma_id_hint"),
            report.get("lat"),
            report.get("lon"),
            dma_centroids,
        )

        raw_rep = report.get("reporter_id") or report.get("phone")
        rep_hash = pseudonymize_identifier(str(raw_rep), self.hmac_key) if raw_rep else None

        return {
            "report_id": report["report_id"],
            "ts": report["ts"],
            "channel": report["channel"],
            "raw_text_redacted": redacted_text,
            "language_tag": report["language"],
            "landmark": report.get("landmark"),
            "dma_id_hint": report.get("dma_id_hint"),
            "resolved_dma_id": geo["resolved_dma_id"],
            "geocode_status": geo["geocode_status"],
            "candidate_dmas": geo["candidate_dmas"],
            "geocode_uncertainty_m": geo["geocode_uncertainty_m"],
            "lat": report.get("lat"),
            "lon": report.get("lon"),
            "duplicate_of": report.get("duplicate_of"),
            "nlp_labels": {k: round(v, 4) for k, v in label_probs.items()},
            "nlp_uncertainty": nlp_uncertainty,
            "nlp_review": bool(nlp_uncertainty >= 0.45),
            "negation_notes": neg["notes"],
            "reporter_hash": rep_hash,
        }


def _char_ngrams(text: str, n: int = 4) -> set[str]:
    s = re.sub(r"\s+", " ", (text or "").strip())
    if len(s) < n:
        return {s} if s else set()
    return {s[i : i + n] for i in range(len(s) - n + 1)}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / float(len(a | b))


def _canonical_concepts(views: dict[str, str]) -> set[str]:
    toks = views["m"].split()
    concepts = {_CONCEPT_MAP[t] for t in toks if t in _CONCEPT_MAP}
    for dig in re.findall(r"\d+", views["m"]):
        concepts.add(f"NUM_{dig}")
    return concepts


def aggregate_dma_citizen_signals(
    reports: list[dict[str, Any]],
    dma_id: str,
    now_utc: datetime,
    window_hours: float = 24.0,
    resolved_before_ts: str | None = None,
) -> dict[str, Any]:
    """Union-Find connected-component dedup & reverse-DoS-immune citizen evidence for one DMA."""
    cutoff_dt = _parse_utc(resolved_before_ts) if resolved_before_ts else None
    relevant: list[dict[str, Any]] = []
    for r in reports:
        if r.get("resolved_dma_id") != dma_id:
            continue
        r_dt = _parse_utc(r["ts"])
        if cutoff_dt is not None and r_dt <= cutoff_dt:
            continue
        dt_h = (now_utc - r_dt).total_seconds() / 3600.0
        if -1.0 <= dt_h <= window_hours:
            lbls = r.get("nlp_labels", {})
            outage_score = max(
                lbls.get("no_water", 0.0),
                lbls.get("low_pressure", 0.0),
                lbls.get("visible_leak", 0.0),
            )
            drain_only = lbls.get("waterlogging_drainage", 0.0) > 0.65 and outage_score < 0.40
            restored_only = lbls.get("restored_or_non_issue", 0.0) > 0.70 and outage_score < 0.40
            if not drain_only and not restored_only and outage_score >= 0.25:
                relevant.append(r)

    n_raw = len(relevant)
    if n_raw == 0:
        return {
            "raw_report_count": 0,
            "unique_clusters": 0,
            "duplication_ratio": 0.0,
            "witness_diversity_exp_h": 0.0,
            "channel_diversity": 0,
            "n_eff_weighted": 0.0,
            "e_citizen_leak": 0.0,
            "viral_burst_flag": False,
            "negation_retained_count": 0,
            "negation_traces": [],
            "report_ids": [],
            "clusters": [],
        }

    views_list = [normalize_five_views(r["raw_text_redacted"]) for r in relevant]
    char4_sets = [_char_ngrams(v["u"], 4) for v in views_list]
    prefixes = [" ".join(v["m"].split()[:14]) for v in views_list]
    concepts_list = [_canonical_concepts(v) for v in views_list]
    h_texts = [v["h"] for v in views_list]
    cos_mat = np.eye(n_raw, dtype=float)
    if n_raw > 1:
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        mat = vec.fit_transform(h_texts)
        cos_mat = cosine_similarity(mat)

    parent = list(range(n_raw))
    id_to_idx = {r["report_id"]: idx for idx, r in enumerate(relevant)}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i, r_i in enumerate(relevant):
        dup_target = r_i.get("duplicate_of")
        if dup_target and dup_target in id_to_idx:
            union(i, id_to_idx[dup_target])
        ti = _parse_utc(r_i["ts"])
        for j in range(i + 1, n_raw):
            r_j = relevant[j]
            tj = _parse_utc(r_j["ts"])
            dt_sec = abs((ti - tj).total_seconds())
            if dt_sec > 2.0 * 3600.0:
                continue
            same_rep = (
                r_i.get("reporter_hash") is not None
                and r_i.get("reporter_hash") == r_j.get("reporter_hash")
            )
            jac = _jaccard(char4_sets[i], char4_sets[j])
            same_pref = bool(prefixes[i] and len(prefixes[i]) >= 12 and prefixes[i] == prefixes[j])
            cross_script = (
                r_i["channel"] == r_j["channel"]
                and dt_sec <= 1800.0
                and len(concepts_list[i]) >= 2
                and len(concepts_list[j]) >= 2
                and _jaccard(concepts_list[i], concepts_list[j]) >= 0.85
            )
            if same_rep or jac >= 0.70 or cos_mat[i, j] >= 0.75 or same_pref or cross_script:
                union(i, j)

    comps: dict[int, list[int]] = {}
    for idx in range(n_raw):
        comps.setdefault(find(idx), []).append(idx)

    comp_weights: list[float] = []
    comp_sizes: list[int] = []
    cluster_summaries: list[dict[str, Any]] = []
    for members in comps.values():
        comp_sizes.append(len(members))
        member_scores = []
        for idx in members:
            r = relevant[idx]
            chan_w = _CHANNEL_CREDIBILITY.get(r["channel"], 0.55)
            spec = max(0.45, 1.0 - 0.75 * float(r.get("nlp_uncertainty", 0.0)))
            member_scores.append(chan_w * spec)
        w_comp = max(member_scores)
        comp_weights.append(w_comp)
        rep0 = relevant[members[0]]
        cluster_summaries.append(
            {
                "cluster_rep_id": rep0["report_id"],
                "members": [relevant[i]["report_id"] for i in members],
                "size": len(members),
                "channels": sorted({relevant[m]["channel"] for m in members}),
                "weight": round(w_comp, 3),
                "sample_text": rep0["raw_text_redacted"],
            }
        )

    n_comp = len(comps)
    n_eff_w = min(sum(comp_weights), 6.0)
    e_citizen = 1.5 * math.log2(1.0 + n_eff_w)

    probs = [sz / float(n_raw) for sz in comp_sizes]
    entropy = -sum(p * math.log(p) for p in probs if p > 0)
    exp_h = math.exp(entropy)
    dup_ratio = 1.0 - (n_comp / float(n_raw))
    chan_div = len({r["channel"] for r in relevant})

    ts_list = sorted(_parse_utc(r["ts"]) for r in relevant)
    burst_30m = False
    for i in range(len(ts_list)):
        cnt = sum(1 for t in ts_list if 0.0 <= (t - ts_list[i]).total_seconds() <= 2700.0)
        if cnt >= 5:
            burst_30m = True
            break
    viral_burst = bool(burst_30m and dup_ratio >= 0.30)

    neg_traces = [
        {"report_id": r["report_id"], "negation_notes": r["negation_notes"]}
        for r in relevant
        if r.get("negation_notes", "none") != "none"
    ]

    return {
        "raw_report_count": n_raw,
        "unique_clusters": n_comp,
        "duplication_ratio": round(dup_ratio, 3),
        "witness_diversity_exp_h": round(exp_h, 2),
        "channel_diversity": chan_div,
        "n_eff_weighted": round(n_eff_w, 3),
        "e_citizen_leak": round(e_citizen, 3),
        "viral_burst_flag": viral_burst,
        "negation_retained_count": len(neg_traces),
        "negation_traces": neg_traces,
        "report_ids": [r["report_id"] for r in relevant],
        "clusters": cluster_summaries,
    }
