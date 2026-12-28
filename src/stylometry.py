"""Forensic stylometry, typographic fingerprinting, and content-masked skeleton extraction.

Strictly preserves Unicode punctuation (em-dashes, spaced vs. unspaced dashes, curly vs.
straight quotes/apostrophes) because EDA proved these carry massive cross-lab and
intra-family attribution signal.
"""

from __future__ import annotations

import math
import re
from collections import Counter
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# High-signal English function words + AI discourse markers (kept verbatim in skeleton view)
FUNCTION_WORDS: set[str] = {
    "the", "be", "to", "of", "and", "a", "in", "that", "have", "i", "it", "for",
    "not", "on", "with", "he", "as", "you", "do", "at", "this", "but", "his", "by",
    "from", "they", "we", "say", "her", "she", "or", "an", "will", "my", "one", "all",
    "would", "there", "their", "what", "so", "up", "out", "if", "about", "who", "get",
    "which", "go", "me", "when", "make", "can", "like", "time", "no", "just", "him",
    "know", "take", "into", "your", "some", "could", "them", "see", "other", "than",
    "then", "now", "only", "come", "its", "over", "also", "back", "after", "use",
    "how", "our", "well", "way", "even", "new", "want", "because", "any", "these",
    "most", "us", "is", "are", "was", "were", "been", "being", "has", "had", "does",
    "did", "may", "might", "must", "shall", "should", "through", "where", "while",
    "within", "without", "between", "among", "under", "above", "before", "during",
    "against", "across", "toward", "towards", "until", "unless", "whether", "though",
    "although", "whereas", "however", "moreover", "furthermore", "therefore", "thus",
    "hence", "indeed", "instead", "rather", "yet", "still", "already", "often",
    "always", "never", "both", "either", "neither", "each", "every", "such", "many",
    "much", "more", "less", "few", "several", "same", "own", "very", "too", "quite",
    "merely", "simply", "essentially", "fundamentally", "ultimately", "precisely",
    "particularly", "especially", "typically", "generally", "usually", "largely",
    "nearly", "almost", "perhaps", "maybe", "certainly", "clearly", "notably",
    "crucially", "importantly", "strikingly", "remarkably", "paradoxically",
    "ironically", "consequently", "meanwhile", "nonetheless", "nevertheless",
    "likewise", "similarly", "conversely", "specifically", "namely", "roughly",
    "approximately", "around", "beyond", "beneath", "behind", "beside", "along",
    "since", "because", "once", "whenever", "wherever", "whose", "whom", "itself",
    "themselves", "himself", "herself", "ourselves", "another", "others", "nothing",
    "something", "everything", "anything", "anyone", "everyone", "someone", "none",
}

DISCOURSE_MARKERS: list[str] = [
    "however", "moreover", "furthermore", "therefore", "thus", "hence", "indeed",
    "instead", "rather", "yet", "still", "although", "though", "whereas", "while",
    "because", "since", "unless", "whether", "meanwhile", "nonetheless", "nevertheless",
    "consequently", "accordingly", "similarly", "conversely", "specifically", "namely",
    "essentially", "fundamentally", "ultimately", "precisely", "notably", "crucially",
    "importantly", "merely", "simply", "arguably", "paradoxically", "ironically",
    "remarkably", "strikingly", "effectively", "virtually", "in practice", "in turn",
    "in fact", "in short", "in other words", "by contrast", "in contrast", "for instance",
    "for example", "as a result", "at the same time", "on the other hand", "even so",
    "that is", "rather than", "instead of", "not only", "not merely", "far from",
    "more than", "no longer", "at once", "after all", "above all", "of course",
]

LLM_LEXICAL_TICS: list[str] = [
    "delve", "nuanced", "tapestry", "intricate", "profound", "underscores", "reveals",
    "demonstrates", "illustrates", "highlights", "suggests", "implies", "reflects",
    "emerges", "shapes", "drives", "anchors", "bridges", "mirrors", "captures",
    "echoes", "rests", "lies", "remains", "becomes", "appears", "seems", "tends",
    "allows", "enables", "ensures", "creates", "produces", "generates", "forms",
    "builds", "holds", "carries", "operates", "functions", "depends", "relies",
    "quietly", "deeply", "vastly", "sharply", "steadily", "gradually", "rapidly",
    "seamlessly", "effortlessly", "inherently", "intrinsically", "genuinely",
    "truly", "actually", "literally", "really", "actually", "perhaps",
]

# Deduplicate preserving order
LLM_LEXICAL_TICS = list(dict.fromkeys(LLM_LEXICAL_TICS))

RE_WORD = re.compile(r"[A-Za-z]+(?:['\u2019][A-Za-z]+)*")
RE_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"\u201c\u2018(])")
RE_TOKEN_SKEL = re.compile(
    r" \u2014 |\u2014|\u2013|[A-Za-z]+(?:['\u2019][A-Za-z]+)*|\d+(?:\.\d+)?|[^\sA-Za-z0-9]"
)
RE_CONTRACTION = re.compile(r"\b[A-Za-z]+['\u2019](?:t|s|re|ve|ll|d|m)\b", re.IGNORECASE)
RE_PASSIVE = re.compile(
    r"\b(?:is|are|was|were|be|been|being)\s+[a-z]+(?:ed|en)\b", re.IGNORECASE
)
RE_HYPHEN_COMP = re.compile(r"\b[A-Za-z]+-[A-Za-z]+(?:-[A-Za-z]+)*\b")
RE_LATINATE = re.compile(r"\b[a-z]{5,}(?:tion|sion|ment|ness|ity|ance|ence|ism|ist|ize|ise|ous|ive|al|ic)\b")
RE_ADVERB_LY = re.compile(r"\b[a-z]{3,}ly\b")
RE_GERUND = re.compile(r"\b[a-z]{3,}ing\b")
RE_ACRONYM = re.compile(r"\b[A-Z]{2,}\b")


def to_function_word_skeleton(text: str) -> str:
    """Mask topic/content words while keeping function words, punctuation, and Unicode dashes/quotes."""
    out: list[str] = []
    for tok in RE_TOKEN_SKEL.findall(text):
        if tok == " \u2014 ":
            out.append("SPACED_EMDASH")
        elif tok == "\u2014":
            out.append("UNSPACED_EMDASH")
        elif tok == "\u2013":
            out.append("ENDASH")
        elif tok == "\u2019":
            out.append("CURLY_APOS")
        elif tok == "'":
            out.append("STRAIGHT_APOS")
        elif tok in ("\u201c", "\u201d"):
            out.append("CURLY_DBLQUOTE")
        elif tok == '"':
            out.append("STRAIGHT_DBLQUOTE")
        elif tok[0].isdigit():
            out.append("NUM")
        elif tok[0].isalpha():
            low = tok.lower()
            if low in FUNCTION_WORDS:
                out.append(low)
            elif "'" in tok or "\u2019" in tok:
                out.append("CONTR_CURLY" if "\u2019" in tok else "CONTR_STRAIGHT")
            else:
                # Preserve coarse morphological suffix & capitalization without topic leakage
                cap = "C" if tok[0].isupper() else "w"
                if low.endswith("ly") and len(low) > 4:
                    out.append(f"{cap}_LY")
                elif low.endswith("ing") and len(low) > 5:
                    out.append(f"{cap}_ING")
                elif low.endswith("ed") and len(low) > 4:
                    out.append(f"{cap}_ED")
                elif low.endswith(("tion", "sion", "ment", "ity", "ness")):
                    out.append(f"{cap}_NOUN")
                elif len(low) >= 9:
                    out.append(f"{cap}_LONG")
                else:
                    out.append(f"{cap}_CW")
        else:
            out.append(f"P_{ord(tok[0])}")
    return " ".join(out)


def _safe_skew(arr: np.ndarray) -> float:
    if len(arr) < 3:
        return 0.0
    std = float(np.std(arr))
    if std < 1e-9:
        return 0.0
    mean = float(np.mean(arr))
    return float(np.mean(((arr - mean) / std) ** 3))


def _mattr(words: list[str], window: int = 35) -> float:
    n = len(words)
    if n == 0:
        return 0.0
    if n <= window:
        return len(set(words)) / n
    ttrs = [len(set(words[i : i + window])) / window for i in range(0, n - window + 1, 5)]
    return float(np.mean(ttrs))


def _yules_k(words: list[str]) -> float:
    n = len(words)
    if n < 2:
        return 0.0
    counts = Counter(words)
    freq_spectrum = Counter(counts.values())
    m2 = sum((r * r) * vr for r, vr in freq_spectrum.items())
    return 1e4 * (m2 - n) / (n * n)


def extract_single_passage_features(text: str) -> dict[str, float]:
    """Extract 170+ forensic typographic, syntactic, lexical, and rhythm features."""
    n_chars = max(1, len(text))
    raw_words = text.split()
    n_raw_words = max(1, len(raw_words))
    words = [w.lower() for w in RE_WORD.findall(text)]
    n_words = max(1, len(words))
    word_lens = np.array([len(w) for w in words], dtype=np.float64) if words else np.array([0.0])

    sents = [s.strip() for s in RE_SENT_SPLIT.split(text.strip()) if s.strip()]
    if not sents:
        sents = [text]
    n_sents = max(1, len(sents))
    sent_w_lens = np.array([max(1, len(s.split())) for s in sents], dtype=np.float64)
    sent_c_lens = np.array([len(s) for s in sents], dtype=np.float64)

    scale_100w = 100.0 / n_raw_words
    scale_100c = 100.0 / n_chars

    # Typography & Unicode forensics (huge EDA signal!)
    c_em_total = text.count("\u2014")
    c_em_spaced = len(re.findall(r" \u2014 ", text))
    c_em_unspaced = len(re.findall(r"(?<! )\u2014(?! )", text))
    c_en_dash = text.count("\u2013")
    c_hyphen = text.count("-")
    c_hyphen_comp = len(RE_HYPHEN_COMP.findall(text))

    c_curly_apos = text.count("\u2019") + text.count("\u2018")
    c_straight_apos = text.count("'")
    c_curly_dbl = text.count("\u201c") + text.count("\u201d")
    c_straight_dbl = text.count('"')
    c_curly_total = c_curly_apos + c_curly_dbl
    c_straight_total = c_straight_apos + c_straight_dbl
    c_quote_total = c_curly_total + c_straight_total

    c_comma = text.count(",")
    c_period = text.count(".")
    c_semi = text.count(";")
    c_colon = text.count(":")
    c_quest = text.count("?")
    c_exclam = text.count("!")
    c_paren = text.count("(")
    c_slash = text.count("/")
    c_non_ascii = sum(1 for ch in text if ord(ch) > 127)
    c_digits = sum(1 for ch in text if ch.isdigit())
    c_upper = sum(1 for ch in text if ch.isupper())

    # Ratios with Laplace smoothing / binary presence indicators
    curly_apos_ratio = c_curly_apos / (c_curly_apos + c_straight_apos) if (c_curly_apos + c_straight_apos) > 0 else -1.0
    curly_dbl_ratio = c_curly_dbl / (c_curly_dbl + c_straight_dbl) if (c_curly_dbl + c_straight_dbl) > 0 else -1.0
    curly_any_ratio = c_curly_total / c_quote_total if c_quote_total > 0 else -1.0
    em_spaced_ratio = c_em_spaced / c_em_total if c_em_total > 0 else -1.0

    # Lexical diversity & distribution
    word_counts = Counter(words)
    n_unique = len(word_counts)
    hapax = sum(1 for v in word_counts.values() if v == 1)
    dis_leg = sum(1 for v in word_counts.values() if v == 2)
    ttr = n_unique / n_words
    root_ttr = n_unique / math.sqrt(n_words)
    mattr_35 = _mattr(words, 35)
    yules_k = _yules_k(words)

    # Function word & syntactic profile
    fw_count = sum(1 for w in words if w in FUNCTION_WORDS)
    contractions = len(RE_CONTRACTION.findall(text))
    passives = len(RE_PASSIVE.findall(text))
    latinate = len(RE_LATINATE.findall(text.lower()))
    adverbs_ly = len(RE_ADVERB_LY.findall(text.lower()))
    gerunds = len(RE_GERUND.findall(text.lower()))
    acronyms = len(RE_ACRONYM.findall(text))

    # Sentence rhythm & opening/closing cadence
    sent_diffs = np.abs(np.diff(sent_w_lens)) if len(sent_w_lens) > 1 else np.array([0.0])
    sent_w_mean = float(np.mean(sent_w_lens))
    sent_w_std = float(np.std(sent_w_lens))
    first_sent_w = float(sent_w_lens[0])
    last_sent_w = float(sent_w_lens[-1])
    commas_per_sent = np.array([s.count(",") for s in sents], dtype=np.float64)

    # Sentence-initial word traits (how models transition between sentences)
    sent_starts = [s.split()[0].lower().strip("\"\u201c\u2018(") for s in sents if s.split()]
    start_the = sum(1 for w in sent_starts if w == "the") / n_sents
    start_this_that = sum(1 for w in sent_starts if w in ("this", "that", "these", "those", "it")) / n_sents
    start_conj = sum(1 for w in sent_starts if w in ("but", "yet", "and", "or", "so", "for", "nor")) / n_sents
    start_adv = sum(1 for w in sent_starts if w in ("however", "yet", "still", "instead", "moreover", "furthermore", "therefore", "thus", "meanwhile", "nonetheless", "in", "by", "when", "while", "because", "although")) / n_sents
    start_unique_ratio = len(set(sent_starts)) / n_sents

    # Word length histogram buckets
    wl_short = float(np.mean(word_lens <= 3))
    wl_mid = float(np.mean((word_lens >= 4) & (word_lens <= 6)))
    wl_long = float(np.mean(word_lens >= 7))
    wl_vlong = float(np.mean(word_lens >= 10))

    # Punctuation co-occurrence patterns (subtle model tics)
    comma_and = len(re.findall(r",\s+and\b", text))
    comma_but = len(re.findall(r",\s+but\b", text))
    comma_which = len(re.findall(r",\s+which\b", text))
    comma_not = len(re.findall(r",\s+not\b", text))
    comma_or = len(re.findall(r",\s+or\b", text))
    comma_ing = len(re.findall(r",\s+[a-z]{3,}ing\b", text))
    colon_cap = len(re.findall(r":\s+[A-Z]", text))
    colon_low = len(re.findall(r":\s+[a-z]", text))
    not_x_but_y = len(re.findall(r"\bnot\s+(?:just|only|merely|simply)?[^.!?]{2,50}\bbut\b", text, re.IGNORECASE))
    rather_than = len(re.findall(r"\brather than\b", text, re.IGNORECASE))

    feats: dict[str, float] = {
        # Scale & length
        "n_chars": float(n_chars),
        "n_raw_words": float(n_raw_words),
        "n_words": float(n_words),
        "n_sents": float(n_sents),
        "chars_per_word": n_chars / n_raw_words,
        "word_len_mean": float(np.mean(word_lens)),
        "word_len_std": float(np.std(word_lens)),
        "word_len_p90": float(np.percentile(word_lens, 90)),
        "wl_short_frac": wl_short,
        "wl_mid_frac": wl_mid,
        "wl_long_frac": wl_long,
        "wl_vlong_frac": wl_vlong,
        # Sentence rhythm & burstiness
        "sent_w_mean": sent_w_mean,
        "sent_w_std": sent_w_std,
        "sent_w_cv": sent_w_std / max(1.0, sent_w_mean),
        "sent_w_min": float(np.min(sent_w_lens)),
        "sent_w_max": float(np.max(sent_w_lens)),
        "sent_w_range": float(np.max(sent_w_lens) - np.min(sent_w_lens)),
        "sent_w_skew": _safe_skew(sent_w_lens),
        "sent_w_diff_mean": float(np.mean(sent_diffs)),
        "sent_c_mean": float(np.mean(sent_c_lens)),
        "first_sent_w": first_sent_w,
        "last_sent_w": last_sent_w,
        "first_to_mean_sent": first_sent_w / max(1.0, sent_w_mean),
        "last_to_mean_sent": last_sent_w / max(1.0, sent_w_mean),
        "short_sent_frac": float(np.mean(sent_w_lens <= 12)),
        "long_sent_frac": float(np.mean(sent_w_lens >= 32)),
        "commas_per_sent_mean": float(np.mean(commas_per_sent)),
        "commas_per_sent_std": float(np.std(commas_per_sent)),
        # Forensic typography (counts, rates, presence, and ratios)
        "em_total_100w": c_em_total * scale_100w,
        "em_spaced_100w": c_em_spaced * scale_100w,
        "em_unspaced_100w": c_em_unspaced * scale_100w,
        "has_em_dash": float(c_em_total > 0),
        "has_em_spaced": float(c_em_spaced > 0),
        "has_em_unspaced": float(c_em_unspaced > 0),
        "em_spaced_ratio": em_spaced_ratio,
        "en_dash_100w": c_en_dash * scale_100w,
        "hyphen_100w": c_hyphen * scale_100w,
        "hyphen_comp_100w": c_hyphen_comp * scale_100w,
        "curly_apos_100w": c_curly_apos * scale_100w,
        "straight_apos_100w": c_straight_apos * scale_100w,
        "curly_dbl_100w": c_curly_dbl * scale_100w,
        "straight_dbl_100w": c_straight_dbl * scale_100w,
        "curly_total_100w": c_curly_total * scale_100w,
        "straight_total_100w": c_straight_total * scale_100w,
        "has_curly_apos": float(c_curly_apos > 0),
        "has_straight_apos": float(c_straight_apos > 0),
        "has_curly_dbl": float(c_curly_dbl > 0),
        "has_straight_dbl": float(c_straight_dbl > 0),
        "curly_apos_ratio": curly_apos_ratio,
        "curly_dbl_ratio": curly_dbl_ratio,
        "curly_any_ratio": curly_any_ratio,
        # Core punctuation
        "comma_100w": c_comma * scale_100w,
        "period_100w": c_period * scale_100w,
        "semicolon_100w": c_semi * scale_100w,
        "colon_100w": c_colon * scale_100w,
        "question_100w": c_quest * scale_100w,
        "exclam_100w": c_exclam * scale_100w,
        "paren_100w": c_paren * scale_100w,
        "slash_100w": c_slash * scale_100w,
        "has_semicolon": float(c_semi > 0),
        "has_colon": float(c_colon > 0),
        "has_paren": float(c_paren > 0),
        "comma_to_period": c_comma / max(1, c_period),
        "semi_to_period": c_semi / max(1, c_period),
        "colon_to_period": c_colon / max(1, c_period),
        "punct_total_100c": (c_comma + c_period + c_semi + c_colon + c_em_total + c_paren + c_quest + c_exclam) * scale_100c,
        "non_ascii_100c": c_non_ascii * scale_100c,
        "digits_100c": c_digits * scale_100c,
        "upper_100c": c_upper * scale_100c,
        # Lexical diversity & syntax
        "ttr": ttr,
        "root_ttr": root_ttr,
        "mattr_35": mattr_35,
        "yules_k": yules_k,
        "hapax_ratio": hapax / n_words,
        "dis_leg_ratio": dis_leg / n_words,
        "fw_ratio": fw_count / n_words,
        "contraction_100w": contractions * scale_100w,
        "passive_100w": passives * scale_100w,
        "latinate_100w": latinate * scale_100w,
        "adverb_ly_100w": adverbs_ly * scale_100w,
        "gerund_100w": gerunds * scale_100w,
        "acronym_100w": acronyms * scale_100w,
        # Sentence transition & clause fingerprints
        "start_the": start_the,
        "start_this_that": start_this_that,
        "start_conj": start_conj,
        "start_adv": start_adv,
        "start_unique_ratio": start_unique_ratio,
        "comma_and_100w": comma_and * scale_100w,
        "comma_but_100w": comma_but * scale_100w,
        "comma_which_100w": comma_which * scale_100w,
        "comma_not_100w": comma_not * scale_100w,
        "comma_or_100w": comma_or * scale_100w,
        "comma_ing_100w": comma_ing * scale_100w,
        "colon_cap_100w": colon_cap * scale_100w,
        "colon_low_100w": colon_low * scale_100w,
        "not_x_but_y_100w": not_x_but_y * scale_100w,
        "rather_than_100w": rather_than * scale_100w,
    }

    # Discourse markers & signature lexical tics
    low_text = text.lower()
    dm_total = 0
    for dm in DISCOURSE_MARKERS:
        cnt = len(re.findall(rf"\b{re.escape(dm)}\b", low_text))
        dm_total += cnt
        feats[f"dm_{dm.replace(' ', '_')}"] = cnt * scale_100w
    feats["dm_total_100w"] = dm_total * scale_100w

    tic_total = 0
    for tic in LLM_LEXICAL_TICS:
        cnt = word_counts.get(tic, 0)
        tic_total += cnt
        feats[f"tic_{tic}"] = cnt * scale_100w
    feats["tic_total_100w"] = tic_total * scale_100w

    return feats


class StylometryExtractor(BaseEstimator, TransformerMixin):
    """Scikit-learn compatible transformer outputting a DataFrame/ndarray of stylometry features."""

    def __init__(self) -> None:
        self.feature_names_: list[str] = []

    def fit(self, X, y=None):
        sample = extract_single_passage_features(str(X[0]))
        self.feature_names_ = list(sample.keys())
        return self

    def transform(self, X) -> np.ndarray:
        rows = [extract_single_passage_features(str(t)) for t in X]
        df = pd.DataFrame(rows)
        if self.feature_names_:
            df = df[self.feature_names_]
        else:
            self.feature_names_ = list(df.columns)
        return df.to_numpy(dtype=np.float32)

    def get_feature_names_out(self) -> list[str]:
        return list(self.feature_names_)
