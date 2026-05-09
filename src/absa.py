"""B2: Aspect-Based Sentiment Analysis.

Targets two collapsed political aspects:
    fidesz_orban : Fidesz/KDNP party + Viktor Orbán
    tisza_mp     : Tisza Party + Magyar Péter

(Person and party are collapsed because in 2025–26 Hungarian politics they
are functionally inseparable in sentiment terms — Orbán *is* Fidesz, Magyar
Péter *is* Tisza. Splitting wastes ~50% compute for ~10% additional signal.
"Neutral" is implicit in scores near zero, so it is not a separate aspect.)

Approach:
    1. huSpaCy sentence segmentation (`hu_core_news_md`).
    2. Per-sentence aspect detection via case-insensitive regex on the original
       text, with patterns that tolerate Hungarian morphology
       (e.g. r'\\borb[áa]n\\w*' catches orbán, orbánnal, orbánék).
    3. Run the sentiment ensemble (src.sentiment.predict_sentences) on the pool
       of aspect-mentioning sentences and average per (doc, aspect).
    4. Per-doc per-aspect score = mean of sentence-level continuous scores
       (in [-1, +1]). NaN if no sentence in the doc mentions the aspect.

Known noise: \\btisza\\w* matches the Tisza river and Tiszaújváros (town).
Estimated FP rate < 5% in this political-news corpus; we accept it.

Reads:  data_clean/corpus_master.csv
Writes: data_clean/absa_doc.csv
        Columns: doc_id, score_fidesz_orban, score_tisza_mp,
                 n_sent_fidesz_orban, n_sent_tisza_mp, n_sentences
"""
from __future__ import annotations

import os
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import re
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

ASPECTS = ["fidesz_orban", "tisza_mp"]

# Lowercased patterns. \w covers Unicode word chars in Python re module.
# Each aspect collapses party + leader into a single sentiment target.
ASPECT_PATTERNS = {
    "fidesz_orban": re.compile(
        r"\bfidesz\w*|\borb[áa]n\w*|\bkdnp\w*",
        re.IGNORECASE | re.UNICODE,
    ),
    "tisza_mp": re.compile(
        r"\btisza\w*|\bmagyar\s+p[ée]ter\w*|\bp[ée]ter\s+magyar\w*",
        re.IGNORECASE | re.UNICODE,
    ),
}


def detect_aspects(sentence: str) -> dict[str, bool]:
    s = sentence or ""
    return {a: bool(p.search(s)) for a, p in ASPECT_PATTERNS.items()}


@dataclass
class SegResult:
    doc_id: str
    sentences: list[str]
    aspect_indices: dict[str, list[int]]


def segment_doc(doc_id: str, text: str, nlp) -> SegResult:
    if not isinstance(text, str) or not text.strip():
        return SegResult(doc_id=doc_id, sentences=[], aspect_indices={a: [] for a in ASPECTS})
    text = text[:200_000]
    doc = nlp(text)
    sentences = [s.text.strip() for s in doc.sents if s.text.strip()]
    idx = {a: [] for a in ASPECTS}
    for i, s in enumerate(sentences):
        for a, hit in detect_aspects(s).items():
            if hit:
                idx[a].append(i)
    return SegResult(doc_id=doc_id, sentences=sentences, aspect_indices=idx)


def score_aspects_for_doc(seg: SegResult, score_fn) -> dict:
    """Returns dict with score_<aspect> and n_sent_<aspect> per aspect."""
    row = {"doc_id": seg.doc_id, "n_sentences": len(seg.sentences)}
    for a in ASPECTS:
        idxs = seg.aspect_indices[a]
        n = len(idxs)
        row[f"n_sent_{a}"] = n
        if n == 0:
            row[f"score_{a}"] = np.nan
            continue
        sents = [seg.sentences[i] for i in idxs]
        try:
            scores = score_fn(sents)
        except Exception:
            row[f"score_{a}"] = np.nan
            continue
        row[f"score_{a}"] = float(np.nanmean(scores)) if len(scores) else np.nan
    return row


def make_score_fn():
    """Return a callable list[str] -> np.ndarray[float] using src.sentiment."""
    from src.sentiment import predict_sentences, LABEL_VAL

    def _score(sentences: list[str]) -> np.ndarray:
        if not sentences:
            return np.zeros(0)
        probs_a = predict_sentences(sentences, predictor_id="a", batch_size=16,
                                    max_length=256)
        probs_b = predict_sentences(sentences, predictor_id="b", batch_size=16,
                                    max_length=256)
        ens = (probs_a + probs_b) / 2.0
        return ens @ LABEL_VAL

    return _score


def load_huspacy():
    import spacy
    return spacy.load("hu_core_news_md")
