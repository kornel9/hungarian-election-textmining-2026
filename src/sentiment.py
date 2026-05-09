"""B1: Document-level polarity ensemble.

CPU-tractable design:
  - Two complementary multilingual XLM-R models (config-controlled).
  - Each doc is split into ~max_length-token chunks; per-chunk softmax is
    averaged into a single 3-class distribution per (doc, model).
  - Ensemble = mean of the two per-doc distributions.
  - Continuous sentiment score in [-1, +1]: E[label] with neg=-1, neu=0, pos=+1.

Env workarounds for Anaconda + torch 2.2.2 + transformers 4.46 on Windows:
  - PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python  (sentencepiece pb2 issue)
  - KMP_DUPLICATE_LIB_OK=TRUE                      (Anaconda libomp conflict)
  - use_fast=False on tokenizer                    (fast tokenizer conversion fails)

Used by:
  notebooks/02_sentiment_doc_level.ipynb (B1) → data_clean/sentiment_doc.csv
  src/absa.py                                  (B2) — sentence-level scoring
"""
from __future__ import annotations

import os

os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import time
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.config import CFG

LABELS_3 = ["negative", "neutral", "positive"]
LABEL_VAL = np.array([-1.0, 0.0, 1.0])


@dataclass
class Predictor:
    name: str
    tokenizer: object
    model: object
    label_map: list[str]

    @staticmethod
    def load(model_id: str, device: str = "cpu") -> "Predictor":
        tok = AutoTokenizer.from_pretrained(model_id, use_fast=False)
        mdl = AutoModelForSequenceClassification.from_pretrained(model_id)
        mdl.eval()
        if device == "cuda" and torch.cuda.is_available():
            mdl = mdl.to("cuda")
        labels = [
            mdl.config.id2label[i].lower() for i in range(mdl.config.num_labels)
        ]
        return Predictor(name=model_id, tokenizer=tok, model=mdl, label_map=labels)

    def to_3class(self, probs: np.ndarray) -> np.ndarray:
        """Project the model's native label set onto [neg, neu, pos].

        Handles three label schemes:
          - 3-class semantic: {negative, neutral, positive} (Cardiff)
          - 5-class HTS5: LABEL_0..LABEL_4 with 0,1=neg, 2=neu, 3,4=pos (NYTK)
          - Generic LABEL_N for arbitrary N
        """
        out = np.zeros(3, dtype=float)
        n = len(self.label_map)
        for i, lbl in enumerate(self.label_map):
            l = lbl.lower()
            if "neg" in l or l == "strongly_negative":
                out[0] += probs[i]
            elif "neu" in l:
                out[1] += probs[i]
            elif "pos" in l or l == "strongly_positive":
                out[2] += probs[i]
            elif l.startswith("label_"):
                idx = int(l.split("_", 1)[1])
                if n == 5:
                    if idx <= 1:
                        out[0] += probs[i]
                    elif idx == 2:
                        out[1] += probs[i]
                    else:
                        out[2] += probs[i]
                elif n == 3:
                    out[idx] += probs[i]
                else:
                    out[1] += probs[i]
            else:
                out[1] += probs[i]
        s = out.sum()
        return out / s if s > 0 else np.array([1 / 3, 1 / 3, 1 / 3])


def _chunk_text(text: str, tok, max_length: int = 512, max_chunks: int = 5) -> list[str]:
    """Sample up to `max_chunks` evenly-spaced word windows from the doc.

    For very long docs (Lázárinfó avg 17,878 words) running every chunk is
    intractable on CPU. Five evenly-spaced ~360-word windows capture the doc's
    overall sentiment well enough for daily-aggregate downstream use.
    """
    if not isinstance(text, str) or not text:
        return [""]
    words = text.split()
    n = len(words)
    if not n:
        return [""]
    chunk_words = max(40, int(max_length * 0.7))
    if n <= chunk_words:
        return [text]
    if n <= chunk_words * max_chunks:
        return [
            " ".join(words[i:i + chunk_words])
            for i in range(0, n, chunk_words)
        ]
    starts = np.linspace(0, n - chunk_words, max_chunks, dtype=int)
    return [" ".join(words[s:s + chunk_words]) for s in starts]


@torch.no_grad()
def _predict_batch(predictor: Predictor, texts: list[str], device: str,
                   max_length: int = 512) -> np.ndarray:
    enc = predictor.tokenizer(
        texts, padding=True, truncation=True, max_length=max_length,
        return_tensors="pt",
    )
    if device == "cuda" and torch.cuda.is_available():
        enc = {k: v.to("cuda") for k, v in enc.items()}
    logits = predictor.model(**enc).logits.detach().cpu().numpy()
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def predict_docs(
    docs: pd.DataFrame,
    text_col: str = "text_clean",
    id_col: str = "doc_id",
    batch_size: int = 8,
    max_length: int = 512,
    progress_every: int = 50,
) -> pd.DataFrame:
    """Run the configured ensemble over a DataFrame of documents.

    Returns one row per doc:
        doc_id, p_neg_a, p_neu_a, p_pos_a, score_a,
                p_neg_b, p_neu_b, p_pos_b, score_b,
                p_neg, p_neu, p_pos, score_ensemble
    """
    device = CFG["device"]
    pa = Predictor.load(CFG["sentiment_model_a"], device=device)
    pb = Predictor.load(CFG["sentiment_model_b"], device=device)

    rows = []
    n = len(docs)
    t0 = time.time()
    for i, (idx, doc) in enumerate(docs.iterrows()):
        text = doc.get(text_col) or ""
        chunks = _chunk_text(text, pa.tokenizer, max_length=max_length)
        # Predictor A
        chunk_probs_a = []
        for j in range(0, len(chunks), batch_size):
            p = _predict_batch(pa, chunks[j:j + batch_size], device, max_length)
            chunk_probs_a.append(p)
        a_probs = np.concatenate(chunk_probs_a, axis=0).mean(axis=0)
        a_3 = pa.to_3class(a_probs)
        # Predictor B
        chunk_probs_b = []
        for j in range(0, len(chunks), batch_size):
            p = _predict_batch(pb, chunks[j:j + batch_size], device, max_length)
            chunk_probs_b.append(p)
        b_probs = np.concatenate(chunk_probs_b, axis=0).mean(axis=0)
        b_3 = pb.to_3class(b_probs)
        ens_3 = (a_3 + b_3) / 2.0
        rows.append({
            id_col: doc[id_col],
            "p_neg_a": a_3[0], "p_neu_a": a_3[1], "p_pos_a": a_3[2],
            "score_a": float(a_3 @ LABEL_VAL),
            "p_neg_b": b_3[0], "p_neu_b": b_3[1], "p_pos_b": b_3[2],
            "score_b": float(b_3 @ LABEL_VAL),
            "p_neg": ens_3[0], "p_neu": ens_3[1], "p_pos": ens_3[2],
            "score_ensemble": float(ens_3 @ LABEL_VAL),
            "n_chunks": len(chunks),
        })
        if (i + 1) % progress_every == 0 or (i + 1) == n:
            elapsed = time.time() - t0
            rate = (i + 1) / max(elapsed, 1e-6)
            eta = (n - (i + 1)) / max(rate, 1e-6)
            print(f"  [{i + 1}/{n}] elapsed={elapsed:.0f}s rate={rate:.2f}/s "
                  f"eta={eta:.0f}s ({eta / 60:.1f}min)")
    return pd.DataFrame(rows)


def predict_sentences(
    sentences: list[str],
    predictor_id: str = "a",
    batch_size: int = 16,
    max_length: int = 256,
) -> np.ndarray:
    """Lower-level helper for ABSA — returns 3-class probs for a list of sentences."""
    device = CFG["device"]
    model_id = CFG["sentiment_model_a"] if predictor_id == "a" else CFG["sentiment_model_b"]
    pred = Predictor.load(model_id, device=device)
    out = []
    for i in range(0, len(sentences), batch_size):
        batch = sentences[i:i + batch_size]
        if not batch:
            continue
        probs = _predict_batch(pred, batch, device, max_length)
        proj = np.array([pred.to_3class(p) for p in probs])
        out.append(proj)
    return np.concatenate(out, axis=0) if out else np.zeros((0, 3))
