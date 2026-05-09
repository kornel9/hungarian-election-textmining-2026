"""C2 — Topic-label refresh without re-embedding.

Re-derives topic top-terms using a fresh vectorizer (extra stopwords,
bigrams, English fillers) and applies hand-curated semantic labels for the
14 substantive topics. Filler topics (greetings, weather, ads, footers) get
marked LABEL_FILLER so figures can drop them.

Reads:  data_clean/topics_chunks.csv  (chunk_idx → topic)
        data_clean/corpus_master.csv  (re-derive chunk texts on the fly)
        src/topics.py:_doc_chunks      (deterministic chunking, same as build)
Writes: data_clean/topics_meta.csv     (new labels + top_terms)

Does NOT re-embed or re-cluster. Labels-only refresh, ~30 sec.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src.paths import DATA_CLEAN
from src.topics import _doc_chunks


HU_STOPS_EXTENDED = [
    # original HU singletons
    "a","az","és","is","hogy","nem","de","ezt","ez","azt","mi","mit","ők","őt",
    "én","te","ti","csak","már","még","ahol","amit","amely","aki","amikor",
    "valami","valaki","minden","semmi","mind","mindig","soha","nagyon","meg",
    "fel","le","be","ki","át","el","oda","ide","fog","lesz","volt","van","vannak",
    "voltam","voltunk","leszek","leszünk","kell","kellett","kellene","azon","ezen",
    "olyan","ilyen","mintha","mert","ha","vagy","vagyok","vagyunk","úgy","egy",
    "egyet","egyetlen","ott","itt","akkor","most","majd","mindenki",
    "kérem","köszönöm","sziasztok","hello","jó","napot","estét","csö",
    # new HU additions: speech-opening / closing boilerplate
    "helló","csókolom","szia","köszönjük","kívánok","órakor","óra","zene","taps",
    "számára","részére","tisztelt","hölgyeim","uraim","barátaim","jó estét",
    "isten áldja","áldjon","mindenkit","mindenkinek",
    # new bigrams (TfidfVectorizer with ngram_range covers these)
    "helló helló","jó napot","jó estét","szia mindenkinek",
    # English contamination from quoted Trump / international news
    "the","to","of","and","in","is","for","on","that","this","with","at","by",
    "from","or","as","be","are","was","were",
]


SUBSTANTIVE_LABELS = {
    0:  "Russia–Ukraine war and foreign policy",
    2:  "Tisza Party machinery (DPK / digital-citizen circles)",
    3:  "Local elections and mayoral races",
    4:  "Public spending — Budapest budget",
    6:  "EU- and state-funded investments",
    7:  "Healthcare system and hospitals",
    8:  "European Union — EP / NATO",
    10: "Pensions (13th / 14th month)",
    12: "Police, crime and judiciary",
    13: "US politics — Trump / Venezuela",
    15: "Transport infrastructure (Lázár portfolio)",
    16: "Samsung Göd battery plant",
    18: "Education and child welfare",
    5:  "Rally call-to-action (MP campaign)",
}

FILLER_LABELS = {
    -1: "LABEL_FILLER outlier bucket",
    1:  "LABEL_FILLER greetings / openings",
    9:  "LABEL_FILLER weather (off-topic news)",
    11: "LABEL_FILLER medical product placements",
    14: "LABEL_FILLER entertainment / celebrity",
    17: "LABEL_FILLER Origo footer boilerplate",
    19: "LABEL_FILLER Krasznahorkai / Nobel literature",
    20: "LABEL_FILLER culture / museum / calendar",
    21: "LABEL_FILLER Easter / spring calendar",
    22: "LABEL_FILLER TV ratings / film reviews",
    23: "LABEL_FILLER bread / cooking contest",
}


def reconstruct_chunk_texts() -> list[str]:
    """Re-run the same _doc_chunks logic used at build time so chunk_idx aligns."""
    corpus = pd.read_csv(DATA_CLEAN / "corpus_master.csv")
    use = corpus[corpus["is_usable"]].copy()
    use["text_clean"] = use["text_clean"].fillna("").astype(str)
    chunks = []
    for _, r in use.iterrows():
        for c in _doc_chunks(r["text_clean"]):
            chunks.append(c)
    return chunks


def derive_top_terms(chunks_df: pd.DataFrame, top_n: int = 10) -> dict[int, list[str]]:
    """For each topic, run TfidfVectorizer on concatenated topic-chunks vs other
    topics to surface the most distinctive terms."""
    by_topic = defaultdict(list)
    for _, r in chunks_df.iterrows():
        by_topic[int(r["topic"])].append(r["chunk_text"])
    topic_ids = sorted(by_topic.keys())
    docs = [" ".join(by_topic[t]) for t in topic_ids]

    vec = TfidfVectorizer(
        stop_words=HU_STOPS_EXTENDED,
        min_df=2, max_df=0.85,
        ngram_range=(1, 2),
        max_features=8000,
    )
    X = vec.fit_transform(docs)
    vocab = np.array(vec.get_feature_names_out())
    out = {}
    for i, topic_id in enumerate(topic_ids):
        row = X[i].toarray().ravel()
        top_idx = row.argsort()[::-1][:top_n]
        out[topic_id] = [vocab[j] for j in top_idx if row[j] > 0]
    return out


def main():
    print("loading chunks_df + reconstructing chunk_text ...", flush=True)
    chunks_df = pd.read_csv(DATA_CLEAN / "topics_chunks.csv")
    texts = reconstruct_chunk_texts()
    if len(texts) != len(chunks_df):
        raise SystemExit(
            f"chunk count mismatch: re-derived {len(texts)} vs cached "
            f"{len(chunks_df)}. Did corpus_master.csv change after BERTopic ran?"
        )
    chunks_df["chunk_text"] = texts
    print(f"chunks: {len(chunks_df)}, topics: {chunks_df['topic'].nunique()}",
          flush=True)

    print("deriving fresh top-terms via TfidfVectorizer ...", flush=True)
    top_terms = derive_top_terms(chunks_df, top_n=10)

    label_map = {**SUBSTANTIVE_LABELS, **FILLER_LABELS}
    rows = []
    counts = chunks_df["topic"].value_counts().sort_index()
    for topic_id in sorted(top_terms.keys()):
        terms = top_terms[topic_id]
        # If we have a hand-curated label, use it; otherwise auto-stub
        if topic_id in label_map:
            lbl = label_map[topic_id]
        else:
            lbl = f"{topic_id}_" + "_".join(terms[:3])
        rows.append({
            "topic_id": topic_id,
            "count_chunks": int(counts.get(topic_id, 0)),
            "label": lbl,
            "is_filler": "LABEL_FILLER" in lbl,
            "top_terms": ", ".join(terms),
        })
    out = pd.DataFrame(rows).sort_values("topic_id").reset_index(drop=True)
    out_path = DATA_CLEAN / "topics_meta.csv"
    out.to_csv(out_path, index=False, quoting=csv.QUOTE_MINIMAL,
               lineterminator="\n", encoding="utf-8")

    # Also refresh topics_doc.csv so the label column matches
    docs_top = pd.read_csv(DATA_CLEAN / "topics_doc.csv")
    docs_top["top_topic_label"] = docs_top["top_topic"].map(
        dict(zip(out["topic_id"], out["label"]))
    )
    docs_top.to_csv(DATA_CLEAN / "topics_doc.csv", index=False,
                    quoting=csv.QUOTE_MINIMAL, lineterminator="\n",
                    encoding="utf-8")

    print(f"\nwrote {out_path}")
    print("\n=== final labels ===")
    print(out[["topic_id", "count_chunks", "is_filler", "label"]].to_string(index=False))


if __name__ == "__main__":
    main()
