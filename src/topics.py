"""C1: BERTopic on the unified corpus with multilingual embedder.

Splits long docs into sentence/paragraph windows for embedding so topics are
sentence-grade rather than dominated by mega-docs (Lázárinfó). Aggregates back
to per-doc topic distributions.

Reads:  data_clean/corpus_master.csv
Writes: data_clean/topics_doc.csv         (doc_id, top_topic, top_topic_label, prob)
        data_clean/topics_meta.csv        (topic_id, label, top_terms, n_docs)
"""
from __future__ import annotations

import os
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import csv
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import CFG
from src.paths import DATA_CLEAN, SEED


def _doc_chunks(text: str, words_per_chunk: int = 150,
                max_chunks: int = 6) -> list[str]:
    if not isinstance(text, str) or not text.strip():
        return []
    w = text.split()
    n = len(w)
    if n <= words_per_chunk:
        return [text]
    if n <= words_per_chunk * max_chunks:
        return [" ".join(w[i:i + words_per_chunk])
                for i in range(0, n, words_per_chunk)]
    starts = np.linspace(0, n - words_per_chunk, max_chunks, dtype=int)
    return [" ".join(w[s:s + words_per_chunk]) for s in starts]


def fit_topics(corpus: pd.DataFrame, min_topic_size: int = 12,
                nr_topics: int | None = 25):
    from sentence_transformers import SentenceTransformer
    from bertopic import BERTopic
    from umap import UMAP
    from hdbscan import HDBSCAN
    from sklearn.feature_extraction.text import CountVectorizer

    use = corpus[corpus["is_usable"]].copy()
    use["text_clean"] = use["text_clean"].fillna("").astype(str)

    print(f"chunking {len(use)} docs...", flush=True)
    chunks: list[str] = []
    chunk_doc_ids: list[str] = []
    for _, r in use.iterrows():
        for c in _doc_chunks(r["text_clean"]):
            chunks.append(c)
            chunk_doc_ids.append(r["doc_id"])
    print(f"  total chunks: {len(chunks)}", flush=True)

    print("embedding ...", flush=True)
    embedder = SentenceTransformer(CFG["embed_model"])
    t0 = time.time()
    embeds = embedder.encode(chunks, batch_size=32, show_progress_bar=False,
                             convert_to_numpy=True, normalize_embeddings=True)
    print(f"  embeddings shape: {embeds.shape} ({time.time() - t0:.0f}s)", flush=True)

    print("clustering ...", flush=True)
    umap_model = UMAP(n_neighbors=15, n_components=5, min_dist=0.0,
                      metric="cosine", random_state=SEED, low_memory=True)
    hdb = HDBSCAN(min_cluster_size=min_topic_size, min_samples=5,
                  metric="euclidean", cluster_selection_method="leaf")
    # Hungarian stopword pre-filter on the c-TF-IDF representation step so
    # filler words (az, hogy, és, nem, ...) don't dominate topic labels.
    HU_STOPS = [
        "a","az","és","is","hogy","nem","de","ezt","ez","azt","mi","mit","ők","őt",
        "én","te","ti","mi","csak","már","még","ahol","amit","amely","aki","amikor",
        "valami","valaki","minden","semmi","mind","mindig","soha","nagyon","is","meg",
        "fel","le","be","ki","át","el","oda","ide","fog","lesz","volt","van","vannak",
        "voltam","voltunk","leszek","leszünk","kell","kellett","kellene","azon","ezen",
        "olyan","ilyen","mintha","mert","ha","vagy","vagyok","vagyunk","úgy","egy",
        "egyet","egyetlen","ott","itt","akkor","most","majd","mindenki","semmi",
        "kérem","köszönöm","sziasztok","hello","jó","napot","estét","csö",
    ]
    vectorizer = CountVectorizer(stop_words=HU_STOPS, min_df=3, max_df=0.6,
                                  ngram_range=(1, 2))
    topic_model = BERTopic(
        embedding_model=embedder, umap_model=umap_model, hdbscan_model=hdb,
        vectorizer_model=vectorizer, nr_topics=nr_topics,
        verbose=True, calculate_probabilities=False,
    )
    topics, _ = topic_model.fit_transform(chunks, embeds)

    chunk_df = pd.DataFrame({
        "doc_id": chunk_doc_ids, "chunk_idx": range(len(chunks)),
        "topic": topics,
    })
    return topic_model, chunk_df, embeds


def aggregate_topics_per_doc(chunk_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for did, sub in chunk_df.groupby("doc_id"):
        modes = sub["topic"].value_counts()
        if len(modes) == 0:
            top = -1
            prob = 0.0
        else:
            top = int(modes.idxmax())
            prob = float(modes.max() / modes.sum())
        rows.append({"doc_id": did, "top_topic": top, "prob": prob})
    return pd.DataFrame(rows)


def build():
    corpus = pd.read_csv(DATA_CLEAN / "corpus_master.csv")
    topic_model, chunk_df, embeds = fit_topics(corpus)

    chunk_df.to_csv(DATA_CLEAN / "topics_chunks.csv", index=False,
                    quoting=csv.QUOTE_MINIMAL, lineterminator="\n",
                    encoding="utf-8")

    docs_top = aggregate_topics_per_doc(chunk_df)
    info = topic_model.get_topic_info()
    info_lite = info[["Topic", "Count", "Name", "Representation"]].rename(columns={
        "Topic": "topic_id", "Count": "count_chunks",
        "Name": "label", "Representation": "top_terms",
    })
    info_lite["top_terms"] = info_lite["top_terms"].apply(
        lambda x: ", ".join(x) if isinstance(x, list) else str(x)
    )
    info_lite.to_csv(DATA_CLEAN / "topics_meta.csv", index=False,
                     quoting=csv.QUOTE_MINIMAL, lineterminator="\n",
                     encoding="utf-8")

    label_lookup = dict(zip(info_lite["topic_id"], info_lite["label"]))
    docs_top["top_topic_label"] = docs_top["top_topic"].map(label_lookup)
    docs_top.to_csv(DATA_CLEAN / "topics_doc.csv", index=False,
                    quoting=csv.QUOTE_MINIMAL, lineterminator="\n",
                    encoding="utf-8")

    np.save(DATA_CLEAN / "chunk_embeddings.npy", embeds)
    print(f"\ntopics: {len(info_lite)}, docs labelled: {len(docs_top)}", flush=True)
    return topic_model, docs_top, info_lite


if __name__ == "__main__":
    build()
