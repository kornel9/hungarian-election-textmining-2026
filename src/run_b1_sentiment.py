"""B1 driver: run sentiment ensemble on the full usable corpus.

Reads:  data_clean/corpus_master.csv
Writes: data_clean/sentiment_doc.csv
        (one row per usable doc with score_a, score_b, score_ensemble)

Resume-safe: if sentiment_doc.csv exists, skips already-scored doc_ids.
"""
import csv
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import CFG, info
from src.paths import DATA_CLEAN
from src.sentiment import predict_docs


def main():
    print(info(), flush=True)
    corpus = pd.read_csv(DATA_CLEAN / "corpus_master.csv")
    use = corpus[corpus["is_usable"]].copy()
    print(f"usable docs: {len(use)}", flush=True)

    out_path = DATA_CLEAN / "sentiment_doc.csv"
    if out_path.exists():
        prior = pd.read_csv(out_path)
        done = set(prior["doc_id"].astype(str).tolist())
        use = use[~use["doc_id"].astype(str).isin(done)]
        print(f"already-scored: {len(done)}, remaining: {len(use)}", flush=True)
    else:
        prior = pd.DataFrame()

    if use.empty:
        print("nothing to do")
        return

    use_text = use[["doc_id", "text_clean"]].copy()
    use_text["text_clean"] = use_text["text_clean"].fillna("").astype(str)

    t0 = time.time()
    new = predict_docs(use_text, batch_size=CFG["batch_size"],
                       max_length=CFG["max_length"], progress_every=25)
    elapsed = time.time() - t0
    print(f"\nB1 done: {len(new)} new docs in {elapsed:.0f}s "
          f"({elapsed / max(len(new), 1):.2f}s/doc)", flush=True)

    out = pd.concat([prior, new], ignore_index=True) if len(prior) else new
    out.to_csv(out_path, index=False, quoting=csv.QUOTE_MINIMAL,
               lineterminator="\n", encoding="utf-8")
    print(f"wrote {out_path} ({len(out)} rows)", flush=True)


if __name__ == "__main__":
    main()
