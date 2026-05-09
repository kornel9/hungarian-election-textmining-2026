"""B2 driver: run ABSA on the full usable corpus.

Reads  data_clean/corpus_master.csv
Writes data_clean/absa_doc.csv

Resume-safe: skips doc_ids already in output.
"""
import csv
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.absa import (
    ASPECTS, load_huspacy, make_score_fn, score_aspects_for_doc, segment_doc,
)
from src.paths import DATA_CLEAN


def main():
    corpus = pd.read_csv(DATA_CLEAN / "corpus_master.csv")
    use = corpus[corpus["is_usable"]].copy()
    use["text_clean"] = use["text_clean"].fillna("").astype(str)
    print(f"usable docs: {len(use)}", flush=True)

    out_path = DATA_CLEAN / "absa_doc.csv"
    if out_path.exists():
        prior = pd.read_csv(out_path)
        done = set(prior["doc_id"].astype(str))
        use = use[~use["doc_id"].astype(str).isin(done)]
        print(f"already-scored: {len(done)}, remaining: {len(use)}", flush=True)
    else:
        prior = pd.DataFrame()

    if use.empty:
        print("nothing to do")
        return

    print("loading huSpaCy...", flush=True)
    nlp = load_huspacy()
    print("loading sentiment models...", flush=True)
    score_fn = make_score_fn()

    rows = []
    t0 = time.time()
    for i, (idx, doc) in enumerate(use.iterrows()):
        seg = segment_doc(doc["doc_id"], doc["text_clean"], nlp)
        row = score_aspects_for_doc(seg, score_fn)
        rows.append(row)
        if (i + 1) % 10 == 0 or (i + 1) == len(use):
            elapsed = time.time() - t0
            rate = (i + 1) / max(elapsed, 1e-6)
            eta = (len(use) - (i + 1)) / max(rate, 1e-6)
            print(f"  [{i + 1}/{len(use)}] {elapsed:.0f}s  rate={rate:.2f}/s "
                  f"eta={eta:.0f}s ({eta / 60:.1f}min)", flush=True)

    new = pd.DataFrame(rows)
    out = pd.concat([prior, new], ignore_index=True) if len(prior) else new
    out.to_csv(out_path, index=False, quoting=csv.QUOTE_MINIMAL,
               lineterminator="\n", encoding="utf-8")
    print(f"\nwrote {out_path} ({len(out)} rows)", flush=True)
    summary = (
        out[[f"score_{a}" for a in ASPECTS]]
        .describe(percentiles=[0.5])
        .round(3)
        .to_string()
    )
    print(summary, flush=True)


if __name__ == "__main__":
    main()
