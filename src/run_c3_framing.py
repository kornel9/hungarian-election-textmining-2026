"""C3 driver: build daily populism + threat framing indices per source.

Reads:  data_clean/corpus_master.csv
Writes: data_clean/framing_daily.csv  (date, source, populism_score, threat_score)
        data_clean/framing_doc.csv    (per-doc raw counts)
"""
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.frame_dict import score_corpus
from src.paths import CAMPAIGN_END, CAMPAIGN_START, DATA_CLEAN


def build():
    corpus = pd.read_csv(DATA_CLEAN / "corpus_master.csv")
    use = corpus[corpus["is_usable"]].copy()

    print(f"scoring framing on {len(use)} usable docs ...", flush=True)
    doc = score_corpus(use, text_col="text_clean", n_col="n_words_clean")
    doc.to_csv(DATA_CLEAN / "framing_doc.csv", index=False,
               quoting=csv.QUOTE_MINIMAL, lineterminator="\n", encoding="utf-8")

    merged = use.merge(doc, on="doc_id")
    merged["w"] = merged["n_words_clean"].clip(lower=1)

    rows = []
    full_idx = pd.date_range(CAMPAIGN_START, CAMPAIGN_END, freq="D")
    for src, sub in merged.groupby("source"):
        sub["date"] = pd.to_datetime(sub["date"])
        agg = (sub.groupby("date").apply(
            lambda g: pd.Series({
                "populism_score": np.average(g["populism_per_1k"], weights=g["w"]),
                "threat_score": np.average(g["threat_per_1k"], weights=g["w"]),
                "n_docs": int(len(g)),
            })
        ).reindex(full_idx).rename_axis("date").reset_index())
        agg["populism_score"] = agg["populism_score"].fillna(
            agg["populism_score"].rolling(3, min_periods=1, center=True).mean()
        ).ffill().bfill()
        agg["threat_score"] = agg["threat_score"].fillna(
            agg["threat_score"].rolling(3, min_periods=1, center=True).mean()
        ).ffill().bfill()
        agg["n_docs"] = agg["n_docs"].fillna(0).astype(int)
        agg["source"] = src
        rows.append(agg)

    daily = pd.concat(rows, ignore_index=True)
    daily["date"] = pd.to_datetime(daily["date"]).dt.strftime("%Y-%m-%d")
    daily = daily[["date", "source", "populism_score", "threat_score", "n_docs"]]
    daily.to_csv(DATA_CLEAN / "framing_daily.csv", index=False,
                 quoting=csv.QUOTE_MINIMAL, lineterminator="\n", encoding="utf-8")
    print(f"wrote framing_daily.csv ({daily.shape})", flush=True)
    print(daily.groupby("source")[["populism_score", "threat_score"]].mean().round(2).to_string())


if __name__ == "__main__":
    build()
