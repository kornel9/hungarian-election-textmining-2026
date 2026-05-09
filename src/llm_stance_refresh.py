"""B3 refresh: run the LLM stance verifier on 22 new MP docs from the
post-M2 corpus refresh.

The original 300-doc llm_stance.csv was sampled from the M2 corpus (1563 usable);
after the Phase A.1 MP YouTube re-pull, the corpus grew to 1585 usable with
+22 new MP docs (mostly late-campaign Jan–Apr 2026). This script samples 22
unlabeled MP docs from the refresh window stratified by month and appends
their stance labels to llm_stance.csv.

Cost: ~$0.04 (22 docs × ~$0.0017 per doc).

Usage: python -m src.llm_stance_refresh
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd

from src.config import get_anthropic_key
from src.llm_stance import label_one
from src.paths import DATA_CLEAN, SEED


def pick_refresh_sample(n: int = 22, seed: int = SEED) -> pd.DataFrame:
    corp = pd.read_csv(DATA_CLEAN / "corpus_master.csv")
    corp["date"] = pd.to_datetime(corp["date"])
    ls = pd.read_csv(DATA_CLEAN / "llm_stance.csv")
    done = set(ls["doc_id"].astype(str))

    cand = corp[
        (corp["source"] == "magyar_peter")
        & (corp["date"] >= "2026-01-01")
        & (corp["is_usable"])
        & (~corp["doc_id"].astype(str).isin(done))
    ].copy()
    cand["ym"] = cand["date"].dt.to_period("M").astype(str)

    months = sorted(cand["ym"].unique())
    per_month = max(1, n // len(months))
    picks = []
    for ym in months:
        sub = cand[cand["ym"] == ym]
        picks.append(sub.sample(min(per_month, len(sub)), random_state=seed))
    out = pd.concat(picks)
    if len(out) < n:
        extra = cand.drop(out.index, errors="ignore")
        if len(extra):
            out = pd.concat([out, extra.sample(min(n - len(out), len(extra)),
                                                random_state=seed)])
    return out.head(n).reset_index(drop=True)


def main(n: int = 22):
    key = get_anthropic_key()
    if not key:
        print("no ANTHROPIC_API_KEY — skipped"); return
    from anthropic import Anthropic
    client = Anthropic(api_key=key)

    sample = pick_refresh_sample(n=n)
    print(f"refresh sample: {len(sample)} MP docs from "
          f"{sample['date'].min().date()} → {sample['date'].max().date()}")
    print(f"month split: {sample['ym'].value_counts().sort_index().to_dict()}")

    rows = []
    t0 = time.time()
    total_in = total_out = total_cache_read = 0
    for i, (_, doc) in enumerate(sample.iterrows()):
        try:
            res = label_one(client, doc["doc_id"], doc["text_clean"])
        except Exception as e:
            res = {"_error": f"{type(e).__name__}: {e}"}
        res["doc_id"] = doc["doc_id"]
        res["source"] = doc["source"]
        res["date"] = str(doc["date"].date())
        rows.append(res)
        total_in += res.get("_input_tokens", 0)
        total_out += res.get("_output_tokens", 0)
        total_cache_read += res.get("_cache_read", 0)
        print(f"  [{i+1}/{len(sample)}] {doc['doc_id']} "
              f"date={res['date']} overall={res.get('overall', 'ERR')}",
              flush=True)

    new = pd.DataFrame(rows)
    out_path = DATA_CLEAN / "llm_stance.csv"
    prior = pd.read_csv(out_path)
    out = pd.concat([prior, new], ignore_index=True)
    out.to_csv(out_path, index=False, quoting=csv.QUOTE_MINIMAL,
               lineterminator="\n", encoding="utf-8")
    cost = ((total_in - total_cache_read) * 0.80 / 1e6
            + total_cache_read * 0.08 / 1e6
            + total_out * 4.00 / 1e6)
    print(f"\nappended {len(new)} new labels → {out_path} "
          f"(now {len(out)} rows, est cost ≈ ${cost:.3f})")


if __name__ == "__main__":
    main()
