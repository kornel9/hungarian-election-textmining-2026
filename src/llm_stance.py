"""B3: LLM zero-shot stance verifier (Anthropic Claude Haiku 4.5).

Uses Claude Haiku 4.5 to label a 300-doc stratified sample with structured
per-aspect stance ∈ {pro, anti, neutral, mixed}. Prompt caching keeps the
system instructions warm across the 300 calls so total cost is ≈ $0.50–1.00.

Graceful degradation: if no API key, the run is skipped and STATUS.md is
flagged so the team can later run the local Llama-3 verifier on a GPU machine.

Reads:  data_clean/corpus_master.csv  + optional data_clean/absa_doc.csv
Writes: data_clean/llm_stance.csv      (doc_id, fidesz, orban, tisza, magyar_peter, overall)
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd

from src.config import get_anthropic_key
from src.paths import DATA_CLEAN, SEED

MODEL = "claude-haiku-4-5-20251001"
MAX_DOCS = 300
SAMPLE_SEED = SEED

ASPECTS = ["fidesz", "orban", "tisza", "magyar_peter"]
LABELS = {"pro", "anti", "neutral", "mixed", "absent"}

SYSTEM_PROMPT = """You are an expert political stance annotator for Hungarian political text. \
You will be shown a Hungarian-language document (a press briefing, speech, or news article) \
from the 2026 Hungarian election cycle.

Your task: for each of four political aspects, label the document's stance:
  - fidesz       (Fidesz party, the ruling party led by Viktor Orbán)
  - orban        (Viktor Orbán, prime minister, Fidesz)
  - tisza        (Tisza Party, opposition party led by Péter Magyar)
  - magyar_peter (Péter Magyar, opposition leader, Tisza)

Use these labels:
  - "pro"     : the doc speaks favorably of this aspect
  - "anti"    : the doc criticizes / attacks this aspect
  - "neutral" : factual mention without favorable/critical framing
  - "mixed"   : both positive and negative claims about this aspect
  - "absent"  : aspect is not mentioned at all in the doc

Also give an "overall" label:
  - "pro_fidesz"     : the doc as a whole favors the government side
  - "pro_tisza"      : the doc as a whole favors the opposition side
  - "neutral"        : balanced or factual
  - "mixed"          : argues for both sides

Return STRICTLY a JSON object with this schema (no prose before or after):
{"fidesz":"...", "orban":"...", "tisza":"...", "magyar_peter":"...", "overall":"..."}
"""


def stratified_sample(corpus: pd.DataFrame, n: int = MAX_DOCS,
                      seed: int = SAMPLE_SEED) -> pd.DataFrame:
    """Stratify by source (~proportional) then by month within source."""
    df = corpus[corpus["is_usable"]].copy()
    df["date"] = pd.to_datetime(df["date"])
    df["ym"] = df["date"].dt.to_period("M").astype(str)
    out = []
    counts = df["source"].value_counts(normalize=True)
    for src, frac in counts.items():
        target = max(5, int(round(n * frac)))
        sub = df[df["source"] == src]
        if len(sub) <= target:
            out.append(sub)
            continue
        ym_n = sub["ym"].nunique()
        per_month = max(1, target // max(1, ym_n))
        picks = (
            sub.groupby("ym", group_keys=False)
               .apply(lambda g: g.sample(min(len(g), per_month), random_state=seed))
        )
        if len(picks) < target:
            extra = sub.drop(picks.index, errors="ignore")
            extra = extra.sample(min(target - len(picks), len(extra)),
                                 random_state=seed)
            picks = pd.concat([picks, extra])
        out.append(picks.head(target))
    s = pd.concat(out).drop_duplicates(subset="doc_id").reset_index(drop=True)
    if len(s) > n:
        s = s.sample(n, random_state=seed).reset_index(drop=True)
    return s


def _truncate(text: str, max_chars: int = 8000) -> str:
    if not isinstance(text, str):
        return ""
    if len(text) <= max_chars:
        return text
    half = max_chars // 2
    return text[:half] + "\n[...]\n" + text[-half:]


def label_one(client, doc_id: str, text: str) -> dict:
    user_msg = (
        f"DOCUMENT (Hungarian; doc_id={doc_id}):\n\n{_truncate(text)}\n\n"
        f"Output the JSON object now."
    )
    resp = client.messages.create(
        model=MODEL,
        max_tokens=200,
        system=[{
            "type": "text",
            "text": SYSTEM_PROMPT,
            "cache_control": {"type": "ephemeral"},
        }],
        messages=[{"role": "user", "content": user_msg}],
    )
    raw = resp.content[0].text.strip()
    start = raw.find("{")
    end = raw.rfind("}") + 1
    if start < 0 or end <= start:
        return {"_error": "no_json", "_raw": raw[:200]}
    try:
        obj = json.loads(raw[start:end])
    except json.JSONDecodeError as e:
        return {"_error": f"json_decode: {e}", "_raw": raw[start:end][:200]}
    obj["_input_tokens"] = getattr(resp.usage, "input_tokens", 0)
    obj["_output_tokens"] = getattr(resp.usage, "output_tokens", 0)
    obj["_cache_read"] = getattr(resp.usage, "cache_read_input_tokens", 0) or 0
    obj["_cache_create"] = getattr(resp.usage, "cache_creation_input_tokens", 0) or 0
    return obj


def run(max_docs: int = MAX_DOCS) -> pd.DataFrame | None:
    key = get_anthropic_key()
    if not key:
        print("LLM stance verifier: SKIPPED (no API key resolvable)", flush=True)
        return None
    try:
        from anthropic import Anthropic
    except ImportError:
        print("LLM stance verifier: SKIPPED (anthropic SDK not installed)", flush=True)
        return None
    client = Anthropic(api_key=key)

    corpus = pd.read_csv(DATA_CLEAN / "corpus_master.csv")
    sample = stratified_sample(corpus, n=max_docs)
    print(f"sample: {len(sample)} docs (per source: "
          f"{sample['source'].value_counts().to_dict()})", flush=True)

    out_path = DATA_CLEAN / "llm_stance.csv"
    if out_path.exists():
        prior = pd.read_csv(out_path)
        done = set(prior["doc_id"].astype(str))
        sample = sample[~sample["doc_id"].astype(str).isin(done)]
        print(f"already-done: {len(done)}, remaining: {len(sample)}", flush=True)
    else:
        prior = pd.DataFrame()

    rows = []
    t0 = time.time()
    total_in = 0
    total_out = 0
    total_cache_read = 0
    for i, (_, doc) in enumerate(sample.iterrows()):
        try:
            res = label_one(client, doc["doc_id"], doc["text_clean"])
        except Exception as e:
            res = {"_error": f"{type(e).__name__}: {e}"}
        res["doc_id"] = doc["doc_id"]
        res["source"] = doc["source"]
        res["date"] = doc["date"]
        rows.append(res)
        total_in += res.get("_input_tokens", 0)
        total_out += res.get("_output_tokens", 0)
        total_cache_read += res.get("_cache_read", 0)
        if (i + 1) % 25 == 0 or (i + 1) == len(sample):
            elapsed = time.time() - t0
            print(f"  [{i + 1}/{len(sample)}] {elapsed:.0f}s in={total_in} "
                  f"out={total_out} cached={total_cache_read}", flush=True)

    new = pd.DataFrame(rows)
    out = pd.concat([prior, new], ignore_index=True) if len(prior) else new
    out.to_csv(out_path, index=False, quoting=csv.QUOTE_MINIMAL,
               lineterminator="\n", encoding="utf-8")
    cost_in = (total_in - total_cache_read) / 1e6 * 0.80
    cost_cache = total_cache_read / 1e6 * 0.08
    cost_out = total_out / 1e6 * 4.00
    print(f"wrote {out_path} ({len(out)} rows), est cost ≈ ${cost_in + cost_cache + cost_out:.3f}",
          flush=True)
    return out


if __name__ == "__main__":
    run()
