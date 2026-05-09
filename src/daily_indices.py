"""B5: Build daily sentiment indices from per-doc sentiment scores.

For each (source, aspect_or_overall) pair, aggregate per-doc scores to daily,
weighted by n_words_clean. Forward-fill weekend gaps with a 3-day rolling mean
floor so the daily series joins cleanly with the Polymarket daily index.

Reads:
  data_clean/sentiment_doc.csv  (B1: doc-level overall sentiment)
  data_clean/absa_doc.csv       (B2: per-aspect sentiment, optional)
  data_clean/corpus_master.csv  (date, source, n_words_clean per doc)

Writes:
  data_clean/sentiment_daily.csv  (long form: date, source, aspect, score, n_docs, n_words)
"""
import csv
import pandas as pd
import numpy as np

from src.paths import CAMPAIGN_END, CAMPAIGN_START, DATA_CLEAN

ASPECTS_DEFAULT = ["overall"]
SOURCES = ["kormanyinfo", "lazarinfo", "magyar_peter", "telex", "origo"]


def _weighted_daily(df: pd.DataFrame, score_col: str,
                    weight_col: str = "n_words_clean") -> pd.DataFrame:
    """Weighted-mean per (date, source). Returns wide-form daily index."""
    df = df.copy()
    df["w"] = df[weight_col].clip(lower=1)
    df["wv"] = df["w"] * df[score_col]
    g = df.groupby(["date", "source"]).agg(
        sum_wv=("wv", "sum"),
        sum_w=("w", "sum"),
        n_docs=("doc_id", "nunique"),
    ).reset_index()
    g["score"] = g["sum_wv"] / g["sum_w"]
    return g[["date", "source", "score", "n_docs", "sum_w"]].rename(
        columns={"sum_w": "n_words"}
    )


def build():
    corpus = pd.read_csv(DATA_CLEAN / "corpus_master.csv")
    sent = pd.read_csv(DATA_CLEAN / "sentiment_doc.csv")
    df = corpus.merge(sent, on="doc_id", how="left")
    df = df[df["is_usable"]].copy()
    df = df.dropna(subset=["score_ensemble"])

    daily_overall = _weighted_daily(df, "score_ensemble")
    daily_overall["aspect"] = "overall"

    parts = [daily_overall]

    absa_path = DATA_CLEAN / "absa_doc.csv"
    if absa_path.exists():
        absa = pd.read_csv(absa_path)
        absa_long = absa.melt(
            id_vars=["doc_id"],
            value_vars=[c for c in absa.columns if c.startswith("score_")
                        and c != "score_ensemble"],
            var_name="aspect_col",
            value_name="score",
        )
        absa_long["aspect"] = absa_long["aspect_col"].str.replace("score_", "", n=1)
        absa_long = absa_long.drop(columns=["aspect_col"])
        absa_long = absa_long.dropna(subset=["score"])
        meta = corpus[["doc_id", "date", "source", "n_words_clean", "is_usable"]]
        joined = absa_long.merge(meta, on="doc_id")
        joined = joined[joined["is_usable"]]
        for asp, sub in joined.groupby("aspect"):
            d = _weighted_daily(sub.assign(score_=sub["score"]), "score_")
            d["aspect"] = asp
            parts.append(d)

    long_df = pd.concat(parts, ignore_index=True)

    full_idx = pd.date_range(CAMPAIGN_START, CAMPAIGN_END, freq="D")
    pieces = []
    for (source, aspect), sub in long_df.groupby(["source", "aspect"]):
        sub = sub.copy()
        sub["date"] = pd.to_datetime(sub["date"])
        sub = sub.set_index("date").sort_index()
        s_score = sub["score"].reindex(full_idx)
        s_n_docs = sub["n_docs"].reindex(full_idx).fillna(0).astype(int)
        s_n_words = sub["n_words"].reindex(full_idx).fillna(0).astype(int)
        s_score = s_score.fillna(s_score.rolling(3, min_periods=1, center=True).mean())
        s_score = s_score.ffill().bfill()
        pieces.append(pd.DataFrame({
            "date": full_idx.strftime("%Y-%m-%d"),
            "source": source, "aspect": aspect,
            "score": s_score.values,
            "n_docs": s_n_docs.values,
            "n_words": s_n_words.values,
        }))
    out = pd.concat(pieces, ignore_index=True)

    out_path = DATA_CLEAN / "sentiment_daily.csv"
    out.to_csv(out_path, index=False, quoting=csv.QUOTE_MINIMAL,
               lineterminator="\n", encoding="utf-8")
    return out_path, out


if __name__ == "__main__":
    out_path, out = build()
    print(f"wrote {out_path} ({out.shape})")
    print("by (source, aspect):")
    print(out.groupby(["source", "aspect"]).size().to_string())
    print(f"date range: {out['date'].min()} -> {out['date'].max()}")
