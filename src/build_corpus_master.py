"""A5: Build corpus_master.csv — unified text corpus across speeches + news.

One row per document. Schema:
  doc_id, source, source_type, date (ISO), lang, title, url, n_words_clean,
  is_usable, text_clean

source_type taxonomy:
  speech_government  : kormanyinfo, lazarinfo
  speech_opposition  : magyar_peter
  news_progov        : origo
  news_independent   : telex

Reads:
  data_clean/all_speeches_clean.csv
  data_clean/telex_full.csv
  data_clean/origo.csv

Writes:
  data_clean/corpus_master.csv
"""
import csv
import pandas as pd

from src.paths import DATA_CLEAN

SOURCE_TYPE = {
    "kormanyinfo": "speech_government",
    "lazarinfo": "speech_government",
    "magyar_peter": "speech_opposition",
    "origo": "news_progov",
    "telex": "news_independent",
}

OUTPUT_COLS = [
    "doc_id", "source", "source_type", "date", "lang", "title", "url",
    "n_words_clean", "is_usable", "text_clean",
]


def _normalize_speech(df: pd.DataFrame) -> pd.DataFrame:
    o = pd.DataFrame()
    o["doc_id"] = df["doc_id"]
    o["source"] = df["source"]
    o["source_type"] = df["source"].map(SOURCE_TYPE)
    o["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    o["lang"] = df["language"]
    o["title"] = df["title"]
    o["url"] = df["url"]
    o["n_words_clean"] = df["n_words_clean"]
    o["is_usable"] = df["is_usable"]
    o["text_clean"] = df["transcript_clean"]
    return o


def _normalize_news(df: pd.DataFrame, source: str) -> pd.DataFrame:
    o = pd.DataFrame()
    o["doc_id"] = df["doc_id"]
    o["source"] = source
    o["source_type"] = SOURCE_TYPE[source]
    o["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    o["lang"] = df["language"]
    o["title"] = df["title"]
    o["url"] = df["url"]
    o["n_words_clean"] = df["n_words_clean"]
    o["is_usable"] = df["is_usable"]
    o["text_clean"] = df["text_clean"]
    return o


def build():
    speeches = pd.read_csv(DATA_CLEAN / "all_speeches_clean.csv")
    telex = pd.read_csv(DATA_CLEAN / "telex_full.csv")
    origo = pd.read_csv(DATA_CLEAN / "origo.csv")

    n_sp, n_tx, n_or = len(speeches), len(telex), len(origo)

    parts = [
        _normalize_speech(speeches),
        _normalize_news(telex, "telex"),
        _normalize_news(origo, "origo"),
    ]
    df = pd.concat(parts, ignore_index=True)
    df = df[OUTPUT_COLS]

    assert df["doc_id"].is_unique, "doc_id collisions across sources"
    assert len(df) == n_sp + n_tx + n_or
    df = df.sort_values(["source_type", "source", "date"]).reset_index(drop=True)

    out = DATA_CLEAN / "corpus_master.csv"
    df.to_csv(out, index=False, quoting=csv.QUOTE_ALL, lineterminator="\n",
              encoding="utf-8")

    return out, df


if __name__ == "__main__":
    out, df = build()
    print(f"wrote {out} ({df.shape})")
    print("by source:")
    print(df.groupby(["source_type", "source"]).agg(
        docs=("doc_id", "size"),
        usable=("is_usable", "sum"),
        words=("n_words_clean", "sum"),
    ).to_string())
    print(f"\ntotal usable: {df['is_usable'].sum()}")
    print(f"date range: {df['date'].min()} -> {df['date'].max()}")
