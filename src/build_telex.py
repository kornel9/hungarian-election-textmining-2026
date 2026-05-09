"""A3: Re-process telex_full.csv into the 16-column unified schema (matches Origo).

Input:  data_raw/telex_full.csv  (716 x 9, DD/MM/YYYY string dates, no clean cols)
Output: data_clean/telex_full.csv (716 x 16, ISO dates, with text_clean cols)

Schema mirror of data_clean/origo.csv:
    doc_id, url, source, date, title, author, language, description,
    text, n_chars, n_words, text_clean, text_lower, n_chars_clean,
    n_words_clean, is_usable
"""
import csv
import pandas as pd

from src.paths import DATA_CLEAN, DATA_RAW
from src.text_clean import clean_text, is_usable, n_chars, n_words

EXPECTED_COLS = [
    "doc_id", "url", "source", "date", "title", "author", "language",
    "description", "text", "n_chars", "n_words", "text_clean", "text_lower",
    "n_chars_clean", "n_words_clean", "is_usable",
]


def build():
    df = pd.read_csv(DATA_RAW / "telex_full.csv", encoding="utf-8")
    assert df.shape == (716, 9), f"unexpected raw shape {df.shape}"

    df["date"] = pd.to_datetime(df["date"], format="%d/%m/%Y", errors="raise")
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")

    df["n_chars"] = df["text"].apply(n_chars)
    df["n_words"] = df["text"].apply(n_words)

    df["text_clean"] = df["text"].apply(clean_text)
    df["text_lower"] = df["text_clean"].str.lower()
    df["n_chars_clean"] = df["text_clean"].apply(n_chars)
    df["n_words_clean"] = df["text_clean"].apply(n_words)
    df["is_usable"] = df.apply(
        lambda r: is_usable(r["n_words_clean"], r["language"]), axis=1
    )

    df = df[EXPECTED_COLS]
    df = df.sort_values("date").reset_index(drop=True)

    out = DATA_CLEAN / "telex_full.csv"
    df.to_csv(
        out, index=False, quoting=csv.QUOTE_ALL, lineterminator="\n",
        encoding="utf-8",
    )

    rt = pd.read_csv(out)
    assert rt.shape == (716, 16)
    assert rt["language"].eq("hu").all()
    return out, df


if __name__ == "__main__":
    out, df = build()
    print(f"wrote {out} ({df.shape})")
    print(f"is_usable: {df['is_usable'].sum()} / {len(df)}")
    print(f"date range: {df['date'].min()} -> {df['date'].max()}")
