"""A2: Concatenate per-source speech CSVs into a single, properly-quoted file.

Replaces the broken `all_speeches_clean.csv` shipped in M2 (628 x 2975, polluted
by un-escaped newlines/quotes) with a validated, schema-stable file.

Includes the post-M2 Magyar Péter tranche (mp_jandapr.csv) when present so the
corpus covers the campaign endgame through election day.

Usage:  python -m src.build_speeches  (or `python src/build_speeches.py` with
                                       PYTHONPATH=.)
"""
import csv
import pandas as pd

from src.paths import DATA_CLEAN, DATA_RAW

# Optional sources are appended only if present so the same code works
# pre- and post-Phase-A.1.
REQUIRED_SOURCES = ["kormanyinfo.csv", "lazarinfo.csv", "mp_junoct.csv",
                    "mp_novdec.csv"]
OPTIONAL_SOURCES = ["mp_jandapr.csv"]

EXPECTED_COLS = 21
MIN_ROWS = 194  # rows from the four M2 sources alone


def build():
    sources = list(REQUIRED_SOURCES)
    sources += [f for f in OPTIONAL_SOURCES if (DATA_RAW / f).exists()]
    frames = [pd.read_csv(DATA_RAW / f) for f in sources]
    df = pd.concat(frames, ignore_index=True)

    assert df.shape[1] == EXPECTED_COLS, f"col count {df.shape[1]} != {EXPECTED_COLS}"
    assert df.shape[0] >= MIN_ROWS, f"row count {df.shape[0]} < {MIN_ROWS}"
    assert df["doc_id"].is_unique, "doc_id collisions"

    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df = df.sort_values(["source", "date"]).reset_index(drop=True)

    out = DATA_CLEAN / "all_speeches_clean.csv"
    df.to_csv(
        out, index=False, quoting=csv.QUOTE_ALL, lineterminator="\n",
        encoding="utf-8",
    )

    roundtrip = pd.read_csv(out)
    assert roundtrip.shape == df.shape
    return out, df


if __name__ == "__main__":
    out, df = build()
    print(f"wrote {out} ({df.shape})")
    print(df.groupby("source").size().to_string())
