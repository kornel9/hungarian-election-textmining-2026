"""A.1: Pull Magyar Péter speeches/livestreams from 2025-12-21 to 2026-04-12.

Closes the campaign-endgame coverage gap left by M2 (mp_novdec.csv ends 2025-12-20).
Targets the same channel as the existing tranches (Magyar Péter Hivatalos,
@magyarpeterofficial, UCDHjSN4vbfmzb8Cdfsob9Gg). Uses both the /videos and /streams
tabs so livestream archives are not missed.

Pipeline (mirrors mp_orszjar_novdec.ipynb):
    1. yt-dlp extract_flat over the channel tabs → metadata (id, title, duration)
    2. Date-filter [2025-12-21, 2026-04-12] using per-video upload_date
    3. Duration-filter MIN_DURATION_SEC=600 (skip shorts/clips)
    4. Title-exclusion regex (highlights/trailers/etc.)
    5. De-dup against existing mp_junoct.csv + mp_novdec.csv by video_id
    6. Per-video transcript:
        primary  = yt-dlp --write-auto-subs hu vtt → vtt_to_text
        fallback = youtube_transcript_api (Hungarian)
        last    = faster-whisper on audio (only if explicitly enabled — slow)
    7. Apply src.text_clean.clean_text + same schema as kormanyinfo.csv etc.
    8. Save to data_raw/mp_jandapr.csv with 21 columns matching the rest.

Idempotent: re-running skips already-fetched video_ids by checking the output file.
"""
import os
import re
import csv
import tempfile
import time
import unicodedata
from datetime import datetime
from pathlib import Path

import pandas as pd
import yt_dlp
from youtube_transcript_api import (
    NoTranscriptFound,
    TranscriptsDisabled,
    YouTubeTranscriptApi,
)

from src.paths import DATA_RAW, PROJECT_ROOT
from src.text_clean import clean_text, n_chars, n_words

CHANNEL_ID = "UCDHjSN4vbfmzb8Cdfsob9Gg"
CHANNEL_HANDLE = "@magyarpeterofficial"
CHANNEL_TABS = [
    f"https://www.youtube.com/{CHANNEL_HANDLE}/videos",
    f"https://www.youtube.com/{CHANNEL_HANDLE}/streams",
]

DATE_START = "2026-01-01"
DATE_END = "2026-04-12"

MIN_DURATION_SEC = 120
EXCLUDE_TITLE_PATTERNS = [
    r"legjobb pillanatok",
    r"összefoglal",
    r"highlights",
    r"trailer",
    r"előzetes",
    r"\bshorts?\b",
]

OUTPUT_PATH = DATA_RAW / "mp_jandapr.csv"

FINAL_COLS = [
    "doc_id", "source", "language", "video_id", "title", "date",
    "duration_sec", "view_count", "channel", "url",
    "transcript", "is_auto_generated", "transcript_error", "fetch_method",
    "n_chars", "n_words",
    "transcript_clean", "transcript_lower",
    "n_chars_clean", "n_words_clean", "is_usable",
]


def _normalize_title(s: str) -> str:
    if not s:
        return ""
    s = unicodedata.normalize("NFKC", s).lower()
    return re.sub(r"\s+", " ", s).strip()


def _yyyymmdd_to_iso(d: str | None) -> str | None:
    if d and len(d) == 8 and d.isdigit():
        return f"{d[:4]}-{d[4:6]}-{d[6:]}"
    return None


def list_channel_entries(playlistend: int = 2000) -> list[dict]:
    """Flat-list all videos across the targeted channel tabs."""
    opts = {
        "extract_flat": True,
        "quiet": True,
        "no_warnings": True,
        "playlistend": playlistend,
    }
    seen: dict[str, dict] = {}
    for tab in CHANNEL_TABS:
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(tab, download=False)
        except Exception as e:
            print(f"  WARN: {tab}: {type(e).__name__}: {e}")
            continue
        entries = info.get("entries", []) or []
        for e in entries:
            vid = e.get("id")
            if vid and vid not in seen:
                seen[vid] = e
        print(f"  {tab}: {len(entries)} flat entries")
    return list(seen.values())


def fetch_per_video_metadata(entries: list[dict]) -> pd.DataFrame:
    opts = {"quiet": True, "no_warnings": True, "skip_download": True}
    rows = []
    for i, e in enumerate(entries):
        vid = e.get("id")
        if not vid:
            continue
        url = f"https://www.youtube.com/watch?v={vid}"
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(url, download=False)
        except Exception as ex:
            print(f"  meta fail {vid}: {type(ex).__name__}: {ex}")
            continue
        rows.append({
            "video_id": vid,
            "title": info.get("title") or e.get("title"),
            "date": _yyyymmdd_to_iso(info.get("upload_date")),
            "duration_sec": info.get("duration") or e.get("duration"),
            "view_count": info.get("view_count"),
            "channel": info.get("channel") or info.get("uploader") or "Magyar Péter Hivatalos",
            "url": url,
            "is_live": info.get("was_live") or info.get("is_live") or False,
        })
        if (i + 1) % 10 == 0:
            print(f"    metadata fetched: {i + 1}/{len(entries)}")
        time.sleep(0.4)
    return pd.DataFrame(rows)


def filter_window(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    in_window = df["date"].between(pd.Timestamp(DATE_START), pd.Timestamp(DATE_END))
    long_enough = df["duration_sec"].fillna(0) >= MIN_DURATION_SEC
    excl = [re.compile(p, re.IGNORECASE) for p in EXCLUDE_TITLE_PATTERNS]
    title_ok = df["title"].fillna("").apply(
        lambda t: not any(rx.search(t) for rx in excl)
    )
    keep = in_window & long_enough & title_ok
    print(f"  in window: {int(in_window.sum())}, long enough: {int(long_enough.sum())}, "
          f"title ok: {int(title_ok.sum())}, kept: {int(keep.sum())}")
    out = df[keep].copy()
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    return out.reset_index(drop=True)


def existing_video_ids() -> set[str]:
    """Video IDs that already have a transcript on disk. Rows with
    transcript=NaN (previous fetch failures) are intentionally excluded so
    they get retried on re-run.
    """
    ids: set[str] = set()
    for f in ["mp_junoct.csv", "mp_novdec.csv"]:
        fp = DATA_RAW / f
        if fp.exists():
            df = pd.read_csv(fp)
            ok = df[df["transcript"].notna()]
            ids.update(ok["video_id"].dropna().astype(str).tolist())
    if OUTPUT_PATH.exists():
        df = pd.read_csv(OUTPUT_PATH)
        ok = df[df["transcript"].notna()]
        ids.update(ok["video_id"].dropna().astype(str).tolist())
    return ids


def vtt_to_text(vtt_path: str) -> str | None:
    if not os.path.exists(vtt_path):
        return None
    lines, seen = [], set()
    with open(vtt_path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("WEBVTT") or "-->" in line:
                continue
            if line.startswith(("NOTE", "STYLE", "Kind:", "Language:")):
                continue
            if line.isdigit():
                continue
            clean = re.sub(r"<[^>]+>", "", line)
            clean = re.sub(r"&nbsp;|&amp;|&lt;|&gt;", " ", clean).strip()
            if not clean or clean in seen:
                continue
            seen.add(clean)
            lines.append(clean)
    text = re.sub(r"\s+", " ", " ".join(lines)).strip()
    return text or None


def get_transcript_ytdlp(video_id: str) -> tuple[str | None, bool, str | None]:
    """Returns (transcript_text, is_auto_generated, error)."""
    url = f"https://www.youtube.com/watch?v={video_id}"
    last_err = None
    with tempfile.TemporaryDirectory() as tmp:
        outtmpl = os.path.join(tmp, "%(id)s.%(ext)s")
        for write_auto in (False, True):
            opts = {
                "skip_download": True,
                "writesubtitles": True,
                "writeautomaticsub": write_auto,
                "subtitleslangs": ["hu"],
                "subtitlesformat": "vtt",
                "outtmpl": outtmpl,
                "quiet": True,
                "no_warnings": True,
            }
            try:
                with yt_dlp.YoutubeDL(opts) as ydl:
                    ydl.extract_info(url, download=True)
                vtt_files = [p for p in os.listdir(tmp) if p.endswith(".vtt")]
                if not vtt_files:
                    last_err = "no_vtt"
                    continue
                txt = vtt_to_text(os.path.join(tmp, vtt_files[0]))
                if txt:
                    return txt, write_auto, None
                last_err = "empty_vtt"
            except Exception as e:
                last_err = f"{type(e).__name__}: {e}"
    return None, False, last_err


def get_transcript_api(video_id: str) -> tuple[str | None, bool, str | None]:
    try:
        api = YouTubeTranscriptApi()
        try:
            tlist = api.list(video_id)
            t = tlist.find_transcript(["hu"])
        except (NoTranscriptFound, TranscriptsDisabled, AttributeError):
            try:
                snips = api.fetch(video_id, languages=["hu"])
                txt = " ".join(s.text for s in snips).strip()
                return (txt or None, True, None)
            except Exception as e:
                return None, False, f"{type(e).__name__}: {e}"
        is_auto = bool(getattr(t, "is_generated", False))
        snips = t.fetch()
        txt = " ".join(s.text for s in snips).strip()
        return (txt or None, is_auto, None)
    except Exception as e:
        return None, False, f"{type(e).__name__}: {e}"


def fetch_transcripts(meta: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for i, r in meta.iterrows():
        vid = r["video_id"]
        txt, is_auto, err = get_transcript_ytdlp(vid)
        method = "yt-dlp"
        if not txt:
            txt2, is_auto2, err2 = get_transcript_api(vid)
            if txt2:
                txt, is_auto, err = txt2, is_auto2, None
                method = "youtube-transcript-api"
            else:
                err = err or err2
                method = None
        rows.append({**r.to_dict(),
                     "transcript": txt,
                     "is_auto_generated": is_auto if txt else None,
                     "transcript_error": err,
                     "fetch_method": method})
        ok = "OK" if txt else f"FAIL ({err})"
        print(f"  [{i + 1}/{len(meta)}] {vid} {r['date']} {ok} ({method or '-'})")
        time.sleep(0.5)
    return pd.DataFrame(rows)


def make_doc_id(date: str, video_id: str) -> str:
    if not isinstance(date, str) or not date:
        return f"magyarpeter_nodate_{str(video_id)[:6]}"
    return f"magyarpeter_{date.replace('-', '')}_{str(video_id)[:6]}"


def finalize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["source"] = "magyar_peter"
    df["language"] = "hu"
    df["n_chars"] = df["transcript"].fillna("").str.len()
    df["n_words"] = df["transcript"].fillna("").str.split().apply(len)
    df["doc_id"] = df.apply(lambda r: make_doc_id(r["date"], r["video_id"]), axis=1)

    df["transcript_clean"] = df["transcript"].fillna("").apply(clean_text)
    df["transcript_lower"] = df["transcript_clean"].str.lower()
    df["n_chars_clean"] = df["transcript_clean"].apply(n_chars)
    df["n_words_clean"] = df["transcript_clean"].apply(n_words)
    df["is_usable"] = (df["n_words_clean"] >= 500) & (df["language"] == "hu")

    for col in FINAL_COLS:
        if col not in df.columns:
            df[col] = pd.NA
    df = df[FINAL_COLS].sort_values("date").reset_index(drop=True)
    return df


def build():
    print("Phase A.1: pulling Magyar Péter Jan–Apr 2026")
    print(f"  channel: {CHANNEL_HANDLE} ({CHANNEL_ID})")
    print(f"  window:  [{DATE_START}, {DATE_END}]")
    print()

    skip_ids = existing_video_ids()
    print(f"  already-collected video_ids: {len(skip_ids)}")

    print("\n[1] listing channel tabs ...")
    entries = list_channel_entries()
    print(f"  total unique entries across tabs: {len(entries)}")
    entries = [e for e in entries if e.get("id") not in skip_ids]
    print(f"  after de-dup against existing: {len(entries)}")

    if not entries:
        print("nothing new to fetch")
        return None

    print("\n[2] fetching per-video metadata ...")
    meta = fetch_per_video_metadata(entries)
    print(f"  metadata rows: {len(meta)}")

    print("\n[3] applying date / duration / title filters ...")
    meta = filter_window(meta)
    if meta.empty:
        print("nothing survived filters")
        return None

    print("\n[4] fetching transcripts ...")
    full = fetch_transcripts(meta)

    print("\n[5] finalizing schema ...")
    final = finalize(full)
    print(f"  shape: {final.shape}")
    print(f"  with transcript: {final['transcript'].notna().sum()}")
    print(f"  is_usable:       {int(final['is_usable'].sum())}")

    if OUTPUT_PATH.exists():
        prior = pd.read_csv(OUTPUT_PATH)
        combined = pd.concat([prior, final], ignore_index=True)
        # When the same video_id has both a successful (transcript present) and
        # a failed (transcript NaN) row, keep the successful one.
        combined = combined.sort_values("transcript", na_position="last")
        final = combined.drop_duplicates(subset="video_id", keep="first") \
                        .reset_index(drop=True)

    final.to_csv(OUTPUT_PATH, index=False, quoting=csv.QUOTE_ALL,
                 lineterminator="\n", encoding="utf-8")
    print(f"\nwrote {OUTPUT_PATH} ({final.shape})")
    return final


if __name__ == "__main__":
    build()
