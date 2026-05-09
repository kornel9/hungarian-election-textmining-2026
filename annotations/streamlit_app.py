"""B4 annotation tool — Streamlit UI for human ratification of LLM silver labels.

Usage:
    streamlit run annotations/streamlit_app.py

How it works:
  - Loads a 100-doc stratified gold sample (rebuilt deterministically from SEED).
  - For each doc, the LLM silver labels (Phase B3) are pre-filled; the human
    confirms or overrides via radio buttons.
  - Two annotators per doc → Krippendorff α for inter-annotator agreement.
  - Save state to annotations/labels/<annotator>.csv after each doc.

Workflow:
  Annotator 1 (e.g. Fodor):  ANNOTATOR=fodor streamlit run ...
  Annotator 2 (e.g. Nagy):   ANNOTATOR=nagy  streamlit run ...
  Then: python annotations/alpha.py  → Krippendorff α report.
"""
from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.paths import ANNOTATIONS, DATA_CLEAN, SEED

ASPECTS = ["fidesz", "orban", "tisza", "magyar_peter"]
LABELS = ["pro", "anti", "neutral", "mixed", "absent"]
OVERALL_LABELS = ["pro_fidesz", "pro_tisza", "neutral", "mixed"]

LABELS_DIR = ANNOTATIONS / "labels"
LABELS_DIR.mkdir(exist_ok=True, parents=True)


@st.cache_data
def load_sample() -> pd.DataFrame:
    corpus = pd.read_csv(DATA_CLEAN / "corpus_master.csv")
    df = corpus[corpus["is_usable"]].copy()
    df["date"] = pd.to_datetime(df["date"])
    df["ym"] = df["date"].dt.to_period("M").astype(str)
    parts = []
    counts = df["source"].value_counts(normalize=True)
    n = 100
    for src, frac in counts.items():
        target = max(3, int(round(n * frac)))
        sub = df[df["source"] == src]
        if len(sub) <= target:
            parts.append(sub)
            continue
        per_month = max(1, target // max(1, sub["ym"].nunique()))
        picks = (sub.groupby("ym", group_keys=False)
                    .apply(lambda g: g.sample(min(len(g), per_month),
                                              random_state=SEED)))
        if len(picks) < target:
            extra = sub.drop(picks.index, errors="ignore")
            extra = extra.sample(min(target - len(picks), len(extra)),
                                 random_state=SEED)
            picks = pd.concat([picks, extra])
        parts.append(picks.head(target))
    out = pd.concat(parts).drop_duplicates("doc_id").reset_index(drop=True)
    return out.head(100).reset_index(drop=True)


@st.cache_data
def load_silver_labels() -> dict[str, dict]:
    fp = DATA_CLEAN / "llm_stance.csv"
    if not fp.exists():
        return {}
    df = pd.read_csv(fp)
    out = {}
    for _, r in df.iterrows():
        out[r["doc_id"]] = {a: r.get(a, "absent") for a in ASPECTS} | {
            "overall": r.get("overall", "neutral"),
        }
    return out


def get_label_path(annotator: str) -> Path:
    return LABELS_DIR / f"{annotator}.csv"


def load_user_labels(annotator: str) -> dict[str, dict]:
    fp = get_label_path(annotator)
    if not fp.exists():
        return {}
    df = pd.read_csv(fp)
    return {r["doc_id"]: r.drop("doc_id").to_dict() for _, r in df.iterrows()}


def save_user_label(annotator: str, doc_id: str, labels: dict) -> None:
    fp = get_label_path(annotator)
    rows = load_user_labels(annotator)
    rows[doc_id] = labels
    pd.DataFrame([{"doc_id": k, **v} for k, v in rows.items()]).to_csv(
        fp, index=False, quoting=csv.QUOTE_MINIMAL, lineterminator="\n",
        encoding="utf-8",
    )


def main():
    st.set_page_config(page_title="M3 gold annotation", layout="wide")
    st.title("M3 — Gold-set ratification (100 docs)")

    annotator = os.environ.get("ANNOTATOR")
    if not annotator:
        annotator = st.text_input(
            "Annotator name (no spaces, e.g. 'fodor')",
            value=st.session_state.get("annotator", ""),
        ).strip()
        if not annotator:
            st.stop()
    st.session_state["annotator"] = annotator

    sample = load_sample()
    silver = load_silver_labels()
    user_labels = load_user_labels(annotator)

    n_done = sum(1 for d in sample["doc_id"] if d in user_labels)
    st.write(f"**Annotator:** `{annotator}`  •  Progress: {n_done} / {len(sample)}")
    st.progress(n_done / max(len(sample), 1))

    idx = st.session_state.get("idx", 0)
    col_prev, col_jump, col_next = st.columns([1, 2, 1])
    if col_prev.button("← Prev"):
        idx = max(0, idx - 1)
    if col_next.button("Next →"):
        idx = min(len(sample) - 1, idx + 1)
    idx = col_jump.number_input("Jump to doc", min_value=0,
                                max_value=len(sample) - 1, value=idx)
    st.session_state["idx"] = int(idx)

    row = sample.iloc[int(idx)]
    doc_id = row["doc_id"]
    silver_for = silver.get(doc_id, {})
    user_for = user_labels.get(doc_id, {})

    st.subheader(f"{doc_id} · {row['source']} · {row['date'].date() if hasattr(row['date'],'date') else row['date']}")
    st.caption(f"title: {row.get('title') or '(no title)'} • {row['n_words_clean']} clean words")

    with st.expander("Document text", expanded=True):
        st.write(row["text_clean"])

    st.markdown("### Per-aspect stance")
    new_labels = {}
    for a in ASPECTS:
        default = user_for.get(a) or silver_for.get(a, "absent")
        idx_default = LABELS.index(default) if default in LABELS else LABELS.index("absent")
        new_labels[a] = st.radio(
            f"**{a}**", LABELS, index=idx_default, horizontal=True, key=f"{doc_id}_{a}",
        )
    default_overall = user_for.get("overall") or silver_for.get("overall", "neutral")
    idx_o = OVERALL_LABELS.index(default_overall) if default_overall in OVERALL_LABELS else 2
    new_labels["overall"] = st.radio("**overall**", OVERALL_LABELS,
                                     index=idx_o, horizontal=True,
                                     key=f"{doc_id}_overall")

    if st.button("✅ Save & next", type="primary"):
        save_user_label(annotator, doc_id, new_labels)
        st.session_state["idx"] = min(len(sample) - 1, int(idx) + 1)
        st.rerun()


if __name__ == "__main__":
    main()
