"""C3: Hand-curated populism / threat framing dictionary.

Hungarian populist + threat-framing lexicon (~60 entries). Two daily indices:
  - populism_score = mean per-doc populism term frequency / 1000 words
  - threat_score   = mean per-doc threat term frequency / 1000 words

Categories follow the comparative-politics literature on populist discourse
(Mudde 2004, Hawkins 2009, Aslanidis 2018) adapted to the 2026 Hungarian
election context.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Iterable

import numpy as np
import pandas as pd

# People-vs-elite framing (us-vs-them, sovereignty, nationalism)
# Stems chosen so \w* in _compile_terms catches morphological variants
# (e.g. "lop" matches lopnak, ellopnak, elloptak, loptak, lopott).
POPULISM_TERMS = [
    "nép", "magyar emberek", "nemzet", "haza", "hazaárul",
    "elit", "globális elit", "liberális elit", "brüsszeli elit",
    "globalist", "soros",
    "elit szembe", "elit ellen", "rendszerváltás",
    "magyar érdek", "nemzeti szuverenitás", "nemzeti sors",
    "korrupt elit", "korrupt politikus", "korrupciós", "lop",
    "bürokrata", "bürokrácia",
    "eszközölik", "kihasznál", "becsap", "mosakszik",
    "valódi", "igazi magyar", "őszinte",
    "döntsenek a magyarok", "magyar emberek döntik el",
]

# Threat / fear / security framing
THREAT_TERMS = [
    "veszély", "veszélyez", "fenyege", "támadás", "támadnak",
    "háború", "háborús", "nato",
    "migráns", "migráció", "migránssimog", "illegális",
    "terror", "terrorista",
    "lebomb", "tönkretesz", "elvesz", "elveszít",
    "katasztrof", "összeoml", "csőd",
    "válság", "krízis",
    "bevándor", "bevándorolt",
    "drog", "kábítószer",
    "lgbt", "gender", "genderőrület", "genderpropaganda",
    "ellenség", "ellenségkép",
    "elragadnak", "kifoszt",
    "bűnöz", "bűncselekmény",
    "diktatúra", "rendőrállam", "szovjet",
]


def _normalize(s: str) -> str:
    if not isinstance(s, str):
        return ""
    s = unicodedata.normalize("NFKC", s).lower()
    return re.sub(r"\s+", " ", s)


def _compile_terms(terms: list[str]) -> re.Pattern:
    parts = [re.escape(_normalize(t)) for t in terms]
    return re.compile("|".join(rf"\b{p}\w*" for p in parts), re.IGNORECASE | re.UNICODE)


POPULISM_RE = _compile_terms(POPULISM_TERMS)
THREAT_RE = _compile_terms(THREAT_TERMS)


def doc_scores(text: str, n_words: int | None = None) -> dict[str, float]:
    norm = _normalize(text)
    if n_words is None:
        n_words = max(1, len(norm.split()))
    pop = len(POPULISM_RE.findall(norm))
    thr = len(THREAT_RE.findall(norm))
    return {
        "populism_count": pop,
        "threat_count": thr,
        "populism_per_1k": 1000.0 * pop / max(n_words, 1),
        "threat_per_1k": 1000.0 * thr / max(n_words, 1),
    }


def score_corpus(corpus: pd.DataFrame, text_col: str = "text_clean",
                 n_col: str = "n_words_clean") -> pd.DataFrame:
    rows = []
    for _, r in corpus.iterrows():
        s = doc_scores(r[text_col] or "", r[n_col] or 1)
        s["doc_id"] = r["doc_id"]
        rows.append(s)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    test = (
        "A migránsválság veszélyezteti a magyar embereket. "
        "Brüsszel és a globalista elit szembe áll a nemzeti szuverenitással. "
        "A bevándorlás háborúhoz vezet és terrorveszélyt jelent."
    )
    print(doc_scores(test))
