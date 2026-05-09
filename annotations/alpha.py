"""B4 helper: Krippendorff α across annotators.

Usage:
    python annotations/alpha.py

Reads:  annotations/labels/*.csv  (each annotator's per-aspect labels)
Writes: annotations/krippendorff.txt  (α per aspect + overall)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.paths import ANNOTATIONS

ASPECTS = ["fidesz", "orban", "tisza", "magyar_peter", "overall"]
LABELS_DIR = ANNOTATIONS / "labels"


def label_matrix(label_csvs: list[Path], aspect: str) -> tuple[np.ndarray, list[str]]:
    """Return (k x n) matrix of integer-coded labels, one row per annotator."""
    frames = {p.stem: pd.read_csv(p).set_index("doc_id") for p in label_csvs}
    if not frames:
        return np.array([]), []
    all_ids = sorted(set().union(*[set(f.index) for f in frames.values()]))
    label_universe = sorted({
        v for f in frames.values() for v in f[aspect].dropna().unique()
    })
    L = {lbl: i for i, lbl in enumerate(label_universe)}
    rows = []
    for stem, f in frames.items():
        row = []
        for did in all_ids:
            if did in f.index and pd.notna(f.loc[did, aspect]):
                row.append(L[f.loc[did, aspect]])
            else:
                row.append(-1)
        rows.append(row)
    return np.array(rows), label_universe


def krippendorff_alpha_nominal(matrix: np.ndarray) -> float:
    """Krippendorff's α for nominal data with missing values (-1)."""
    if matrix.size == 0:
        return float("nan")
    try:
        import krippendorff
        m = matrix.astype(float)
        m[m < 0] = np.nan
        return float(krippendorff.alpha(reliability_data=m,
                                        level_of_measurement="nominal"))
    except ImportError:
        return _fallback_alpha(matrix)


def _fallback_alpha(matrix: np.ndarray) -> float:
    n_units = matrix.shape[1]
    pair_counts: dict[tuple[int, int], int] = {}
    unit_n = 0
    for j in range(n_units):
        col = matrix[:, j]
        col = col[col >= 0]
        if len(col) < 2:
            continue
        unit_n += 1
        for x in col:
            for y in col:
                if x != y or len(col) > 1:
                    pair_counts[(int(x), int(y))] = pair_counts.get((int(x), int(y)), 0) + 1
    if not pair_counts:
        return float("nan")
    total = sum(pair_counts.values())
    Do = sum(c for (a, b), c in pair_counts.items() if a != b) / total
    marg: dict[int, int] = {}
    for (a, b), c in pair_counts.items():
        marg[a] = marg.get(a, 0) + c
        marg[b] = marg.get(b, 0) + c
    grand = sum(marg.values())
    De = sum((m / grand) ** 2 for m in marg.values())
    De = 1 - De
    return 1 - Do / De if De > 0 else float("nan")


def main():
    label_csvs = sorted(LABELS_DIR.glob("*.csv"))
    if len(label_csvs) < 2:
        print(f"Need >= 2 annotators in {LABELS_DIR}. Found: {len(label_csvs)}.")
        return
    print(f"Annotators: {[p.stem for p in label_csvs]}")
    lines = [f"Annotators: {[p.stem for p in label_csvs]}", ""]
    for aspect in ASPECTS:
        m, universe = label_matrix(label_csvs, aspect)
        alpha = krippendorff_alpha_nominal(m)
        agreed = (m.shape[1] if m.size else 0)
        lines.append(f"{aspect:14s}  α = {alpha:6.3f}   labels={universe}   n={agreed}")
    out_path = ANNOTATIONS / "krippendorff.txt"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
