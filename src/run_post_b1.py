"""End-to-end driver for everything after B1 + C have produced their CSVs.

Runs:
    1. B5 daily indices
    2. notebooks 02 (sentiment), 06 (topics), 08 (D), 10 (E), 11 (F)
    3. paper compiler
    4. updates STATUS.md final timestamp

Usage: python src/run_post_b1.py

All notebook executions are non-fatal — a single notebook failure logs to
stdout and the chain continues so partial results still ship in `paper.docx`.
"""
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.paths import DATA_CLEAN, NOTEBOOKS, PAPER  # noqa: E402


def run(cmd: list[str], cwd: Path | None = None, label: str = "") -> bool:
    label = label or " ".join(cmd[:3])
    print(f"\n=== {label} ===\n  cmd: {' '.join(cmd)}", flush=True)
    t0 = time.time()
    try:
        r = subprocess.run(cmd, cwd=cwd, check=False, env=os.environ.copy())
        ok = (r.returncode == 0)
    except Exception as e:
        print(f"  EXC {label}: {type(e).__name__}: {e}", flush=True)
        ok = False
    print(f"  -> {'OK' if ok else 'FAIL'}  ({time.time() - t0:.0f}s)", flush=True)
    return ok


def main():
    py = sys.executable
    results = {}

    # B5 daily indices
    if (DATA_CLEAN / "sentiment_doc.csv").exists():
        results["b5_daily"] = run([py, str(ROOT / "src" / "daily_indices.py")],
                                   cwd=ROOT, label="B5 daily indices")
    else:
        print("\n[skip B5] sentiment_doc.csv not found; B1 must finish first.")
        results["b5_daily"] = False

    # Notebooks (order matters for cross-references)
    nbs = [
        ("02_sentiment_doc_level.ipynb",      "B1 plots"),
        ("06_bertopic_and_populism.ipynb",    "C topics + framing plots"),
        ("07_umap_narrative.ipynb",           "Fig 6 UMAP narrative scatter"),
        ("08_xcorr_granger_var.ipynb",        "D time-series + causal"),
        ("12_event_studies.ipynb",            "Fig 8 event studies"),
        ("10_predictive_walkforward.ipynb",   "E walk-forward predictive"),
        ("11_calibration_and_postmortem.ipynb","F calibration + lead-time"),
        ("09_bayesian_state_space.ipynb",     "D5 PyMC state-space (slow!)"),
    ]
    for nb, label in nbs:
        nb_path = NOTEBOOKS / nb
        if not nb_path.exists():
            print(f"\n[skip] {nb} missing")
            continue
        results[nb] = run(
            ["jupyter", "nbconvert", "--to", "notebook",
             "--execute", str(nb_path), "--output", nb,
             "--ExecutePreprocessor.timeout=600"],
            cwd=ROOT, label=label,
        )

    # Paper compile
    results["paper"] = run([py, str(ROOT / "paper" / "compile_paper.py")],
                            cwd=ROOT, label="G paper compile")

    print("\n\n=== SUMMARY ===")
    for k, v in results.items():
        print(f"  {k:50s} {'OK' if v else 'FAIL'}")


if __name__ == "__main__":
    main()
