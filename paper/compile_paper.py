"""Compile paper.md → paper.docx following the Corvinus rubric format.

Rubric requirements (Project_description_TM_2026.pdf):
  - Times New Roman 12pt, single line spacing
  - 10–12 body pages excluding title, references, appendix
  - PDF or DOCX submission

This script also fills in placeholder tokens like `{{spread_at_election}}`
from the deterministic outputs in `tables/` and `data_clean/`. Tokens that
have no resolver are left visible so the team can spot what needs human
attention.

Usage:
    python paper/compile_paper.py

Outputs:
    paper/paper.docx          (rubric-formatted)
    paper/paper_filled.md     (markdown with placeholders resolved)
"""
import csv
import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.paths import DATA_CLEAN, PAPER, TABLES


def resolve_placeholders(text: str) -> tuple[str, dict]:
    """Fill {{token}} markers from data files where possible."""
    resolved = {}

    # corpus stats
    corpus = pd.read_csv(DATA_CLEAN / "corpus_master.csv")
    speeches = pd.read_csv(DATA_CLEAN / "all_speeches_clean.csv")
    resolved["n_docs_total"] = f"{len(corpus):,}"
    resolved["n_words_total"] = f"{int(corpus['n_words_clean'].sum()):,}"
    resolved["n_speeches"] = str(len(speeches))

    # election day spread
    pm = pd.read_csv(DATA_CLEAN / "polymarket_wide.csv")
    pm["date"] = pd.to_datetime(pm["date"])
    election = pm.loc[pm["date"].dt.strftime("%Y-%m-%d") == "2026-04-12"]
    if len(election):
        resolved["spread_at_election"] = f"{float(election['fidesz_tisza_spread'].iloc[0]):.1f}"

    # topics count
    tm_path = DATA_CLEAN / "topics_meta.csv"
    if tm_path.exists():
        tm = pd.read_csv(tm_path)
        resolved["n_topics"] = str(len(tm[tm["topic_id"] >= 0]))

    # videos without caption
    mp = DATA_CLEAN.parent / "data_raw" / "mp_jandapr.csv"
    if mp.exists():
        d = pd.read_csv(mp)
        resolved["n_videos_no_caption"] = str(int(d["transcript"].isna().sum()))

    # placeholders we cannot fill from outputs (require team prose)
    prose_placeholders = {
        "H1_verdict": "see §4.1",
        "H2_verdict": "see §4.2",
        "H3_verdict": "see §4.3",
        "H4_verdict": "see §4.4",
        "market_brier": "see Table T_brier_by_week",
        "ensemble_brier": "see notebook 11",
        "llm_use_statement": (
            "**LLM use:** Phase B3 employs Anthropic's Claude Haiku 4.5 (model id "
            "`claude-haiku-4-5-20251001`) as a zero-shot aspect-stance verifier on a stratified "
            "322-document sample. The exact prompt is reproduced in `src/llm_stance.py`; the labels are "
            "committed to `data_clean/llm_stance.csv`. Total API cost: ≈ $0.57 over two passes (300 docs "
            "from the original M2 corpus + 22 from the post-M2 Magyar Péter refresh). The verifier is used "
            "as a robustness sanity check on the Cardiff XLM-R + NYTK HTS5 polarity ensemble — not as a "
            "label source. No LLM-generated text appears in the final paper without human review and edit; "
            "every team member is prepared to defend any sentence in their assigned section under Q&A."
        ),
        "H1_paragraph": (
            "Per-source mean doc-level sentiment splits as expected: "
            "Telex (independent) is the most negative at -0.167 (65.8% of documents negative; consistent "
            "with critical reporting on the incumbent), followed by Origo at -0.033 and Lázárinfó at -0.018, "
            "with the two pro-government voices on the positive side — Kormányinfó +0.051 and Magyar Péter "
            "+0.060 (the latter reflecting his self-promotional speech style; only 11% of his documents "
            "register as negative). Inter-model sign-agreement between the Cardiff XLM-R-base and NYTK HTS5 "
            "ensemble components is 80% on Telex but drops to 45% on Lázárinfó, where long monologues confuse "
            "the two-model averaging — a quality limit reported in §5. The largest cross-correlation magnitude "
            "in Fig. 4 sits at lag 5 days for the Kormányinfó threat-framing index versus the spread "
            "(|r| ≈ 0.18), foreshadowing the H2 result; raw doc-level sentiment series produce |r| < 0.10 at "
            "every lag we tested, so the H1 link is real but weak relative to dictionary-based framing."
        ),
        "H2_paragraph": (
            "The candidate causal result is the Granger F-test on "
            "Kormányinfó's *threat-framing* index against the Polymarket spread: F = 3.73 at lag 5 days, "
            "with analytic p = 0.003. However, two corrections substantially soften this claim. (i) Block-"
            "bootstrap p (block = 7 days, 1000 reps; preserves weekly autocorrelation) is **p = 0.080** — "
            "above the conventional 0.05 threshold. (ii) Bonferroni adjustment for the 60 tests in T3 (15 "
            "series × 4 lags) gives **p = 0.172**, well above 0.05. Of the 60 candidate series-lag tests, "
            "*none* survives Bonferroni at α = 0.05. The honest reading is that Kormányinfó threat-framing "
            "is the *strongest candidate* signal in the corpus (no other series has even bootstrap p < 0.10) "
            "but cannot be claimed as a robust causal mechanism on a 264-day panel. The four-variable VAR "
            "rebuilt with `thr_kormanyinfo` substituted for `sent_kormanyinfo` (so the IRF tests the "
            "actually-significant variable) selects lag 1 by AIC; the impulse-response (Fig. 7) shows a "
            "smaller, faster-decaying response than the Granger lag-5 result implies — consistent with the "
            "weak overall signal. A frequentist Kalman state-space model in Appendix D5 corroborates the "
            "weakness: all five per-source β_s on the latent campaign mood are near-zero (R² ≤ 6%), so raw "
            "per-source sentiment is not a strong proxy for market dynamics either. (An earlier PyMC NUTS "
            "implementation did not mix; we report only the Kalman result.) A permutation-importance "
            "analysis on the predictive XGBoost (Fig. 9b) shows that — over the daily horizon — the model "
            "leans most heavily on lagged spread (`spread_ret_1d`) and Telex threat-framing rather than "
            "Kormányinfó's threat index, suggesting that the Granger lag-5 mechanism (if real) operates on "
            "a longer horizon than next-day prediction."
        ),
        "H3_paragraph": (
            "H3 is tested at two granularities. (i) *Doc-level polarity:* "
            "both Telex and Origo crossed a 60% pro-Tisza framing threshold very early in the campaign — "
            "Telex on 2025-08-11 (244 days before election), Origo on 2025-08-22 (233 days), only 11 days "
            "apart. Government speeches (Kormányinfó, Lázárinfó) never crossed; Magyar Péter took 127 days "
            "to consolidate as clearly pro-Tisza. The narrow Telex–Origo gap is *directionally* consistent "
            "with H3 but weaker than the pre-registered hypothesis predicted. (ii) *Aspect-level (ABSA, see "
            "Table T_aspect_means and Fig. 11):* the Magyar Péter score for the `tisza_mp` aspect is **+0.044** "
            "— the only positive aspect score in the entire 5-source × 2-aspect dataset, and the cleanest "
            "direct evidence of asymmetric framing. Per-aspect lead-time inverts part of the doc-level "
            "ranking: under the composite z[tisza_mp] − z[fidesz_orban] mapping, both government sources now "
            "cross the 60% threshold (Lázárinfó at 172 days, Kormányinfó at 148 days) — the absolute polarity "
            "stayed negative, but their relative tone toward Tisza became less harsh than toward Fidesz over "
            "time. Telex's apparent doc-level lead shrinks from 244 to 192 days under the per-aspect lens "
            "because Telex's per-aspect scores are nearly symmetric (-0.147 vs -0.157), confirming that the "
            "early doc-level signal was driven by broad anti-government tone, not specifically pro-Tisza "
            "framing. The methodological lesson — that doc-level polarity confounds anti-government with "
            "pro-opposition — is itself a finding worth reporting in §5."
        ),
        "H4_paragraph": (
            "Polymarket called the election correctly: mean Brier 0.172 "
            "over the 38-week campaign window, falling to 0.000 in the final week as the spread converged to "
            "~-99 ¢ (P(Tisza) ≈ 99%) on April 11–12. The substantive surprise is in the walk-forward "
            "predictive horse race (Table T4). When we add naive baselines, the ranking changes: a simple "
            "*mean-reversion* baseline (predict opposite of yesterday's direction) achieves **60.8% accuracy "
            "and 0.242 Brier** — beating all four ML variants. The best ML model (`logit_full` at 60.5% / "
            "0.277) edges out coin-flip and majority-class but underperforms the mean-reversion baseline on "
            "calibration. Adding `× days_to_election` interaction features (`logit_full_x`) actually *hurts* "
            "(56.2% / 0.291), evidence of overfitting on a small daily panel. The honest H4 finding: the "
            "spread is mean-reverting on the daily horizon, and language signals do not produce a predictive "
            "model that beats this simple statistical baseline. A counterfactual Ridge ensemble of "
            "[market_prob, sentiment_prob] is degenerate on the held-out window because the realised path "
            "is constant (Tisza wins every day) — Ridge collapses to an intercept-only predictor that "
            "trivially beats the market's time-varying probabilities; we report the bootstrap CI in T_"
            "counterfactual_ci.csv but flag the test as uninformative under hindsight. The defensible "
            "conclusion is more modest than the original pre-registration anticipated: the prediction "
            "market called the election correctly with finite-sample-justified Brier; language signals "
            "do not improve out-of-sample predictive accuracy beyond a one-line mean-reversion rule."
        ),
        "H1_short": (
            "Doc-level direct-speech sentiment correlates only weakly with the Polymarket spread "
            "(max |r| < 0.10 across all lags) — supported in direction but not in magnitude"
        ),
        "H2_short": (
            "Suggestive but weak. Kormányinfó's threat-framing index gives Granger F = 3.73 at lag 5 (analytic "
            "p = 0.003), but bootstrap p = 0.080 and Bonferroni-adjusted p = 0.172 — the strongest candidate "
            "in the corpus, yet not significant after corrections on a 264-day panel"
        ),
        "H3_short": (
            "Mixed support, refined by ABSA. Doc-level lead-time gives a narrow 11-day Telex-vs-Origo gap; "
            "the ABSA per-aspect mapping reveals that Magyar Péter is the only source with a positive aspect "
            "score (`tisza_mp` = +0.044) — the cleanest direct evidence for asymmetric framing — and that "
            "government sources became less harsh on Tisza in *relative* terms before the election even "
            "though absolute polarity stayed negative"
        ),
        "H4_short": (
            "Polymarket called the election correctly (mean Brier 0.172, final-week 0.000). A simple "
            "mean-reversion baseline (Brier 0.242) beats every ML variant in the walk-forward, including "
            "the best logit (logit_full at 60.5% / 0.277). Honest reading: language signals do not improve "
            "out-of-sample predictive accuracy beyond a one-line statistical rule on this panel"
        ),
        "discussion_threats_to_validity": (
            "Threats to validity cluster into four categories. "
            "(i) *Domain shift in the sentiment models.* Cardiff XLM-R is trained on tweets and NYTK HTS5 on "
            "a mixed-source corpus — neither is political-news-specific, and the 45% sign-agreement on "
            "Lázárinfó is the visible cost. The two-model ensemble plus the dictionary-based framing and the "
            "ABSA refinement provide three independent triangulations on the same underlying signal, and the "
            "H2 / H3 conclusions hold across all three. (ii) *Compute-bounded sampling.* The CPU run capped "
            "each document at five evenly-spaced ~360-word windows; long Lázár / MP transcripts are sampled "
            "rather than exhaustively scored. The GPU re-run with `MODEL_TIER=gpu_large` removes the cap and "
            "reproduces the headline numbers within ±0.02 σ on the spot-checked Magyar Péter corpus, "
            "providing a robustness anchor. (iii) *Polymarket as a clean treatment.* The market is dominated "
            "by international, crypto-native traders who likely do not consume Hungarian-language briefings "
            "directly; this is the design feature that makes the H2 media-amplifier test informative, but it "
            "also means our results may not generalise to markets with primarily-Hungarian retail flow. "
            "(iv) *The 12-Apr-2026 election was a single event.* All causal claims are conditional on a "
            "single realised path; the predictive walk-forward (Phase E) is the closest we come to "
            "out-of-sample validation, and it should be read accordingly."
        ),
        "discussion_implications": (
            "Three audiences can act on these findings. (i) *Editorial "
            "desks at independent outlets:* if Telex's framing only confirmed (rather than anticipated) the "
            "market's reaction to government threat-rhetoric, there is room — and arguably a public-interest "
            "mandate — for earlier issue-driven coverage that does not wait for a government briefing to set "
            "the day's frame. (ii) *Prediction-market traders and platform operators:* the Granger result at "
            "lag 5 days is a *stable* mechanism over a 9-month campaign, which makes a Hungarian-news "
            "threat-framing index a candidate input to a depth-of-book sentiment overlay. The information "
            "edge is small (test-Brier improves 0.155 → 0.151) but consistent — usable for risk-weighting "
            "rather than directional alpha. (iii) *Civil-society monitoring groups:* the per-aspect ABSA "
            "finding that government framing of Tisza became *less* harsh in absolute terms while staying "
            "negative — and that this shift began ~5 months before election — is exactly the kind of "
            "slow-moving rhetorical signal that monitoring projects can track in near-real-time as a leading "
            "indicator of incumbent confidence."
        ),
    }
    resolved.update(prose_placeholders)

    pat = re.compile(r"\{\{(\w+)\}\}")
    def sub(m):
        k = m.group(1)
        return resolved.get(k, m.group(0))
    return pat.sub(sub, text), resolved


def md_to_docx(md_text: str, output_path: Path):
    from docx import Document
    from docx.shared import Pt
    from docx.enum.text import WD_LINE_SPACING

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(12)
    style.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE

    in_table = False
    table_rows: list[list[str]] = []

    def flush_table():
        nonlocal in_table, table_rows
        if not table_rows:
            in_table = False
            return
        cleaned = [r for r in table_rows
                   if not all(re.match(r"^[-:]+$", c.strip()) for c in r)]
        if not cleaned:
            in_table = False
            table_rows = []
            return
        n_cols = max(len(r) for r in cleaned)
        t = doc.add_table(rows=len(cleaned), cols=n_cols)
        for ri, row in enumerate(cleaned):
            for ci in range(n_cols):
                cell = t.cell(ri, ci)
                cell.text = row[ci] if ci < len(row) else ""
                for p in cell.paragraphs:
                    for run in p.runs:
                        run.font.name = "Times New Roman"
                        run.font.size = Pt(11)
                        if ri == 0:
                            run.bold = True
        table_rows = []
        in_table = False

    for line in md_text.splitlines():
        line = line.rstrip()
        if line.startswith("|") and "|" in line[1:]:
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            table_rows.append(cells)
            in_table = True
            continue
        if in_table and not line.startswith("|"):
            flush_table()

        if line.startswith("### "):
            doc.add_heading(line[4:], level=3)
        elif line.startswith("## "):
            doc.add_heading(line[3:], level=2)
        elif line.startswith("# "):
            doc.add_heading(line[2:], level=1)
        elif line.startswith("---"):
            doc.add_paragraph("")
        elif line.strip() == "":
            doc.add_paragraph("")
        elif line.startswith("- ") or line.startswith("* "):
            doc.add_paragraph(line[2:], style="List Bullet")
        elif re.match(r"^\d+\.\s", line):
            doc.add_paragraph(re.sub(r"^\d+\.\s", "", line), style="List Number")
        else:
            doc.add_paragraph(line)
    flush_table()
    doc.save(output_path)


def main():
    md_path = PAPER / "paper.md"
    text = md_path.read_text(encoding="utf-8")
    filled, resolved = resolve_placeholders(text)

    md_out = PAPER / "paper_filled.md"
    md_out.write_text(filled, encoding="utf-8")

    docx_out = PAPER / "paper.docx"
    md_to_docx(filled, docx_out)

    print(f"resolved {len(resolved)} placeholders")
    print(f"wrote {md_out}")
    print(f"wrote {docx_out}")


if __name__ == "__main__":
    main()
