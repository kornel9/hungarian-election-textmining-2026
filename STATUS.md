# M3 Build Status

**Compute:** local CPU (Cardiff XLM-R-base + NYTK HTS5 ensemble) for B1 + Phases C–G; Colab T4 GPU for Phase B2 ABSA.
**LLM verifier:** Anthropic Claude Haiku 4.5 (322 docs, $0.57)
**ABSA:** done on Colab T4 (`data_clean/absa_doc.csv`, 1585 docs / 100% per-source coverage)
**State-space (D5):** frequentist Kalman smoother (`statsmodels.UnobservedComponents`); an earlier PyMC NUTS implementation did not mix and was replaced.

---

## Headline numbers

### H1 — Direct-speech sentiment vs spread

Per-source mean ensemble sentiment: **Telex −0.167** (most negative — critical reporting on government), **Origo −0.033**, **Lázárinfó −0.018**, **Kormányinfó +0.051**, **Magyar Péter +0.060**. Telex has 65.8% of docs negative; Magyar Péter only 11%. Sign-agreement Cardiff↔NYTK is 80% on Telex, 45% on Lázárinfó (worst — long monologues confuse two-model ensemble).

### H2 — Media amplifier (Granger causality)

The strongest candidate signal is `thr_kormanyinfo` at lag 5: F=3.73, **analytic p=0.003** but **block-bootstrap p=0.080** (block=7 days, n=500; preserves weekly autocorrelation) and **Bonferroni-adjusted p=0.172** (15 series × 4 lags = 60 tests). **No series survives Bonferroni at α=0.05.** Honest reading: Kormányinfó's threat-framing is the strongest candidate in the corpus (no other series has even bootstrap p<0.10) but cannot be claimed as a robust causal mechanism on a 264-day panel.

VAR rebuilt with `thr_kormanyinfo` substituted for `sent_kormanyinfo` so the IRF tests the actually-significant variable; AIC selects lag=1 (vs lag=5 for the original sentiment-only VAR), giving smaller and faster-decaying impulse responses.

### H3 — framing asymmetry (per-aspect via ABSA)

**Headline finding (`tables/T_aspect_means.csv`):** Magyar Péter's `score_tisza_mp = +0.044` is the **only positive aspect score in the entire 5-source × 2-aspect dataset**. Cleanest direct evidence for asymmetric framing.

**Per-source per-aspect mean:**

| source | score_fidesz_orban | score_tisza_mp |
|---|---:|---:|
| Magyar Péter | -0.269 | **+0.044** ← unique |
| Kormányinfó | -0.349 | -0.142 |
| Lázárinfó | -0.104 | -0.199 |
| Origo | -0.060 | -0.179 |
| Telex | -0.157 | -0.147 |

**Lead-time at two granularities (`tables/T_leadtime.csv` for doc-level, `T_leadtime_aspect.csv` for ABSA):**

| source | per-aspect days before | doc-level days before | Δ |
|---|---:|---:|---|
| Origo | **242** | 233 | +9 |
| Magyar Péter | **225** | 127 | +98 |
| Telex | 192 | 244 | -52 |
| Lázárinfó | **172** ✓ crossed | never crossed | — |
| Kormányinfó | **148** ✓ crossed | never crossed | — |

**Three substantive findings under the per-aspect analysis:**

1. Magyar Péter's per-aspect signal catches that he framed Tisza positively much earlier than his doc-level sentiment showed; his early speeches mixed self-promotion with attacks → mixed overall, but per-aspect cleanly separates the two.
2. Both gov sources cross threshold under per-aspect (Lázár 172d, Kormányinfó 148d). The composite z[tisza_mp] − z[fidesz_orban] catches a relative shift in how gov speakers framed Tisza vs Fidesz over time, even though absolute polarity stayed negative.
3. Telex falls from 244 → 192 days. Per-aspect, Telex is nearly symmetric (-0.147 vs -0.157); its early "lead" was mostly an artifact of broad anti-government tone, not specifically pro-Tisza framing.

**Methodological lesson reported in §5:** doc-level polarity confounds "anti-government" with "pro-opposition"; the ABSA refinement disambiguates them.

### H4 — Calibration / post-mortem

Polymarket Brier mean **0.172** over the 38-week campaign, **final week 0.000** — the market called the Tisza victory correctly. The counterfactual Ridge ensemble is degenerate (constant outcome → intercept-only Ridge trivially achieves Brier 0; the bootstrap CI is reported but the test is uninformative under hindsight).

Predictive walk-forward (with naive baselines):

| Model | Acc | Brier |
|---|---:|---:|
| `baseline_mean_revert` (predict opposite of yesterday) | **60.8%** | **0.242** ← best |
| `logit_full` (sentiment + framing + spread lags) | 60.5% | 0.277 |
| `xgb_full` | 58.0% | 0.297 |
| `logit_basic` | 57.4% | 0.255 |
| `baseline_majority` | 46.4% | 0.256 |
| `baseline_momentum` | 39.2% | 0.263 |

**Mean-reversion baseline beats every ML variant on calibration.** The spread is mean-reverting on the daily horizon; language signals do not produce a predictive model that beats this simple statistical rule. Adding `× days_to_election` interactions (`logit_full_x`) hurts (overfitting).

Permutation importance on `xgb_full` shows the model leans on `spread_ret_1d` + `threat_score_telex` + `populism_score_telex` (Telex-driven), **not on the Granger-headline Kormányinfó threat index** — different mechanism than the Granger lag-5 result, indicating the H2 mechanism (if real) operates on a longer horizon than next-day prediction.

---

## Phase-by-phase status

| Phase | Status | Notes |
|---|---|---|
| A | done | corpus_master.csv (1668, 10), 1585 usable, 3.95M words, range 2025-06-18 → 2026-04-12 |
| A.1 | done | mp_jandapr.csv (267, 21); 264 with transcripts, 240 usable. 3 videos still failing on YouTube 429 (Eger×2, Siófok×1) — accepted loss |
| B1 | done | sentiment_doc.csv (1585, 14) |
| B2 | done on Colab T4 | `data_clean/absa_doc.csv` (1585, 6); 100% per-source coverage. 2 collapsed aspects (`fidesz_orban`, `tisza_mp`). Notebook: `absa_for_friend/absa_colab_V2.ipynb` |
| B3 | done | llm_stance.csv (322 rows), Haiku 4.5, $0.57, 0 errors |
| B4 | scaffolded | Streamlit annotation UI + Krippendorff α script ready; team must run with 2 annotators |
| B5 | done | sentiment_daily.csv (3960, 6); 5 sources × 3 aspects (overall + 2 ABSA) × 264 days |
| C  | done | 25 topics: 14 substantive (hand-labeled in English) + 11 filler (`LABEL_FILLER` prefix). Fig 3 auto-drops fillers. Fig 6 has topic centroids + source convex hulls. |
| C3 | done | framing_daily.csv (1320, 5). Per-source means: MP populism 6.37/1k, Origo threat 6.75/1k, Kormányinfó threat 4.50/1k. |
| D  | done | Fig 4 (xcorr lead-lag), Fig 5 (Granger heatmap with 3-tier marker for analytic / bootstrap / Bonferroni p<0.05), Fig 7 (VAR IRFs with `thr_kormanyinfo`), T3 + T3_bootstrap + T3_bonferroni, T_var_summary |
| D5 | done (Kalman) | Notebook 09 runs `src/state_space_kalman.py` — frequentist local-level Kalman smoother + per-source OLS loadings. β_s all near-zero (R² ≤ 6%). |
| D6 | done | Fig 8 event studies on 8 ex-post deterministically selected events. Placebo CAR test (1000 random non-event dates) → only **2 of 8 events** (Lázár Vác 2026-02-05 + election day) show CARs significantly different from placebo at p<0.05. T_events_placebo_p.csv. |
| E  | done | Fig 9 calibration, T4 — `baseline_mean_revert` wins Brier at 0.242, beats every ML variant. Fig 9b (permutation importance) shows xgb_full leans on Telex framing, not Kormányinfó. |
| F  | done | Fig 10, T_brier_by_week, T_leadtime, T_counterfactual_ci. Counterfactual ensemble flagged as degenerate (constant outcome). |
| G  | done | `paper/paper.docx`, `paper/paper.pdf`, `paper_filled.md`. 6 prose blocks drafted by team. |
| H  | done | README, Makefile, requirements.txt, requirements_gpu.txt, INSTALL.md, .gitignore |

---

## What needs you / your team before submission (priority)

1. **Review the 6 prose blocks in `paper/paper_filled.md`** (or directly in `paper.docx`).
2. **Two annotators run the Streamlit gold-set tool** (~2 hr each, 100 docs):
   ```powershell
   $env:ANNOTATOR = "fodor"     # then nagy / bence / flora
   streamlit run annotations/streamlit_app.py
   ```
   Pre-filled with LLM silver labels. After both are done: `python annotations/alpha.py` → Krippendorff α report.
3. **Build the actual 10-slide PPTX** from `slides/deck_outline.md`.

---

## Known issues / accepted limitations

- 3 MP videos never recovered captions (YouTube 429 rate-limit). Acceptable.
- Topic -1 outlier bucket holds ~50% of chunks (HDBSCAN normal behaviour). Substantive topics 0–24 are clean.
- Predictive accuracy is just-above-coin-flip (57–58%); a simple mean-reversion baseline beats every ML variant on calibration. Honest.
- Sentiment model domain shift — Cardiff trained on tweets, NYTK on HTS5 (mixed-source). Neither is political-news-specific.
- PyMC pinned to 5.10.4 because the latest bumped numpy to 2.x and broke pyarrow/bottleneck/numexpr in this environment. (D5 was ultimately replaced with a frequentist Kalman smoother — the PyMC chains did not mix.)
- 5-chunk-per-doc CPU sentiment cap on long Lázár / MP transcripts — the Colab T4 ABSA path drops the cap.

---

## Cost summary

| Item | Cost |
|---|---|
| LLM stance verifier (B3, 322 docs × Haiku 4.5) | $0.57 |
| **Total spend** | **$0.57** |
