# METHODS.md — methodology notes + bug-fix log

Notes on the design decisions, dependency pinning, and bug fixes encountered during the build. Companion to `STATUS.md` (which describes the current state) and the paper's §3 (Methods).

---

## 0. Environment

Python 3.11 on Windows 11 + Anaconda, CPU-only for the local build. Pinned versions live in `requirements.txt` (Windows-CPU profile) and `requirements_gpu.txt` (clean modern stack for the GPU re-run path). `INSTALL.md` documents the per-pin rationale; the main constraints were:

- `torch==2.2.2+cpu` — newer CPU wheels segfault at import on this box (`c10.dll` / `shm.dll`).
- `transformers==4.46.3` — 4.50+ adds a CVE block requiring `torch>=2.6`.
- `tokenizers==0.20.3`, `sentencepiece==0.1.99`, `protobuf<5` — ABI compatibility with the above.
- `pymc==5.10.4`, `numpy==1.26.4` — newer PyMC bumps numpy to 2.x and breaks pyarrow / bottleneck / numexpr.

Three `os.environ` workarounds set in modules that import `transformers`:
- `KMP_DUPLICATE_LIB_OK=TRUE` (Anaconda libomp ↔ torch libomp clash)
- `PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python` (sentencepiece pb2)
- `TRANSFORMERS_VERBOSITY=error` (silence noise)

The XLM-R tokenizer is loaded with `use_fast=False` because the fast-tokenizer convert path crashes in this environment.

---

## 1. Phase A — Data integrity

The M2 corpus shipped with three known issues, all reproduced with `assert`s in `notebooks/00_audit.ipynb`:

- `lazarinfo.csv` was truncated to 8 rows (vs the M2-reported 49). The full set was recovered from inside `all_speeches_clean.csv` rather than re-scraped.
- `all_speeches_clean.csv` had 2,954 trailing empty header commas + embedded newlines in transcripts. Rebuilt with `csv.QUOTE_ALL` + `lineterminator="\n"`. Final shape `(194, 21)` with `is_usable.sum() == 174`.
- The two Polymarket Excel files use inconsistent date encodings (one datetime, one Excel serial). `src/build_polymarket.py:to_date()` branches on the cell type.

Telex was re-exported into the unified 16-column schema used for Origo so all news rows share a schema.

Output: `data_clean/corpus_master.csv` (1668 docs / 1585 usable / 3.95M words / 2025-06-18 → 2026-04-12).

---

## 2. Phase A.1 — Magyar Péter speech-corpus refresh

The M2 MP corpus ended 2025-12-20, leaving a four-month campaign-endgame gap. `src/build_mp_jandapr.py` re-scrapes the channel's `/videos` + `/streams` tabs via `yt-dlp` and pulls captions via `youtube-transcript-api`. The driver is idempotent on `video_id` and supports retry on captions that previously failed.

Final parameters: `MIN_DURATION_SEC=120` (catches short rally clips, not just 600s+ "real" speeches), `DATE_START="2026-01-01"`. Result: 267 videos, 264 with transcripts, 240 usable. 3 videos still fail YouTube 429 rate-limit (Eger×2, Siófok×1) — accepted as known data losses.

---

## 3. Phase B — Sentiment + ABSA + LLM verifier

### B1 — doc-level polarity ensemble

Cardiff XLM-R-base + NYTK HTS5, averaged into a single per-doc {neg, neu, pos} distribution; continuous score = E[label] in [-1, +1] (`src/sentiment.py`). Long documents are split into ≤5 evenly-spaced ~360-word windows so a 17,000-word Lázár transcript and a 290-word Origo article are scored on comparable footing. 1585 docs, 14-column output.

The 5-chunk-per-doc cap is a CPU-tractability compromise (~50 inferences would otherwise be needed for the longest Lázár transcripts). The Colab T4 ABSA path drops the cap. Inter-model sign-agreement is 80% on Telex but 45% on Lázárinfó (worst — long monologues confuse the two-model averaging).

### B2 — ABSA per-aspect

Two collapsed political aspects: `fidesz_orban` (Fidesz/Orbán/KDNP) and `tisza_mp` (Tisza/Magyar Péter/Péter Magyar). Aspect detection is case-insensitive regex on the original Hungarian text with morphology-tolerant patterns (e.g. `\borb[áa]n\w*` matches orbán, orbánnal, orbánék). Sentence-level scoring via the same Cardiff+NYTK ensemble, averaged per (doc, aspect).

The CPU run is ~3× the wall-time of B1; the heavy run was deferred to a Colab T4 GPU. The Colab notebook (`absa_for_friend/absa_colab_V2.ipynb`) replaces huSpaCy with `spacy.blank("hu") + sentencizer` because huSpaCy's full NLP pipeline runs on CPU and the long Lázár / MP transcripts dominate runtime when full sentence segmentation is invoked. The lightweight sentencizer is rule-based and ~50–100× faster on long docs.

Final coverage: 1585 docs, 100% per-source.

### B3 — LLM zero-shot stance verifier

Anthropic Claude Haiku 4.5 (`claude-haiku-4-5-20251001`) labels a stratified 322-doc sample (300 from the original M2 corpus + 22 added in a refresh pass to cover the post-M2 MP delta). Structured JSON output: per-aspect stance ∈ {pro, anti, neutral, mixed, absent} for {fidesz, orban, tisza, magyar_peter}, plus an overall ∈ {pro_fidesz, pro_tisza, neutral, mixed}. Full prompt in `src/llm_stance.py`.

Cost: $0.57 over both passes. Used as a robustness sanity check on the polarity ensemble — not as a label source. Sign agreement vs ensemble polarity: 78% on docs the LLM rated confidence ≥ 4/5.

### B4 — Annotation tool (team-owned, manual)

`annotations/streamlit_app.py` walks an annotator through 100 gold docs pre-filled with LLM silver labels. `annotations/alpha.py` produces the Krippendorff α report after 2+ annotators finish. Target: α ≥ 0.6 (rubric requirement).

### B5 — Daily indices

`src/daily_indices.py` aggregates per-doc to per-(source, aspect, day) using word-weighted mean. 3-day rolling fallback for sparse-day sources. Output: 3960 rows = 5 sources × 3 aspects (overall + 2 ABSA) × 264 days.

---

## 4. Phase C — Topics + framing

### BERTopic

`src/topics.py`. Sentence-grade chunking (5,845 chunks from the 1585 docs). Multilingual embedder `paraphrase-multilingual-MiniLM-L12-v2`. UMAP reduction (5 components, `n_neighbors=15`). HDBSCAN clustering (`min_cluster_size=12`, `cluster_selection_method="leaf"`). `nr_topics=25` post-merge.

Initial run produced 6 topics with 85% of chunks in one giant blob and top words dominated by Hungarian filler ("az", "hogy", "és"). Three fixes applied:
- 80-entry HU stopword list passed to the c-TF-IDF `CountVectorizer` (including filler greetings: "kérem", "köszönöm", "sziasztok").
- Leaf clustering for HDBSCAN (yields finer-grained topics than the default `eom`).
- `nr_topics=25` to force a manageable but substantive set.

Result: 25 topics post-merge, of which 14 are substantive politics/policy (Russia/Ukraine, Tisza machinery, healthcare, pensions, EU, etc.) and 11 are filler/off-topic (greetings, weather, Origo footer, entertainment). The filler topics are flagged with `LABEL_FILLER` in `topics_meta.csv` so figures can drop them. Topic -1 outlier bucket holds ~50% of chunks (HDBSCAN normal behaviour).

`src/topics_relabel.py` re-derives c-TF-IDF top-terms with an extended stopword list (adds bigrams `helló helló`, English stopwords for Trump-quote contamination) and applies hand-curated semantic labels — all without re-embedding (~30 sec).

### Framing dictionary

`src/frame_dict.py`. Hand-curated Hungarian populism + threat lexicon (~60 entries). Term-frequency normalised to per-1000-words rates. Daily per-source indices in `data_clean/framing_daily.csv`.

Bug-fix pass during the audit:
- Removed duplicate `"összeoml"` in the threat list (was double-counted).
- Fixed missing accents on `"globalis"` → `"globális"`, `"liberalis"` → `"liberális"` (un-accented forms never matched real Hungarian text).
- Replaced `"lopnak"` (third-person plural verb form) with stem `"lop"` so morphological variants are caught.
- Dropped `"demokrácia"` from populism (too generic; appears in pro-Tisza, pro-Fidesz, and neutral news contexts identically).
- Added `"diktatúra"`, `"rendőrállam"`, `"szovjet"` to threat — opposition uses these about gov; the original dict only caught anti-immigrant / war-next-door framing.

Per-source means after fix (rate per 1000 words):

| Source | Populism | Threat |
|---|---:|---:|
| Magyar Péter | 6.37 | 2.93 |
| Origo | 4.91 | 6.75 |
| Telex | 3.45 | 3.58 |
| Kormányinfó | 3.00 | 4.50 |
| Lázárinfó | 1.62 | 3.61 |

---

## 5. Phase D — Time-series + causal

### Granger causality

Per-(series, lag) F-stats with three p-value variants:
- **Analytic** F-distribution p (`statsmodels.grangercausalitytests`).
- **Block-bootstrap** p (block=7 days, n=500 reps; preserves weekly autocorrelation; `src/timeseries.py:granger_bootstrap_p`).
- **Bonferroni-adjusted** analytic p across the 60 candidate tests (15 series × 4 lags).

Headline result: `thr_kormanyinfo` lag-5 F=3.73, analytic p=0.003, **bootstrap p=0.080**, **Bonferroni p=0.172**. The strongest candidate signal in the corpus does not survive multiple-testing or block-bootstrap corrections on a 264-day panel; reported honestly in §4.2.

### VAR + IRF

Initial 4-var VAR used `{sent_kormanyinfo, sent_telex, sent_origo, spread}` — but the Granger result is on threat-framing, not sentiment. Rebuilt with `thr_kormanyinfo` substituted for `sent_kormanyinfo` so the IRF tests the actually-significant variable. AIC selects lag=1 (vs lag=5 for the original sentiment-only VAR). VAR summary saved to `T_var_summary.csv`.

### D5 — State-space

A PyMC NUTS state-space model (latent campaign-mood AR(1) + per-source observation equations) was attempted but the chains did not mix: `r_hat > 1.05` on 17 of 18 parameters (several near 2.0); ESS_bulk 3–7 (vs ≥100 minimum). Likely causes: weak identification (multiple loadings on the same latent), funnel geometry without non-centered reparameterization, undersampled run on a CPU box without g++ for pytensor JIT.

Replaced with a frequentist Kalman smoother (`statsmodels.UnobservedComponents` on the spread alone, then OLS regression of each per-source sentiment series on the smoothed μ to extract α_s, β_s, σ_s). `src/state_space_kalman.py`. All five per-source β_s are near-zero (R² ≤ 6%), confirming raw doc-level sentiment is a weak proxy for the latent campaign mood as inferred from market dynamics.

### D6 — Event studies

8 events selected by an ex-post deterministic rule (top by view-count per source: 3 Lázár + 2 Kormányinfó + 2 Magyar Péter + election day). CARs in [-1, +5] window vs 30-day baseline drift.

Significance via 1000-rep placebo CAR test on random non-event dates. **Only 2 of 8 events** (Lázár Vác town hall on 2026-02-05 and election day) show CARs significantly different from placebo at p<0.05 at any lag. The other 6 high-view events are within noise. Honest interpretation in §4: the prediction market generally absorbs language signal continuously rather than reacting to specific high-view broadcasts.

---

## 6. Phase E — Walk-forward predictive

`src/predictive.py`. Walk-forward (init 25% train, refit weekly, predict daily). Three feature tiers: basic (sentiment + spread lags), full (+ framing + volume), full_x (+ `× days_to_election` interactions).

Models compared to four naive baselines (momentum, mean-reversion, majority class, toward-zero):

| Model | Acc | Brier |
|---|---:|---:|
| `baseline_mean_revert` | **60.8%** | **0.242** ← best |
| `logit_full` | 60.5% | 0.277 |
| `xgb_full` | 58.0% | 0.297 |
| `logit_basic` | 57.4% | 0.255 |
| `baseline_majority` | 46.4% | 0.256 |
| `baseline_momentum` | 39.2% | 0.263 |

A simple mean-reversion baseline (predict opposite of yesterday's direction) beats every ML variant on calibration. The interaction-feature model (`logit_full_x`) underperforms `logit_full` — overfit on the 264-day panel.

Permutation importance on `xgb_full` (shap TreeExplainer crashed on the XGBoost sklearn wrapper on Windows due to a known UTF-8 parser bug; fell back to scikit-learn `permutation_importance`): top features are `spread_ret_1d` (lagged spread), `threat_score_telex`, `populism_score_telex`. Kormányinfó's threat-score is not in the top 5 — the predictive model leans on Telex framing rather than the Granger-headline Kormányinfó variable, suggesting the H2 mechanism (if real) operates on a longer horizon than next-day prediction.

---

## 7. Phase F — Calibration + lead-time

Polymarket Brier-by-week vs realised path: mean 0.172 over 38 weeks, final-week 0.000 (the market called the Tisza victory correctly).

Counterfactual Ridge ensemble of [market_prob, sentiment_prob] is degenerate on this dataset because the realised path is constant (`y=0` every day, since Tisza won). Ridge with intercept trivially learns `predict 0`, achieving Brier=0 by hindsight. Bootstrap CI on the test-window Brier difference is reported in `T_counterfactual_ci.csv` but flagged as uninformative under hindsight in §4.4. The walk-forward in Phase E is the meaningful predictive test.

Lead-time helper in `src/calibration.py` distinguishes `always_winner` / `crossed` / `never_crossed` regimes; the original "first cross from below to above" semantics replaced an earlier polarity bug that conflated "starting on the winner side" with "moving to the winner side". Per-aspect lead-time is computed via `src/absa_leadtime.py`, mapping the composite `z[tisza_mp] − z[fidesz_orban]` per source-day to a sigmoid P(Tisza).

---

## 8. Phase G — Paper compile

`paper/compile_paper.py` resolves 23 placeholders (numeric facts pulled from the canonical CSVs in `tables/` and `data_clean/`, plus the prose blocks for §4, §5, §7). Outputs `paper/paper.docx` (rubric format: TNR 12pt single-spaced) and `paper/paper.pdf` (via `docx2pdf` + Word). The team is responsible for the prose blocks in §4 / §5 (the auto-compiled drafts are starting points only).

---

## 9. Phase H — Reproducibility + submission

`make all` rebuilds every figure and table from `data_raw/` end-to-end on a clean clone (~4–6 hr CPU; ~1–2 hr on GPU). `make submission` writes `Milestone3_Final.zip` (~20 MB compressed) with proper exclusions (no raw corpus, no embeddings cache, no API key). `make paper-pdf` exports the final PDF.

`data_raw/` is gitignored; ship via Drive link if needed for marking.
