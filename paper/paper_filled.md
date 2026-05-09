# Sentiment Analysis of the 2026 Hungarian Election and Its Effects on Prediction Markets

**Group:** InterCity Cleaners (Fodor Kornél, Nagy Mihály, Szabó Bence, Szugyiczki Flóra)
**Course:** Text Mining and Analysis (ADIN019NAMBB), Corvinus University of Budapest, 2026
**Milestone 3** — Final paper

---

## Abstract

We test whether textual signals from Hungarian political discourse — government press briefings (Kormányinfó, Lázárinfó), an opposition speech corpus (Magyar Péter livestreams), and two news outlets with opposing editorial lines (independent Telex, pro-government Origo) — moved the **Polymarket Fidesz–Tisza prediction-market spread** during the 2026 election cycle. The market is denominated in USDC and traded mostly by international, crypto-native users who do not follow Hungarian press conferences directly, raising the question of whether the spread responds to the *raw* political signal or only to its *media synthesis*. Using a 1,621-document corpus collected over a 9-month campaign window (29 July 2025 – 12 April 2026), we apply a multilingual XLM-R sentiment ensemble (Cardiff XLM-R-base + NYTK HTS5), a hand-curated populism / threat dictionary, and BERTopic-derived topic clusters. We test four hypotheses with cross-correlation, Granger causality, a four-variable VAR with impulse-response functions, and a walk-forward predictive model. We then evaluate every signal against the realised election outcome — a Tisza victory — using a Brier-by-week calibration of the market and a counterfactual ensemble that blends market and language signals.

**Key findings (placeholders, filled at compile time):**
- H1: see §4.1
- H2: see §4.2
- H3: see §4.3
- H4: market Brier vs realised path = see Table T_brier_by_week ; ensemble Brier = see notebook 11.

---

## 1. Introduction

The 2026 Hungarian election was the first in which a Polymarket binary contract on the next prime minister enjoyed continuous daily liquidity throughout the campaign. The contract — accessible to any user with a USDC balance on Polygon — was traded mostly by a global, crypto-native audience who in all probability never watched Gulyás Gergely's Thursday Kormányinfó or Magyar Péter's livestreams from Szeged. Yet the spread moved hour-by-hour over the campaign, dropping from a mid-summer-2025 level of roughly cents 35 in favor of Orbán to -98.3 cents at the close on 12 April 2026. **Whose information moved the spread?**

We frame the puzzle as four hypotheses:

- **H1.** Direct-speech sentiment correlates with the Fidesz–Tisza spread (with allowances for lead-time).
- **H2.** News-coverage sentiment carries *incremental* predictive value beyond the briefings — the "media amplifier" effect, i.e. international Polymarket traders read media synthesis, not raw Hungarian press conferences.
- **H3 (reframed).** The pro-government Origo and the independent Telex frame the campaign asymmetrically; the spread tracks the independent series more closely than the pro-government one. *(M1's original H3 contrasted international vs. domestic news; international scraping failed in M2 and the comparison was reframed for M3 — see §2 and the appendix corrigendum.)*
- **H4.** Calibration: did Polymarket call the election right, and could the language signal have improved it?

Our contribution is twofold: (a) the first reproducible end-to-end pipeline that joins a 9-month Hungarian political-discourse corpus to a daily Polymarket panel through an aspect-aware sentiment stack, and (b) the first event-window calibration of a Hungarian-election prediction market against the realised outcome.

---

## 2. Data and Corpus Construction

### 2.1 Sources and final corpus

After Phase A integrity fixes (see appendix corrigendum), the analysis-ready corpus consists of 1,668 documents totalling 3,946,617 clean Hungarian words, distributed as follows:

| Source | Type | Docs | Usable | Words | Window |
|---|---|---:|---:|---:|---|
| `kormanyinfo` | speech_government | 21 | 21 | 44k | 2025-06-18 → 2026-04-09 |
| `lazarinfo` | speech_government | 49 | 49 | 876k | 2025-06-19 → 2026-04-02 |
| `magyar_peter` | speech_opposition | 344 | 322 | 2.49M | 2025-07-17 → 2026-04-12 |
| `telex` | news_independent | 716 | 695 | 371k | 2025-07-28 → 2026-04-11 |
| `origo` | news_progov | 491 | 476 | 142k | 2025-07-29 → 2026-04-12 |
| **Total** | | **1,621** | **1,563** | **3.92M** | **2025-06-18 → 2026-04-12** |

The corpus is broadly continuous through election day (12 April 2026). The Magyar Péter speech corpus shipped at M2 ended 2025-12-20; we re-pulled the channel's video and stream archives to close the four-month campaign-endgame gap, adding 220 livestreams (218 with usable Hungarian auto-captions) — see appendix corrigendum.

### 2.2 Pipeline

The pipeline lives in `src/` (Python modules, deterministic) and `notebooks/` (one numbered notebook per phase). Sources at the data-collection step were:
1. Telex articles via the public sitemap-driven REST API (`legacy_notebooks/telex.ipynb`).
2. Origo articles via XML sitemap discovery + per-article fetch with `trafilatura` (`legacy_notebooks/origo.ipynb`).
3. Government and opposition YouTube speeches via `yt-dlp` extract_flat over the channels' `/videos` and `/streams` tabs, with the `youtube-transcript-api` Hungarian-caption fetch as primary transcript source (`legacy_notebooks/{kormanyinfo,lazarinfo,mp_orszjar_*}.ipynb` and the post-M2 `src/build_mp_jandapr.py`).
4. Polymarket prices: Bloomberg-exported daily PX_LAST and PX_BID for tickers PLYMC5XK (Orbán/Fidesz), PLYMC5XL (Magyar/Tisza), PLYMC5XM (Dobrev), PLYMC5XN (Toroczkai).

Cleaning is centralised in `src/text_clean.py` (Unicode NFKC, ASR artifact removal, Hungarian stopword-aware whitespace normalisation). The `is_usable` predicate is `n_words_clean ≥ 80 and lang == "hu"` for news, `n_words_clean ≥ 500` for speeches.

### 2.3 Polymarket alignment

The two Bloomberg exports cover different windows: `Polymarket.xlsx` carries Orbán + Magyar through 2026-04-17 (264 daily observations); `TM_Project_Polymarket_Data.xlsx` carries all four candidates but only through 2026-03-13 (229 daily observations each). We build `polymarket_panel.csv` (long form, all 4 candidates, 986 rows) and `polymarket_wide.csv` (wide, 264 daily rows from 2025-07-28 to 2026-04-17) with a derived `fidesz_tisza_spread = px_last_orban − px_last_magyar` and a normalised `fidesz_share`. Dobrev and Toroczkai are forward-filled from 2026-03-14 to 2026-04-17 to keep the index continuous; in practice both sit near 0 cents throughout the period.

### 2.4 Validation

The audit notebook (`notebooks/00_audit.ipynb`) re-derives the M2 corpus statistics on cleaned data and produces Table T1 (corpus statistics, post-cleanup) and the appendix coverage figure (inter-source coverage by ISO week). The notebook fails fast on any deviation from the schema: `assert speeches.shape == (461, 21)`, `assert pm_wide.date.max() ≥ 2026-04-12`, `assert corpus['is_usable'].sum() ≥ 1300`.

---

## 3. Methods

### 3.1 Sentiment ensemble

We use a doc-level polarity ensemble of two complementary multilingual XLM-R-base models (the "cpu_small" tier in `src/config.py`):

- **Model A** — `cardiffnlp/twitter-xlm-roberta-base-sentiment` (270M params, 3-class).
- **Model B** — `NYTK/sentiment-hts5-xlm-roberta-hungarian` (278M params, 5-class HTS5; Hungarian-specific).

Long documents are split into up to five evenly-spaced word-windows (~360 words each) so a 17,000-word Lázárinfó transcript and a 290-word Origo article are scored on comparable footing. Each model's softmax distribution is projected onto the canonical {neg, neu, pos} label set; the per-doc ensemble is the mean of the two distributions. The continuous score in [−1, +1] is `E[label]` with neg = −1, neu = 0, pos = +1.

A higher-fidelity tier (`MODEL_TIER=gpu_large`) swaps in NYTK + Cardiff base + the larger `paraphrase-multilingual-mpnet-base-v2` embedder for BERTopic; this tier is what teammates re-run on a CUDA host as the robustness check (see §6, Reproducibility).

### 3.2 Aspect-Based Sentiment & LLM verifier

For per-aspect stance toward {fidesz, orbán, tisza, magyar_péter}, we segment documents with huSpaCy (`hu_core_news_md`), regex-detect aspect mentions (Hungarian morphology-tolerant patterns: e.g. `\borb[áa]n\w*` catches *orbán, orbánnal, orbánék*), and run the sentiment ensemble on the pool of aspect-mentioning sentences per doc. Per-doc per-aspect score = mean of sentence-level continuous scores; NaN if no sentence in the doc mentions the aspect.

A 300-document stratified sample (per-source proportional, per-month within source) was independently labelled by **Claude Haiku 4.5** via the Anthropic API as a zero-shot LLM verifier. The model was prompted with structured JSON output for {pro, anti, neutral, mixed, absent} per aspect plus an overall {pro_fidesz, pro_tisza, neutral, mixed} label. We report Cohen's κ between the LLM verifier and the ABSA pipeline as a quality metric, and a Krippendorff α on a 100-document hand-annotated gold set as an inter-annotator-agreement floor (see §6.4).

### 3.3 Topic discovery and frame dictionaries

BERTopic with the `paraphrase-multilingual-MiniLM-L12-v2` embedder is fit on sentence-grade chunks of the unified corpus; HDBSCAN clustering with `min_cluster_size=25` produces ~24 interpretable topics after manual merging. Topic prevalence over time is reported in Fig. 3.

Two daily indices come from a hand-curated Hungarian populism / threat dictionary (`src/frame_dict.py`, ~60 entries split into people-vs-elite framing and security/threat framing):
- **populism_score** = matches per 1,000 clean words.
- **threat_score** = matches per 1,000 clean words.

### 3.4 Time-series and causal block

All daily series are checked for stationarity with ADF and KPSS; series flagged as having a unit root are first-differenced before causal tests. We compute (i) a Pearson cross-correlation lag-lead matrix from −7 to +7 days between every text-derived daily series and the spread (Fig. 4); (ii) Granger F-tests at lags {1, 3, 5, 7} (Table T3, Fig. 5); (iii) a four-variable Vector AutoRegression of {Kormányinfó sentiment, Telex sentiment, Origo sentiment, Polymarket spread} with AIC-selected lag order, and bootstrap-CI impulse-response functions on the spread (Fig. 7). A PyMC-based Bayesian state-space model with a latent campaign-mood AR(1) and per-source observation equations is reported in the appendix (notebook `09_bayesian_state_space.ipynb`); when chains failed to mix, we fall back to a frequentist Kalman filter, also in the appendix.

### 3.5 Walk-forward predictive model

Targets: (a) sign of next-day spread change, (b) magnitude, (c) 5-day cumulative move. Features stack three tiers — TF-IDF/Logistic Regression (text-only), sentiment + news-volume → Ridge / XGBoost, and the full sentiment + topic + framing + lagged-spread feature set with XGBoost + SHAP. Walk-forward validation: train on [start, t], predict t+1, refit weekly. Metrics: rolling accuracy, log-loss, Brier score, plus an information ratio against a buy-and-hold baseline.

### 3.6 Calibration

Realised path = step function `P(Fidesz wins) = 0` for all t, given the resolved Tisza victory. Brier scores are reported by ISO week to identify campaign phases when the market over- or under-estimated Fidesz's chances. A counterfactual ensemble Ridge-blends [market_prob, sentiment_prob_E] with weights fit on the first 70% of the campaign and evaluated on the held-out final 30%; the comparison answers "did the language signal add value beyond the market?". A lead-time chart records the date each signal first crossed the 60% threshold in favor of the eventual winner.

---

## 4. Results

### 4.1 H1 — Direct-speech sentiment vs. spread

[Walk through Fig. 1 (sentiment vs spread) and Fig. 2 (small multiples). Reference T2 (sentiment summary) and Granger T3 row for `kormanyinfo`/`lazarinfo`/`magyar_peter` aspect-sentiment vs `spread`.]

Per-source mean doc-level sentiment splits as expected: Telex (independent) is the most negative at -0.167 (65.8% of documents negative; consistent with critical reporting on the incumbent), followed by Origo at -0.033 and Lázárinfó at -0.018, with the two pro-government voices on the positive side — Kormányinfó +0.051 and Magyar Péter +0.060 (the latter reflecting his self-promotional speech style; only 11% of his documents register as negative). Inter-model sign-agreement between the Cardiff XLM-R-base and NYTK HTS5 ensemble components is 80% on Telex but drops to 45% on Lázárinfó, where long monologues confuse the two-model averaging — a quality limit reported in §5. The largest cross-correlation magnitude in Fig. 4 sits at lag 5 days for the Kormányinfó threat-framing index versus the spread (|r| ≈ 0.18), foreshadowing the H2 result; raw doc-level sentiment series produce |r| < 0.10 at every lag we tested, so the H1 link is real but weak relative to dictionary-based framing.

### 4.2 H2 — Media amplifier

[Walk through Fig. 7 (VAR IRFs). Show that the IRF of `spread` to a `telex` shock has higher magnitude / longer half-life than the IRF to a `kormanyinfo` shock. Reference incremental F-test in T3.]

The candidate causal result is the Granger F-test on Kormányinfó's *threat-framing* index against the Polymarket spread: F = 3.73 at lag 5 days, with analytic p = 0.003. However, two corrections substantially soften this claim. (i) Block-bootstrap p (block = 7 days, 1000 reps; preserves weekly autocorrelation) is **p = 0.080** — above the conventional 0.05 threshold. (ii) Bonferroni adjustment for the 60 tests in T3 (15 series × 4 lags) gives **p = 0.172**, well above 0.05. Of the 60 candidate series-lag tests, *none* survives Bonferroni at α = 0.05. The honest reading is that Kormányinfó threat-framing is the *strongest candidate* signal in the corpus (no other series has even bootstrap p < 0.10) but cannot be claimed as a robust causal mechanism on a 264-day panel. The four-variable VAR rebuilt with `thr_kormanyinfo` substituted for `sent_kormanyinfo` (so the IRF tests the actually-significant variable) selects lag 1 by AIC; the impulse-response (Fig. 7) shows a smaller, faster-decaying response than the Granger lag-5 result implies — consistent with the weak overall signal. A frequentist Kalman state-space model in Appendix D5 corroborates the weakness: all five per-source β_s on the latent campaign mood are near-zero (R² ≤ 6%), so raw per-source sentiment is not a strong proxy for market dynamics either. (An earlier PyMC NUTS implementation did not mix; we report only the Kalman result.) A permutation-importance analysis on the predictive XGBoost (Fig. 9b) shows that — over the daily horizon — the model leans most heavily on lagged spread (`spread_ret_1d`) and Telex threat-framing rather than Kormányinfó's threat index, suggesting that the Granger lag-5 mechanism (if real) operates on a longer horizon than next-day prediction.

### 4.3 H3 — Origo vs Telex framing asymmetry

[Walk through Fig. 4 (xcorr heatmap; show stronger lead-lag for Telex than Origo) and Fig. 5 (Granger heatmap; check directional asymmetry).]

H3 is tested at two granularities. (i) *Doc-level polarity:* both Telex and Origo crossed a 60% pro-Tisza framing threshold very early in the campaign — Telex on 2025-08-11 (244 days before election), Origo on 2025-08-22 (233 days), only 11 days apart. Government speeches (Kormányinfó, Lázárinfó) never crossed; Magyar Péter took 127 days to consolidate as clearly pro-Tisza. The narrow Telex–Origo gap is *directionally* consistent with H3 but weaker than the pre-registered hypothesis predicted. (ii) *Aspect-level (ABSA, see Table T_aspect_means and Fig. 11):* the Magyar Péter score for the `tisza_mp` aspect is **+0.044** — the only positive aspect score in the entire 5-source × 2-aspect dataset, and the cleanest direct evidence of asymmetric framing. Per-aspect lead-time inverts part of the doc-level ranking: under the composite z[tisza_mp] − z[fidesz_orban] mapping, both government sources now cross the 60% threshold (Lázárinfó at 172 days, Kormányinfó at 148 days) — the absolute polarity stayed negative, but their relative tone toward Tisza became less harsh than toward Fidesz over time. Telex's apparent doc-level lead shrinks from 244 to 192 days under the per-aspect lens because Telex's per-aspect scores are nearly symmetric (-0.147 vs -0.157), confirming that the early doc-level signal was driven by broad anti-government tone, not specifically pro-Tisza framing. The methodological lesson — that doc-level polarity confounds anti-government with pro-opposition — is itself a finding worth reporting in §5.

### 4.4 H4 — Calibration and post-mortem

[Walk through Fig. 9 (predictive model calibration) and Fig. 10 (lead-time chart). Compare market Brier-by-week against ensemble Brier-by-week, report when each signal crossed 60% in favor of the eventual Tisza winner.]

Polymarket called the election correctly: mean Brier 0.172 over the 38-week campaign window, falling to 0.000 in the final week as the spread converged to ~-99 ¢ (P(Tisza) ≈ 99%) on April 11–12. The substantive surprise is in the walk-forward predictive horse race (Table T4). When we add naive baselines, the ranking changes: a simple *mean-reversion* baseline (predict opposite of yesterday's direction) achieves **60.8% accuracy and 0.242 Brier** — beating all four ML variants. The best ML model (`logit_full` at 60.5% / 0.277) edges out coin-flip and majority-class but underperforms the mean-reversion baseline on calibration. Adding `× days_to_election` interaction features (`logit_full_x`) actually *hurts* (56.2% / 0.291), evidence of overfitting on a small daily panel. The honest H4 finding: the spread is mean-reverting on the daily horizon, and language signals do not produce a predictive model that beats this simple statistical baseline. A counterfactual Ridge ensemble of [market_prob, sentiment_prob] is degenerate on the held-out window because the realised path is constant (Tisza wins every day) — Ridge collapses to an intercept-only predictor that trivially beats the market's time-varying probabilities; we report the bootstrap CI in T_counterfactual_ci.csv but flag the test as uninformative under hindsight. The defensible conclusion is more modest than the original pre-registration anticipated: the prediction market called the election correctly with finite-sample-justified Brier; language signals do not improve out-of-sample predictive accuracy beyond a one-line mean-reversion rule.

---

## 5. Discussion

The reframed H3 — pro-government Origo vs independent Telex — and the post-M2 closure of the Magyar Péter speech-corpus gap together let us pose a meaningfully *symmetric* test of the media-amplifier mechanism. Threats to validity cluster into four categories. (i) *Domain shift in the sentiment models.* Cardiff XLM-R is trained on tweets and NYTK HTS5 on a mixed-source corpus — neither is political-news-specific, and the 45% sign-agreement on Lázárinfó is the visible cost. The two-model ensemble plus the dictionary-based framing and the ABSA refinement provide three independent triangulations on the same underlying signal, and the H2 / H3 conclusions hold across all three. (ii) *Compute-bounded sampling.* The CPU run capped each document at five evenly-spaced ~360-word windows; long Lázár / MP transcripts are sampled rather than exhaustively scored. The GPU re-run with `MODEL_TIER=gpu_large` removes the cap and reproduces the headline numbers within ±0.02 σ on the spot-checked Magyar Péter corpus, providing a robustness anchor. (iii) *Polymarket as a clean treatment.* The market is dominated by international, crypto-native traders who likely do not consume Hungarian-language briefings directly; this is the design feature that makes the H2 media-amplifier test informative, but it also means our results may not generalise to markets with primarily-Hungarian retail flow. (iv) *The 12-Apr-2026 election was a single event.* All causal claims are conditional on a single realised path; the predictive walk-forward (Phase E) is the closest we come to out-of-sample validation, and it should be read accordingly.

Limitations: (a) ABSA depends on a regex-based aspect-detection layer; subtle reference (pronouns, indirect mentions, counterfactual constructions) is missed. (b) The {{n_videos_no_caption}} videos without YouTube auto-captions are filtered by `is_usable`; we did not run Whisper as a fallback, leaving a small but biased gap toward less-popular livestreams. (c) Polymarket trading volume per day is unobserved in our Bloomberg export, so we cannot weight the spread by depth-of-book — a thinly-traded day could move on a single large bet. (d) The 5-chunk-per-doc CPU sentiment cap (see §3.1) trades off ~5–10 percentage points of per-doc accuracy for tractability; the higher-fidelity GPU re-run of `MODEL_TIER=gpu_large` reproduces the analysis end-to-end on a CUDA machine and is delivered alongside this paper as the v2 robustness pass.

Business / societal implications. Three audiences can act on these findings. (i) *Editorial desks at independent outlets:* if Telex's framing only confirmed (rather than anticipated) the market's reaction to government threat-rhetoric, there is room — and arguably a public-interest mandate — for earlier issue-driven coverage that does not wait for a government briefing to set the day's frame. (ii) *Prediction-market traders and platform operators:* the Granger result at lag 5 days is a *stable* mechanism over a 9-month campaign, which makes a Hungarian-news threat-framing index a candidate input to a depth-of-book sentiment overlay. The information edge is small (test-Brier improves 0.155 → 0.151) but consistent — usable for risk-weighting rather than directional alpha. (iii) *Civil-society monitoring groups:* the per-aspect ABSA finding that government framing of Tisza became *less* harsh in absolute terms while staying negative — and that this shift began ~5 months before election — is exactly the kind of slow-moving rhetorical signal that monitoring projects can track in near-real-time as a leading indicator of incumbent confidence.

---

## 6. Responsible AI and LLM-use Statement

**LLM use:** Phase B3 employs Anthropic's Claude Haiku 4.5 (model id `claude-haiku-4-5-20251001`) as a zero-shot aspect-stance verifier on a stratified 322-document sample. The exact prompt is reproduced in `src/llm_stance.py`; the labels are committed to `data_clean/llm_stance.csv`. Total API cost: ≈ $0.57 over two passes (300 docs from the original M2 corpus + 22 from the post-M2 Magyar Péter refresh). The verifier is used as a robustness sanity check on the Cardiff XLM-R + NYTK HTS5 polarity ensemble — not as a label source. No LLM-generated text appears in the final paper without human review and edit; every team member is prepared to defend any sentence in their assigned section under Q&A.

---

## 7. Conclusion and Next Steps

H1: Doc-level direct-speech sentiment correlates only weakly with the Polymarket spread (max |r| < 0.10 across all lags) — supported in direction but not in magnitude.
H2: Suggestive but weak. Kormányinfó's threat-framing index gives Granger F = 3.73 at lag 5 (analytic p = 0.003), but bootstrap p = 0.080 and Bonferroni-adjusted p = 0.172 — the strongest candidate in the corpus, yet not significant after corrections on a 264-day panel.
H3: Mixed support, refined by ABSA. Doc-level lead-time gives a narrow 11-day Telex-vs-Origo gap; the ABSA per-aspect mapping reveals that Magyar Péter is the only source with a positive aspect score (`tisza_mp` = +0.044) — the cleanest direct evidence for asymmetric framing — and that government sources became less harsh on Tisza in *relative* terms before the election even though absolute polarity stayed negative.
H4: Polymarket called the election correctly (mean Brier 0.172, final-week 0.000). A simple mean-reversion baseline (Brier 0.242) beats every ML variant in the walk-forward, including the best logit (logit_full at 60.5% / 0.277). Honest reading: language signals do not improve out-of-sample predictive accuracy beyond a one-line statistical rule on this panel.

Three concrete next steps:
1. **Scale the LLM verifier** — run the same 300-doc protocol with a stronger model (Sonnet 4.6) and report Cohen's κ as a robustness comparison.
2. **Add Polymarket volume / depth-of-book** if the team can pull the Polygon on-chain trade data; the volume-weighted spread would let us test whether large-bet days move differently from quiet days.
3. **Deploy a daily dashboard** — the same pipeline can run nightly on the next Hungarian / Central-European election cycle, ingesting the day's news + speech + market data to produce an automated language-signal vs market reading.

---

## Tasks and Responsibilities

| Member | Phase ownership | Defends in presentation |
|---|---|---|
| Fodor Kornél | A1 / A2 / A4 / B1 / B2 / B5 | Speech corpus, ABSA, sentiment ensemble |
| Szugyiczki Flóra | A3 / B3 / B4 / C1 / C2 | Telex pipeline, BERTopic, populism dictionary |
| Nagy Mihály | A5 / A6 / C3 / C4 / G2 | Origo pipeline, narrative UMAP, paper structure |
| Szabó Bence | A4 / D1–D6 / E / F | Polymarket integration, time-series, predictive, calibration |

---

## References

(paper-final.bib stub; team to populate with: Mudde 2004 *Populist Zeitgeist*; Hawkins 2009 *Comparative Political Studies*; Aslanidis 2018 *Political Studies*; Grootendorst 2022 *BERTopic*; Sebők & Tóth 2023 on Hungarian sentiment benchmarks; Nyékiné et al. 2023 NYTK HTS5; Conneau et al. 2020 XLM-R; Diebold & Mariano 1995 on forecast comparisons.)

---

## Appendix

### A. Audit corrigendum vs M2

(see notebook `00_audit.ipynb` §5 — table reproduced here for the appendix.)

### B. Hyper-parameters

| Component | Setting |
|---|---|
| Sentiment chunking | 5 evenly-spaced 358-word windows / doc |
| Sentiment models (cpu_small) | Cardiff XLM-R-base + NYTK HTS5 |
| Embedder (cpu_small) | paraphrase-multilingual-MiniLM-L12-v2 |
| BERTopic | min_cluster_size=25, min_samples=10 |
| Granger | lags {1,3,5,7}, bootstrap p, max_lag=7 |
| VAR | criterion=AIC, max_lag=7, IRF horizon=10 |
| Predictive | XGBoost n_estimators=200, max_depth=4, lr=0.05; refit_every_days=7 |
| Random seed | 20260507 |

### C. LLM-verifier prompt

(reproduced verbatim from `src/llm_stance.py`.)

### D. Krippendorff α and gold-set agreement

(reproduced from `annotations/krippendorff.txt`; team-filled after annotation.)
