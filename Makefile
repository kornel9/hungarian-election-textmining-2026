# Milestone 3 — reproducibility Makefile
#
# Build the full pipeline end-to-end from a clean clone:
#     make all
#
# Sub-targets exist for each phase; downstream phases depend on upstream
# outputs. The "small" CPU model tier is the default; switch to GPU with:
#     MODEL_TIER=gpu_large make all

PYTHON ?= python
PYTHONPATH := .
export PYTHONPATH

DATA_RAW := data_raw
DATA_CLEAN := data_clean
NB := notebooks

all: paper

# --- Phase A — data integrity ----------------------------------------------
$(DATA_CLEAN)/all_speeches_clean.csv: $(DATA_RAW)/kormanyinfo.csv $(DATA_RAW)/lazarinfo.csv \
    $(DATA_RAW)/mp_junoct.csv $(DATA_RAW)/mp_novdec.csv
	$(PYTHON) src/build_speeches.py

$(DATA_CLEAN)/telex_full.csv: $(DATA_RAW)/telex_full.csv
	$(PYTHON) src/build_telex.py

$(DATA_CLEAN)/polymarket_panel.csv $(DATA_CLEAN)/polymarket_wide.csv: \
    $(DATA_RAW)/Polymarket.xlsx TM_Project_Polymarket_Data.xlsx
	$(PYTHON) src/build_polymarket.py

$(DATA_CLEAN)/corpus_master.csv: $(DATA_CLEAN)/all_speeches_clean.csv \
    $(DATA_CLEAN)/telex_full.csv $(DATA_CLEAN)/origo.csv
	$(PYTHON) src/build_corpus_master.py

phase-a: $(DATA_CLEAN)/corpus_master.csv $(DATA_CLEAN)/polymarket_wide.csv

audit: phase-a
	jupyter nbconvert --to notebook --execute $(NB)/00_audit.ipynb --output 00_audit.ipynb

# --- Phase A.1 — post-M2 Magyar Péter speech-corpus refresh ----------------
$(DATA_CLEAN)/mp_jandapr.csv:
	$(PYTHON) src/build_mp_jandapr.py

# --- Phase B — sentiment + ABSA + LLM verifier + daily indices --------------
$(DATA_CLEAN)/sentiment_doc.csv: phase-a
	$(PYTHON) src/run_b1_sentiment.py

$(DATA_CLEAN)/llm_stance.csv: phase-a
	$(PYTHON) src/llm_stance.py || true     # graceful: skip if no API key
	$(PYTHON) src/llm_stance_refresh.py || true   # +22 MP delta refresh

$(DATA_CLEAN)/absa_doc.csv: phase-a
	$(PYTHON) src/run_b2_absa.py            # CPU; 4-6h. GPU friend uses absa_for_friend/absa_colab_V2.ipynb

$(DATA_CLEAN)/sentiment_daily.csv: $(DATA_CLEAN)/sentiment_doc.csv $(DATA_CLEAN)/absa_doc.csv
	$(PYTHON) src/daily_indices.py

phase-b: $(DATA_CLEAN)/sentiment_daily.csv $(DATA_CLEAN)/llm_stance.csv

sentiment-nb: phase-b
	jupyter nbconvert --to notebook --execute $(NB)/02_sentiment_doc_level.ipynb --output 02_sentiment_doc_level.ipynb

# --- Phase C — topics + framing + UMAP narrative ---------------------------
$(DATA_CLEAN)/topics_doc.csv $(DATA_CLEAN)/topics_meta.csv: phase-a
	$(PYTHON) src/topics.py
	$(PYTHON) src/topics_relabel.py        # hand-curated label refresh (no re-embed)

$(DATA_CLEAN)/framing_daily.csv: phase-a
	$(PYTHON) src/run_c3_framing.py

phase-c: $(DATA_CLEAN)/topics_doc.csv $(DATA_CLEAN)/framing_daily.csv

topics-nb: phase-c
	jupyter nbconvert --to notebook --execute $(NB)/06_bertopic_and_populism.ipynb --output 06_bertopic_and_populism.ipynb
	jupyter nbconvert --to notebook --execute $(NB)/07_umap_narrative.ipynb --output 07_umap_narrative.ipynb

# --- Phase D — time-series + causal + state-space + event studies ----------
ts-nb: phase-b phase-c
	jupyter nbconvert --to notebook --execute $(NB)/08_xcorr_granger_var.ipynb --output 08_xcorr_granger_var.ipynb

statespace-nb: phase-b
	jupyter nbconvert --to notebook --execute $(NB)/09_bayesian_state_space.ipynb --output 09_bayesian_state_space.ipynb

events-nb: phase-b
	jupyter nbconvert --to notebook --execute $(NB)/12_event_studies.ipynb --output 12_event_studies.ipynb

# --- Phase E — predictive --------------------------------------------------
predict-nb: phase-b phase-c
	jupyter nbconvert --to notebook --execute $(NB)/10_predictive_walkforward.ipynb --output 10_predictive_walkforward.ipynb

# --- Phase F — calibration + per-aspect lead-time --------------------------
calib-nb: phase-b
	$(PYTHON) src/absa_leadtime.py         # per-aspect lead-time tables + Fig 11
	jupyter nbconvert --to notebook --execute $(NB)/11_calibration_and_postmortem.ipynb --output 11_calibration_and_postmortem.ipynb

notebooks: audit sentiment-nb topics-nb ts-nb statespace-nb events-nb predict-nb calib-nb

# --- Phase G — paper -------------------------------------------------------
paper: notebooks
	$(PYTHON) paper/compile_paper.py
	@echo "paper.docx written; for PDF run: make paper-pdf"

paper-pdf: paper
	$(PYTHON) -c "from docx2pdf import convert; convert('paper/paper.docx', 'paper/paper.pdf'); print('wrote paper/paper.pdf')"

# --- Phase H — submission --------------------------------------------------
# Build a slimmed submission ZIP under the 200 MB rubric cap.
# Excludes: raw corpora (linked via README Drive URL), embeddings cache,
# friend's GPU package (separate deliverable), the original M2 zip, the
# .anthropic_key, the venv, git internals, build caches.
submission: paper
	$(PYTHON) -c "from pathlib import Path; \
		import zipfile; \
		EXCLUDE_DIRS = {'.git', '__pycache__', '.cache', 'data_raw', '.venv', \
		                '.ipynb_checkpoints', 'absa_for_friend', '.pytest_cache', \
		                '.claude', '.vscode', '.idea'}; \
		EXCLUDE_FILES = {'.anthropic_key', 'absa_for_friend.zip', \
		                 'Data (2).zip', 'Codes (1).zip', 'Milestone3_Final.zip', \
		                 'data_clean/all_speeches_clean.csv', \
		                 'data_clean/chunk_embeddings.npy'}; \
		root = Path('.'); \
		zip_path = root / 'Milestone3_Final.zip'; \
		zip_path.unlink(missing_ok=True); \
		total = 0; \
		with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as z: \
			for p in sorted(root.rglob('*')): \
				if not p.is_file(): continue; \
				rel = str(p.relative_to(root)).replace(chr(92), '/'); \
				if any(rel.startswith(d + '/') or rel == d for d in EXCLUDE_DIRS): continue; \
				if rel in EXCLUDE_FILES: continue; \
				z.write(p, rel); \
				total += p.stat().st_size; \
		print(f'wrote {zip_path}: {zip_path.stat().st_size / 1e6:.1f} MB ({total / 1e6:.1f} MB uncompressed)')"

clean:
	rm -rf $(DATA_CLEAN)/sentiment_*.csv $(DATA_CLEAN)/topics_*.csv \
	       $(DATA_CLEAN)/framing_*.csv $(DATA_CLEAN)/absa_doc.csv \
	       $(DATA_CLEAN)/llm_stance.csv $(DATA_CLEAN)/chunk_embeddings.npy \
	       figures/*.png figures/*.svg \
	       tables/T*.csv tables/T*.md \
	       paper/paper.docx paper/paper_filled.md paper/paper.pdf

.PHONY: all phase-a phase-b phase-c audit sentiment-nb topics-nb ts-nb statespace-nb events-nb predict-nb calib-nb notebooks paper paper-pdf submission clean
