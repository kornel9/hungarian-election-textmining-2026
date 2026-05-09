"""Project paths and constants. Auto-detects PROJECT_ROOT from this file's
location so the same code runs from any clone path without editing.
"""
from pathlib import Path

# This file lives at <PROJECT_ROOT>/src/paths.py — go up two levels.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = PROJECT_ROOT / "data_raw"
DATA_CLEAN = PROJECT_ROOT / "data_clean"
NOTEBOOKS = PROJECT_ROOT / "notebooks"
FIGURES = PROJECT_ROOT / "figures"
TABLES = PROJECT_ROOT / "tables"
ANNOTATIONS = PROJECT_ROOT / "annotations"
PAPER = PROJECT_ROOT / "paper"
SLIDES = PROJECT_ROOT / "slides"
LEGACY = PROJECT_ROOT / "legacy_notebooks"

SEED = 20260507
ELECTION_DATE = "2026-04-12"
CAMPAIGN_START = "2025-07-28"
CAMPAIGN_END = "2026-04-17"
