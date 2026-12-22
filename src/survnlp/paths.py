"""Project paths. Everything is resolved relative to the repository root so the
scripts work from any working directory."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("SURVNLP_ROOT", Path(__file__).resolve().parents[2]))
DATA = ROOT / "data"
RAW_UCA = DATA / "raw" / "uca"
ANNOT_JSON = RAW_UCA / "UCF Annotation" / "json"
ANNOT_MASK = RAW_UCA / "UCF Annotation" / "txt_mask"
SWIN_CAPTIONS = RAW_UCA / "Experimental Files" / "MAD" / "ucf_captions_swin.txt"
PROCESSED = DATA / "processed"
QUERIES = DATA / "queries"
RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"
JSON_OUT = RESULTS / "json"

for _p in (PROCESSED, QUERIES, TABLES, FIGURES, JSON_OUT):
    _p.mkdir(parents=True, exist_ok=True)
