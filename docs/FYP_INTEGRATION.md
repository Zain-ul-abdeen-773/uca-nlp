# Integration with the RTSAD final-year project (Tier 3)

This module is the captioning-and-retrieval component (SF-9 / SF-10, components C8, C9, C10 in SRS v1.2).

## What maps to which requirement

| SRS item | Here |
|---|---|
| REQ-RET-01 request translated into semantic + metadata filters | `retrieval/query_parser.py`; interpretation returned as `interpreted` and shown as chips |
| REQ-RET-05 caption-index matching, ranked with scores | `engine.py`: hybrid RRF(BM25 + aligned dual encoder), `match_score` and `component_ranks` |
| REQ-RET-08 no generated narratives | responses hold stored fields only (`tests/test_webapp.py::test_no_narrative_fields`) |
| REQ-RET-10 structured-filter fallback incl. fixed vocabulary (TBD-9) | `mode: "fallback"`, `filters.terms` over `FIXED_VOCAB` (30 terms) |
| REQ-RET-11 uninterpretable request | HTTP 422 with the error object (TBD-29 rules: empty, > 500 chars, no letters) |
| REQ-RET-12 empty result | HTTP 200 with an empty list and its own message |
| 4.10.2 ambiguous camera or time | `ambiguities` list (camera without a number, clock time without am/pm) |
| IF-SW-01 error object | `{code, message, request_id, retryable, details}` and `X-Request-ID` header |
| REQ-API-14 cursor paging, max 100 | `next_cursor`, page size capped at 100 |
| IF-UI-07 wording | "anomaly score, not a probability"; no offence labels in operator views (UCA class names stay in research provenance) |
| REQ-CAP-10 no identifying captions | language analysis counts ethnicity mentions in UCA (0.2%); a caption filter is needed before fine-tuning a captioner on UCA |
| OR-01 / IF-SW-05 semantic index rebuildable | the index is rebuilt from stored captions at start-up; if models are missing the API reports `degraded` and serves filters |

## Swapping in real FYP data

`SearchEngine` builds records from UCA events. For FYP evidence, construct the same record dicts from the evidence store (C6): `evidence_id`, `camera_id`, `recorded_at`, `anomaly_score`, `caption_generated` (from C8), and window captions if available. The metadata fields here are synthetic (`metadata_synthetic: true`) and exist only to exercise filtering.

## Crop captioning (proposal step 4)

Still to run once FYP crops exist: caption each original and Real-ESRGAN-enhanced crop with the same image captioner (Florence-2 or BLIP-2, TBD-35), score both against human references written from the original footage with `captioning/metrics.py`, index both caption sets, and compare retrieval with `retrieval/benchmark.py` utilities. Count unsupported colours, objects and actions per caption. The hypothesis that enhancement helps should be reported either way.
