# Writing the UCA-100 evaluation queries

The proposal requires queries written **from the source footage**, without copying the indexed captions. The set shipped in `data/queries/uca100_queries.json` is provisional: it was written from the UCA reference sentences because the videos were not available when the project was built. That favours the human-caption index (shared words), so its human-index scores are an upper bound.

## How to replace it

1. List the 100 records: `PYTHONPATH=src python -m survnlp.retrieval.uca100`.
2. Two team members split the 60 targets. For each target, watch the event window in the UCF-Crime video (start and end seconds are in `data/processed/events_test.jsonl`) **without reading the reference sentence first**.
3. Write one query the way an operator would type it after an incident:
   * 5 to 15 words, plain language, the details a person would remember (actions, vehicles, clothing colours, places);
   * no copying of caption wording you have seen; no camera numbers or times (those are filters, evaluated separately);
   * no names, identity claims, ethnicity or guesses about intent (FYP caption policy).
4. The second member checks every query against the 100 records and confirms exactly **one** record matches. If two match, add a distinguishing detail.
5. Keep the split: queries V01 to V20 (validation) are for choosing settings; T01 to T40 (test) are evaluated once.
6. Set `"status"` in the json to the date and authors, then rerun `python scripts/run_all.py --only retrieval`.

For the local FYP set (50 evidence records), follow the same steps, and add a human reference caption for each crop for the original vs enhanced comparison.
