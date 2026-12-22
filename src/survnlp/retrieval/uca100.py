"""UCA-100: the proposal's held-out retrieval collection.

100 event records from the UCA *test* split, stratified by class (6 per
anomalous class, 22 Normal), seed 2024, sentences of 8-40 words, one record per
video so no two records come from the same footage. 60 targets get one query
each: 20 validation and 40 test, disjoint.

Queries live in data/queries/uca100_queries.json. The provisional set shipped
with this repository was written from the reference sentences (the footage was
not available in the build environment) in short operator style, deliberately
re-worded and reduced to the details an operator would remember. The team
should review or rewrite them from the footage (see docs/QUERY_GUIDELINES.md).
"""
from __future__ import annotations

import json
import random

from .. import paths
from ..data import CRIME_CLASSES, load_events

QUERY_FILE = paths.QUERIES / "uca100_queries.json"


def select_records(seed: int = 2024):
    ev = [e for e in load_events("test") if 8 <= len(e.text.split()) <= 40]
    rng = random.Random(seed)
    chosen, used_videos = [], set()
    for cls in CRIME_CLASSES:
        pool = [e for e in ev if e.crime_class == cls]
        rng.shuffle(pool)
        want = 22 if cls == "Normal" else 6
        for e in pool:
            if e.video in used_videos:
                continue
            chosen.append(e)
            used_videos.add(e.video)
            if sum(1 for c in chosen if c.crime_class == cls) == want:
                break
    # top up (classes with fewer videos) with more Normal records
    pool = [e for e in ev if e.crime_class == "Normal" and e.video not in used_videos]
    rng.shuffle(pool)
    while len(chosen) < 100 and pool:
        e = pool.pop()
        chosen.append(e)
        used_videos.add(e.video)
    return sorted(chosen, key=lambda e: e.event_id)


def load_queries() -> list[dict]:
    return json.loads(QUERY_FILE.read_text(encoding="utf-8"))["queries"]


if __name__ == "__main__":
    for e in select_records():
        print(f"{e.event_id}\t{e.crime_class}\t{e.text}")
