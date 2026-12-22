"""Data pipeline, caption metrics and language analysis (Zain's components)."""
from collections import Counter

import pytest

from survnlp.analysis import distinct_n, log_odds_dirichlet
from survnlp.captioning.metrics import FastCider, coco_scores
from survnlp.data import captions_in_window, crime_class, load_events, mode_caption, snippet_window, unique_in_order


def test_official_split_sizes():
    sizes = {s: len(load_events(s)) for s in ("train", "val", "test")}
    assert sizes == {"train": 15677, "val": 3534, "test": 4331}
    ids = [e.event_id for s in sizes for e in load_events(s)]
    assert len(ids) == len(set(ids)) == 23542


def test_events_are_well_formed():
    for e in load_events("test")[:500]:
        assert 0 <= e.start < e.end and e.text.strip()
        assert e.crime_class == crime_class(e.video)


def test_snippet_alignment():
    caps = ["a", "b", "c", "d"]                      # 4 snippets over 8 s: 2 s each
    assert snippet_window(4, 8.0, 1) == (2.0, 4.0)
    assert captions_in_window(caps, 8.0, 2.5, 5.0) == ["b", "c"]
    assert captions_in_window(caps, 8.0, 3.0, 3.2) == ["b"]  # shorter than a snippet
    assert mode_caption(["x", "y", "y", "x"]) == "x"           # tie goes to the earliest
    assert unique_in_order(["b", "a", "b", ""]) == ["b", "a"]


def test_coco_metrics_identity_and_order():
    refs = {"1": ["a man in black walked to the left"], "2": ["a white car hit a motorcycle"]}
    perfect = coco_scores(refs, {k: v[0] for k, v in refs.items()}, meteor=False)
    worse = coco_scores(refs, {"1": "a man walked", "2": "a car"}, meteor=False)
    assert perfect["BLEU-1"] == pytest.approx(100, abs=0.01) and perfect["ROUGE-L"] == pytest.approx(100, abs=0.01)
    for m in ("BLEU-1", "BLEU-4", "ROUGE-L"):
        assert worse[m] < perfect[m]


def test_fast_cider_prefers_the_matching_reference():
    refs = ["a man in black walked to the left", "a white car hit a motorcycle", "two men are fighting"]
    s = FastCider(refs).matrix(["a white car hit a motorcycle at the junction"], refs)
    assert s.shape == (1, 3) and s[0].argmax() == 1


def test_log_odds_finds_class_words():
    counts = {"Fighting": Counter({"punch": 40, "man": 50, "kick": 30}),
              "RoadAccidents": Counter({"car": 60, "man": 50, "motorcycle": 25})}
    top = log_odds_dirichlet(counts, k=2, min_count=5)
    assert {w for w, _, _ in top["Fighting"]} == {"punch", "kick"}
    assert top["RoadAccidents"][0][0] == "car"


def test_distinct_n():
    rows = [{"tokens": ["a", "man", "walked"]}, {"tokens": ["a", "man", "ran"]}]
    assert distinct_n(rows, 1) == pytest.approx(4 / 6)
    assert distinct_n(rows, 2) == pytest.approx(3 / 4)
