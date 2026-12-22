from datetime import datetime, timezone

import numpy as np
import pytest

from survnlp import text as T
from survnlp.retrieval.bm25 import BM25
from survnlp.retrieval.fusion import convex, rrf, score_to_rank
from survnlp.retrieval.metrics import ranks_from_scores, summarize
from survnlp.retrieval.query_parser import QueryError, parse_query, passes

DOCS = ["a man in black smashed the car window", "two dogs ran across the road",
        "the white car hit a motorcycle at the junction", "a woman in red walked into the shop",
        "police officers handcuffed the man in grey"]


def test_bm25_matches_rank_bm25():
    from rank_bm25 import BM25Okapi
    an = T.analyzer(None, remove_stop=False)
    ours = BM25(an, k1=1.5, b=0.75).fit(DOCS)
    ref = BM25Okapi([an(d) for d in DOCS], k1=1.5, b=0.75, epsilon=0.25)
    for q in ("man in black car", "white car motorcycle", "police handcuffed man"):
        a = ours.scores(q)
        # rank_bm25 uses idf = log((N - df + .5) / (df + .5)) with an epsilon floor; compare rankings
        b = ref.get_scores(an(q))
        assert list(np.argsort(-a)[:2]) == list(np.argsort(-b)[:2])


def test_bm25_exact_formula():
    an = T.analyzer(None, remove_stop=False)
    bm = BM25(an, k1=1.2, b=0.75).fit(DOCS)
    q = "motorcycle"
    N, df = len(DOCS), 1
    idf = np.log1p((N - df + 0.5) / (df + 0.5))
    dl = len(an(DOCS[2]))
    avg = np.mean([len(an(d)) for d in DOCS])
    expect = idf * 1 * 2.2 / (1 + 1.2 * (1 - 0.75 + 0.75 * dl / avg))
    assert bm.scores(q)[2] == pytest.approx(expect, rel=1e-5)


def test_ranks_pessimistic_ties_and_filters():
    S = np.array([[1.0, 1.0, 0.0], [0.2, 0.9, 0.5]])
    r = ranks_from_scores(S, np.array([0, 2]))
    assert list(r) == [2, 2]
    valid = np.array([[True, False, True], [True, False, True]])
    assert list(ranks_from_scores(S, np.array([0, 2]), valid)) == [1, 1]
    s = summarize(np.array([1, 2, 10]))
    assert s["R@1"] == pytest.approx(33.33, abs=0.01) and s["MRR"] == pytest.approx(100 * (1 + .5 + .1) / 3, abs=0.01)


def test_rrf_and_convex():
    a = np.array([[3.0, 2.0, 1.0]])
    b = np.array([[1.0, 2.0, 3.0]])
    assert list(score_to_rank(a)[0]) == [1, 2, 3]
    f = rrf([a, b], k=60)
    assert f[0, 1] == pytest.approx(2 / 62)
    c = convex(a, b, 1.0)
    assert list(np.argsort(-c[0])) == [0, 1, 2]


NOW = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)


def test_parser_cameras_time_score():
    pq = parse_query("show me a man in black near a car on camera 3 last night with score above 1.5", NOW)
    assert pq.cameras == ["CAM-03"] and pq.min_score == 1.5
    assert pq.time_from == "2026-11-19T18:00:00Z" and pq.time_to == "2026-11-20T06:00:00Z"
    assert pq.text == "a man in black near a car"
    pq = parse_query("cameras 2 and 11 between 2pm and 4pm white truck", NOW)
    assert pq.cameras == ["CAM-02", "CAM-11"] and (pq.hour_from, pq.hour_to) == (14, 16)
    assert pq.text == "white truck"


def test_parser_ambiguity_and_errors():
    assert parse_query("person climbing the fence on the camera", NOW).ambiguities
    assert parse_query("car after 5", NOW).ambiguities
    assert not parse_query("the camera zooms to the left road", NOW).ambiguities
    for bad in ("", "   ", "1234 5678", "x" * 600):
        with pytest.raises(QueryError):
            parse_query(bad, NOW)


def test_passes_filters():
    rec = {"camera_id": "CAM-03", "anomaly_score": 2.0, "recorded_at": "2026-11-19T23:10:00.000Z"}
    assert passes(rec, parse_query("car on cam 3 at night", NOW))
    assert not passes(rec, parse_query("car on camera 4", NOW))
    assert not passes(rec, parse_query("car score above 2.5", NOW))
