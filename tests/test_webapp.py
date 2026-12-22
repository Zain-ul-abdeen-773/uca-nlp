"""API and page tests against the SRS retrieval requirements (REQ-RET-*, IF-SW-01, REQ-API-14)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "webapp"))


@pytest.fixture(scope="module")
def client():
    from app import create_app
    from survnlp.retrieval.engine import SearchEngine
    return create_app(SearchEngine()).test_client()


def post(c, body):
    return c.post("/api/v1/search", json=body)


def test_health(client):
    j = client.get("/api/v1/health").get_json()
    assert j["records"] == 4331 and j["semantic_index"] == "available"


def test_hybrid_search_ranks_and_reports_mode(client):
    j = post(client, {"query": "white car hit a motorcycle", "page_size": 5}).get_json()
    assert j["mode"] == "hybrid" and len(j["results"]) == 5 and j["next_cursor"]
    r = j["results"][0]
    for k in ("evidence_id", "camera_id", "recorded_at", "anomaly_score", "caption_generated", "component_ranks"):
        assert k in r


def test_filters_from_language_are_applied(client):
    j = post(client, {"query": "man in black on camera 3 at night", "page_size": 100}).get_json()
    assert j["filters"]["camera_ids"] == ["CAM-03"] and j["total"] > 0
    assert all(r["camera_id"] == "CAM-03" for r in j["results"])
    hours = [int(r["recorded_at"][11:13]) for r in j["results"]]
    assert all(h >= 20 or h < 6 for h in hours)


def test_fallback_without_description(client):
    j = post(client, {"query": "", "filters": {"camera_ids": ["CAM-05"], "min_score": 2.0}}).get_json()
    assert j["mode"] == "fallback"
    assert all(r["camera_id"] == "CAM-05" and r["anomaly_score"] >= 2.0 for r in j["results"])
    times = [r["recorded_at"] for r in j["results"]]
    assert times == sorted(times, reverse=True)


def test_vocabulary_filter(client):
    j = post(client, {"method": "fallback", "filters": {"terms": ["motorcycle"]}, "page_size": 50}).get_json()
    assert j["total"] > 0
    assert all("motorcycle" in " ".join(r["captions_generated_window"]).lower() for r in j["results"])


def test_uninterpretable_is_422_with_error_object(client):
    resp = post(client, {"query": "12345 !!!"})
    assert resp.status_code == 422
    j = resp.get_json()
    assert set(j) == {"code", "message", "request_id", "retryable", "details"}
    assert resp.headers["X-Request-ID"] == j["request_id"]


def test_invalid_requests(client):
    assert post(client, {"query": "car", "method": "magic"}).status_code == 400
    assert client.post("/api/v1/search", data="not json", content_type="text/plain").status_code == 400
    assert client.get("/api/v1/events/EV-NOPE").status_code == 404


def test_empty_result_is_200(client):
    j = post(client, {"query": "car", "filters": {"min_score": 99}}).get_json()
    assert j["total"] == 0 and j["results"] == []


def test_paging_cap_and_cursor(client):
    j = client.get("/api/v1/events?page_size=1000").get_json()
    assert len(j["results"]) == 100 and j["next_cursor"]
    j2 = client.get(f"/api/v1/events?page_size=100&cursor={j['next_cursor']}").get_json()
    assert not {r["evidence_id"] for r in j["results"]} & {r["evidence_id"] for r in j2["results"]}


def test_no_narrative_fields(client):
    allowed = {"evidence_id", "event_id", "camera_id", "recorded_at", "anomaly_score", "metadata_synthetic",
               "caption_generated", "captions_generated_window", "caption_reference", "caption_best_match",
               "window_s", "video_duration_s", "localization", "match_score", "component_ranks", "matched_terms",
               "caption_ours", "caption_ours_beam"}  # stored captions of our trained model
    j = post(client, {"query": "people fighting", "page_size": 3}).get_json()
    assert all(set(r) <= allowed for r in j["results"])


def test_pages_render(client):
    for p in ("/", "/?q=smoke+after+an+explosion", "/evaluation", "/analysis", "/api"):
        resp = client.get(p)
        assert resp.status_code == 200, p
        assert b"Robbery" not in resp.data or p in ("/evaluation", "/analysis")
    rid = post(client, {"query": "car"}).get_json()["results"][0]["evidence_id"]
    assert client.get(f"/records/{rid}").status_code == 200
    assert client.get("/api/v1/openapi.json").get_json()["openapi"].startswith("3.1")


def test_search_our_trained_captions(client):
    j = post(client, {"query": "man took money from the table", "index": "ours", "page_size": 3}).get_json()
    assert j["index"] == "ours" and len(j["results"]) == 3
    assert all(r["caption_ours"] for r in j["results"])
    assert "ours" in client.get("/api/v1/health").get_json()["indexes"]
    bad = post(client, {"query": "car", "index": "nonsense"})
    assert bad.status_code in (400, 422)


def test_event_frames_player(client, tmp_path):
    """With a frame folder, the record page plays the event's 32 frames; without one it degrades quietly."""
    import numpy as np
    import cv2
    from survnlp.captioning.swinbert.prepare_frames import to_grid
    app = client.application
    j = post(client, {"query": "car", "page_size": 1}).get_json()["results"][0]
    eid, evid = j["event_id"], j["evidence_id"]
    assert client.get(f"/frames/{evid}.jpg").status_code == 404           # no frame folder configured
    d = tmp_path / eid.split("__")[0]
    d.mkdir()
    cv2.imwrite(str(d / f"{eid}.jpg"), to_grid(np.zeros((32, 32, 32, 3), np.uint8)))
    app.config["FRAMES_DIR"] = str(tmp_path)
    try:
        r = client.get(f"/frames/{evid}.jpg")
        assert r.status_code == 200 and r.mimetype == "image/jpeg"
        page = client.get(f"/records/{evid}").get_data(as_text=True)
        assert "Event frames" in page and f"/frames/{evid}.jpg" in page
    finally:
        app.config["FRAMES_DIR"] = ""
