"""Video upload and captioning in the web app (tiny model on CPU, no downloads)."""
import io
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "webapp"))
sys.path.insert(0, str(ROOT / "tests"))


def _video_bytes(tmp_path, seconds=6, fps=10):
    import cv2
    p = tmp_path / "clip.avi"
    wr = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"MJPG"), fps, (96, 72))
    for i in range(seconds * fps):
        wr.write(np.full((72, 96, 3), (i * 5) % 255, np.uint8))
    wr.release()
    return p.read_bytes()


@pytest.fixture(scope="module")
def app_client(tmp_path_factory):
    import torch
    from app import create_app
    from survnlp.retrieval.engine import SearchEngine
    from test_demo_scripts import _tiny

    def factory():
        model, tok, _, _ = _tiny()
        return model, tok
    up = tmp_path_factory.mktemp("uploads")
    app = create_app(SearchEngine(), captioner_factory=factory, upload_dir=up)
    torch.set_num_threads(1)
    return app, app.test_client(), tmp_path_factory.mktemp("vid")


def _wait(c, uid, limit=120):
    t0 = time.time()
    while time.time() - t0 < limit:
        j = c.get(f"/api/v1/uploads/{uid}").get_json()
        if j["status"] in ("done", "error"):
            return j
        time.sleep(0.3)
    raise AssertionError("captioning did not finish")


def test_upload_is_captioned_and_searchable(app_client):
    app, c, tmp = app_client
    data = {"video": (io.BytesIO(_video_bytes(tmp)), "street clip.avi"), "segment_s": "3", "decoding": "greedy_nr",
            "camera": "Gate 2"}
    r = c.post("/api/v1/uploads", data=data, content_type="multipart/form-data")
    assert r.status_code == 202
    up = r.get_json()
    assert up["status"] == "queued" and up["page_url"] == f"/uploads/{up['id']}"
    j = _wait(c, up["id"])
    assert j["status"] == "done", j.get("error")
    assert j["windows"] == 2 and len(j["segments"]) == 2
    s = j["segments"][0]
    assert s["start_s"] == 0 and s["end_s"] == 3 and isinstance(s["caption"], str) and s["mean_log_prob"] <= 0
    # pages and files
    page = c.get(up["page_url"]).get_data(as_text=True)
    assert 'id="subtitle"' in page and "What the model saw" in page
    assert c.get(f"/uploads/{up['id']}/grid/1.jpg").status_code == 200
    assert c.get(f"/uploads/{up['id']}/video").status_code == 200
    vtt = c.get(f"/uploads/{up['id']}/captions.vtt").get_data(as_text=True)
    assert vtt.startswith("WEBVTT") and "00:00:00.000 --> 00:00:03.000" in vtt
    # searchable from the search page
    word = s["caption"].split()[0] if s["caption"] else "a"
    html = c.get(f"/?index=uploads&q={word}").get_data(as_text=True)
    assert "street clip" in html
    assert "street clip" in c.get("/upload").get_data(as_text=True)


def test_upload_rejects_bad_input(app_client):
    _, c, _ = app_client
    r = c.post("/api/v1/uploads", data={}, content_type="multipart/form-data")
    assert r.status_code == 400 and r.get_json()["code"] == "no_file"
    r = c.post("/api/v1/uploads", data={"video": (io.BytesIO(b"x"), "notes.txt")}, content_type="multipart/form-data")
    assert r.status_code == 400 and "Unsupported" in r.get_json()["message"]
    assert c.get("/api/v1/uploads/doesnotexist").status_code == 404
    assert c.get("/uploads/../../etc/video").status_code == 404


def test_upload_without_model_is_refused(tmp_path):
    from app import create_app
    from survnlp.retrieval.engine import SearchEngine
    c = create_app(SearchEngine(), upload_dir=tmp_path, ckpt=tmp_path / "missing.pt").test_client()
    r = c.post("/api/v1/uploads", data={"video": (io.BytesIO(b"x"), "a.mp4")}, content_type="multipart/form-data")
    assert r.status_code == 503
    assert "model was not found" in c.get("/upload").get_data(as_text=True)


def test_delete_upload(app_client):
    _, c, tmp = app_client
    r = c.post("/api/v1/uploads", data={"video": (io.BytesIO(_video_bytes(tmp, 2)), "short.avi")},
               content_type="multipart/form-data")
    uid = r.get_json()["id"]
    _wait(c, uid)
    assert c.delete(f"/api/v1/uploads/{uid}").status_code == 204
    assert c.get(f"/api/v1/uploads/{uid}").status_code == 404


def test_team_page_lists_three_members(app_client):
    _, c, _ = app_client
    html = c.get("/team").get_data(as_text=True)
    for name, reg in (("Omer Khan", "2023578"), ("Zain Ul Abdeen", "2023773"), ("Muhammad Umar", "2023535")):
        assert name in html and reg in html
    nav = c.get("/").get_data(as_text=True)
    assert nav.index('href="/api"') < nav.index('href="/team"')
