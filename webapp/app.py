"""Evidence search web app + API (FYP Tier 3 retrieval module).

Run:  python webapp/app.py   (or: flask --app webapp.app run)
      python webapp/app.py --frames D:\\uca_frames   (also show each event's frames)
Then open http://127.0.0.1:5000

API (subset of SRS Table 5, under /api/v1):
  POST /api/v1/search            description search within filters, or filter-only fallback
  GET  /api/v1/events            list records by camera / time / score (cursor paged)
  GET  /api/v1/events/<id>       one record with its stored captions and source timeline
  GET  /api/v1/health            index status
  GET  /frames/<id>.jpg          the 32-frame grid of an event (only with --frames)
  GET  /api/v1/openapi.json      OpenAPI 3.1 description
  POST /api/v1/uploads           upload a video (multipart) to be captioned by our trained SwinBERT
  GET  /api/v1/uploads[/<id>]    upload list / one upload with its status and captions
  DELETE /api/v1/uploads/<id>    remove an upload
Errors use the SRS error object {code, message, request_id, retryable, details}.
Authentication (SRS NFR-SEC-06..09) belongs to the FYP dashboard and is out of
scope for this course module.
"""
from __future__ import annotations

import json
import os
import sys
import uuid
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402
from flask import Flask, abort, g, jsonify, redirect, render_template, request, send_file, send_from_directory  # noqa: E402

from survnlp import paths  # noqa: E402
from survnlp.retrieval.engine import FIXED_VOCAB, SearchEngine  # noqa: E402
from survnlp.retrieval.query_parser import QueryError  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from uploads import DECODING, Captioner, UploadStore  # noqa: E402

API_BODY_LIMIT = 1 << 20          # 1 MiB for JSON API requests (IF-COM-07)
UPLOAD_LIMIT = 2 << 30            # 2 GiB for video uploads


def api_error(status: int, code: str, message: str, retryable=False, details=None):
    resp = jsonify({"code": code, "message": message, "request_id": g.get("request_id"),
                    "retryable": retryable, "details": details or {}})
    resp.status_code = status
    return resp


def create_app(engine: SearchEngine | None = None, captioner_factory=None, upload_dir: str | Path | None = None,
               ckpt: str | Path | None = None) -> Flask:
    app = Flask(__name__, template_folder="templates", static_folder="static")
    app.config["JSON_SORT_KEYS"] = False
    app.config["MAX_CONTENT_LENGTH"] = UPLOAD_LIMIT
    state = {"engine": engine}
    captioner = Captioner(Path(ckpt or os.environ.get("UCA_CKPT", ROOT / "runs" / "swinbert_frozenB" / "best.pt")),
                          captioner_factory)
    store = UploadStore(Path(upload_dir or os.environ.get("UCA_UPLOADS", ROOT / "runs" / "uploads")), captioner)
    app.extensions["uploads"] = store
    app.config.setdefault("FRAMES_DIR", os.environ.get("UCA_FRAMES_DIR", ""))

    def frame_file(event_id: str) -> Path | None:
        """The 4 x 8 frame grid saved by prepare_frames for one event, if the frame cache is present."""
        root = app.config.get("FRAMES_DIR")
        if not root:
            return None
        f = Path(root) / event_id.split("__")[0] / f"{event_id}.jpg"
        return f if f.exists() else None

    @app.context_processor
    def _frames_ctx():
        return {"has_frames": lambda r: frame_file(r["event_id"]) is not None,
                "frames_on": bool(app.config.get("FRAMES_DIR")),
                "model_status": captioner.status}

    import re
    from markupsafe import Markup, escape

    @app.template_filter("highlight")
    def highlight(text, terms):
        """Mark words whose lowercase form starts with a matched index lemma."""
        out = str(escape(text))
        for t in sorted(terms or [], key=len, reverse=True):
            if len(t) < 3:
                continue
            out = re.sub(rf"\b({re.escape(t)}[a-z]*)\b", r"<mark>\1</mark>", out, flags=re.I)
        return Markup(out)

    @app.template_filter("ago")
    def ago(ts):
        import time as _t
        return _t.strftime("%d %b %Y, %H:%M", _t.localtime(ts)) if ts else ""

    @app.template_filter("when")
    def when(iso):
        return f"{iso[:10]} {iso[11:19]} UTC" if iso else ""

    def eng() -> SearchEngine:
        if state["engine"] is None:
            state["engine"] = SearchEngine()
        return state["engine"]

    @app.before_request
    def _rid():
        g.request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:16]
        if (request.path.startswith("/api/") and request.path != "/api/v1/uploads"
                and (request.content_length or 0) > API_BODY_LIMIT):
            return api_error(413, "too_large", "The request body is larger than 1 MiB.")

    @app.after_request
    def _hdr(resp):
        resp.headers["X-Request-ID"] = g.get("request_id", "")
        return resp

    # ------------------------------------------------------------------ API
    def _search_from(payload: dict):
        f = payload.get("filters") or {}
        try:
            return eng().search(
                query=payload.get("query", "") or "", method=payload.get("method", "hybrid"),
                index=payload.get("index", "generated"), cameras=f.get("camera_ids"),
                time_from=f.get("time_from"), time_to=f.get("time_to"),
                min_score=f.get("min_score"), terms=f.get("terms"),
                page_size=payload.get("page_size", 20), cursor=payload.get("cursor"))
        except QueryError as ex:
            return api_error(422, "query_not_processable", f"The request could not be processed: {ex}")
        except (ValueError, TypeError) as ex:
            return api_error(400, "invalid_request", str(ex))

    @app.post("/api/v1/search")
    def api_search():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return api_error(400, "invalid_json", "Send a JSON object body.")
        res = _search_from(payload)
        if not isinstance(res, dict):
            return res
        res["request_id"] = g.request_id
        return jsonify(res)

    @app.get("/api/v1/events")
    def api_events():
        a = request.args
        payload = {"query": "", "method": "fallback",
                   "filters": {"camera_ids": a.getlist("camera_id") or None, "time_from": a.get("from"),
                               "time_to": a.get("to"), "min_score": a.get("min_score", type=float)},
                   "page_size": a.get("page_size", 50, type=int), "cursor": a.get("cursor")}
        res = _search_from(payload)
        if not isinstance(res, dict):
            return res
        return jsonify({"results": res["results"], "next_cursor": res["next_cursor"], "total": res["total"],
                        "request_id": g.request_id})

    @app.get("/api/v1/events/<evid>")
    def api_event(evid):
        r = eng().record(evid)
        if r is None:
            return api_error(404, "not_found", f"No evidence record {evid}.")
        return jsonify(r)

    @app.get("/api/v1/health")
    def api_health():
        h = dict(eng().health())
        h["captioner"] = captioner.status()
        h["uploads"] = len(store.all())
        return jsonify(h)

    # ------------------------------------------------------------------ uploads (API)
    def _upload_view(m: dict) -> dict:
        return dict(m, page_url=f"/uploads/{m['id']}", video_url=f"/uploads/{m['id']}/video")

    @app.post("/api/v1/uploads")
    def api_upload_create():
        f = request.files.get("video")
        if f is None or not f.filename:
            return api_error(400, "no_file", "Attach a video file in the 'video' field.")
        if not captioner.available():
            return api_error(503, "captioner_unavailable",
                             "The trained captioning model was not found on this machine.", retryable=False,
                             details={"checkpoint": str(captioner.ckpt)})
        try:
            m = store.create(f, f.filename, request.form.get("title", ""), request.form.get("camera", ""),
                             request.form.get("segment_s", 8), request.form.get("decoding", "beam3"))
        except ValueError as ex:
            return api_error(400, "invalid_upload", str(ex))
        resp = jsonify(_upload_view(m))
        resp.status_code = 202
        return resp

    @app.get("/api/v1/uploads")
    def api_upload_list():
        return jsonify({"uploads": [_upload_view(m) for m in store.all()], "captioner": captioner.status()})

    @app.get("/api/v1/uploads/<uid>")
    def api_upload_get(uid):
        m = store.meta(uid)
        if m is None:
            return api_error(404, "not_found", f"No upload {uid}.")
        return jsonify(_upload_view(m))

    @app.delete("/api/v1/uploads/<uid>")
    def api_upload_delete(uid):
        if store.meta(uid) is None:
            return api_error(404, "not_found", f"No upload {uid}.")
        if not store.delete(uid):
            return api_error(409, "busy", "This upload is still being captioned.", retryable=True)
        return ("", 204)

    @app.get("/api/v1/openapi.json")
    def api_openapi():
        return send_from_directory(Path(__file__).parent, "openapi.json")

    @app.errorhandler(404)
    def _404(e):
        if request.path.startswith("/api/"):
            return api_error(404, "not_found", "Unknown endpoint.")
        return render_template("message.html", title="Page not found",
                               message="That page does not exist. Go back to the search."), 404

    @app.errorhandler(413)
    def _413(e):
        return api_error(413, "too_large", "The upload is larger than 2 GiB.")

    # ------------------------------------------------------------------ UI
    @app.get("/")
    def ui_search():
        a = request.args
        q = a.get("q", "")
        ctx = {"q": q, "method": a.get("method", "hybrid"), "index": a.get("index", "generated"),
               "cameras": a.getlist("camera"), "min_score": a.get("min_score", ""),
               "t_from": a.get("from", ""), "t_to": a.get("to", ""), "terms": a.getlist("term"),
               "all_cameras": eng().cameras, "vocab": FIXED_VOCAB, "health": eng().health(),
               "res": None, "error": None, "searched": bool(a)}
        ctx["n_uploads"] = sum(1 for m in store.all() if m["status"] == "done")
        ctx["recent_uploads"] = [m for m in store.all() if m["status"] == "done"][:3]
        if a and ctx["index"] == "uploads":
            if store.analyzer is None:
                store.analyzer = eng().analyzer
            ctx["up_hits"] = store.search(q)
            return render_template("search.html", **ctx)
        if a:
            to_iso = lambda v: (v + ":00Z") if v and len(v) == 16 else (v or None)
            payload = {"query": q, "method": ctx["method"], "index": ctx["index"],
                       "filters": {"camera_ids": ctx["cameras"] or None, "time_from": to_iso(ctx["t_from"]),
                                   "time_to": to_iso(ctx["t_to"]),
                                   "min_score": float(ctx["min_score"]) if ctx["min_score"] else None,
                                   "terms": ctx["terms"] or None},
                       "page_size": 20, "cursor": a.get("cursor")}
            res = _search_from(payload)
            if isinstance(res, dict):
                ctx["res"] = res
            else:
                ctx["error"] = res.get_json()["message"]
        return render_template("search.html", **ctx)

    @app.get("/records/<evid>")
    def ui_record(evid):
        r = eng().record(evid)
        if r is None:
            abort(404)
        return render_template("record.html", r=r, back=request.referrer)

    @app.get("/evaluation")
    def ui_eval():
        return render_template("evaluation.html", t=load_tables(), j=load_json())

    @app.get("/analysis")
    def ui_analysis():
        return render_template("analysis.html", t=load_tables(), j=load_json())

    @app.get("/api")
    def ui_api():
        return render_template("api.html")

    @app.get("/team")
    def ui_team():
        team = json.loads((Path(__file__).parent / "team.json").read_text(encoding="utf-8"))
        return render_template("team.html", team=team)

    # ------------------------------------------------------------------ uploads (UI)
    @app.get("/upload")
    def ui_upload():
        return render_template("upload.html", uploads=store.all(), captioner=captioner.status(), decoding=DECODING)

    @app.get("/uploads/<uid>")
    def ui_upload_view(uid):
        m = store.meta(uid)
        if m is None:
            abort(404)
        return render_template("upload_view.html", m=m, t=request.args.get("t", type=float))

    @app.post("/upload")
    def ui_upload_post():
        f = request.files.get("video")
        err = None
        if f is None or not f.filename:
            err = "Choose a video file first."
        elif not captioner.available():
            err = "The trained captioning model was not found on this machine."
        else:
            try:
                m = store.create(f, f.filename, request.form.get("title", ""), request.form.get("camera", ""),
                                 request.form.get("segment_s", 8), request.form.get("decoding", "beam3"))
                return redirect(f"/uploads/{m['id']}")
            except ValueError as ex:
                err = str(ex)
        return render_template("upload.html", uploads=store.all(), captioner=captioner.status(),
                               decoding=DECODING, error=err), 400

    @app.post("/uploads/<uid>/delete")
    def ui_upload_delete(uid):
        store.delete(uid)
        return redirect("/upload")

    @app.get("/uploads/<uid>/captions.vtt")
    def upload_vtt(uid):
        m = store.meta(uid)
        if m is None:
            abort(404)
        ts = lambda s: f"{int(s // 3600):02d}:{int(s % 3600 // 60):02d}:{s % 60:06.3f}"
        body = "WEBVTT\n\n" + "\n".join(f"{x['k'] + 1}\n{ts(x['start_s'])} --> {ts(x['end_s'])}\n{x['caption']}\n"
                                         for x in m["segments"])
        resp = app.response_class(body, mimetype="text/vtt")
        resp.headers["Content-Disposition"] = f"attachment; filename=captions_{uid}.vtt"
        return resp

    @app.get("/uploads/<uid>/video")
    def upload_video(uid):
        f = store.video_file(uid)
        if f is None or not f.exists():
            abort(404)
        return send_file(f, conditional=True)

    @app.get("/uploads/<uid>/grid/<int:k>.jpg")
    def upload_grid(uid, k):
        if store.meta(uid) is None:
            abort(404)
        f = store.dir(uid) / f"grid_{k}.jpg"
        if not f.exists():
            abort(404)
        return send_file(f, mimetype="image/jpeg", max_age=3600)

    @app.get("/frames/<evid>.jpg")
    def frames(evid):
        r = eng().record(evid)
        f = frame_file(r["event_id"]) if r else None
        if f is None:
            abort(404)
        resp = send_from_directory(f.parent, f.name, mimetype="image/jpeg", max_age=86400)
        return resp

    @app.get("/figures/<path:name>")
    def figure(name):
        return send_from_directory(paths.FIGURES, name)

    return app


@lru_cache(maxsize=1)
def load_tables() -> dict:
    out = {}
    for fn in sorted(paths.TABLES.glob("*.csv")):
        df = pd.read_csv(fn).fillna("")
        out[fn.stem] = df.to_html(index=False, classes="data", border=0, escape=True)
    return out


@lru_cache(maxsize=1)
def load_json() -> dict:
    out = {}
    for fn in paths.JSON_OUT.glob("*.json"):
        out[fn.stem] = json.loads(fn.read_text())
    return out


app = create_app()

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=5000)
    p.add_argument("--frames", default=os.environ.get("UCA_FRAMES_DIR", ""),
                   help="folder made by prepare_frames (e.g. D:\\uca_frames) to show event frames")
    p.add_argument("--ckpt", default="", help="trained checkpoint (default runs/swinbert_frozenB/best.pt)")
    p.add_argument("--no_preload", action="store_true", help="load the captioning model on the first upload instead of at start")
    a = p.parse_args()
    app.config["FRAMES_DIR"] = a.frames
    cap = app.extensions["uploads"].captioner
    if a.ckpt:
        cap.ckpt = Path(a.ckpt)
    if cap.available():
        print(f"Captioning model: {cap.ckpt}")
        if not a.no_preload:
            import threading
            threading.Thread(target=cap.load, daemon=True).start()
    else:
        print(f"Captioning model not found at {cap.ckpt}; video upload is disabled.")
    if a.frames:
        print(f"Showing event frames from {a.frames}")
    print("Open http://%s:%d  (the search index loads on the first page, about 10-20 s)" % (a.host, a.port))
    app.run(host=a.host, port=a.port, debug=False)
