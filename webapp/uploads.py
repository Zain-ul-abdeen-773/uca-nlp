"""Video upload, captioning and search for the web app.

An operator uploads a video; a background worker cuts it into windows, runs our
trained SwinBERT on each window (same preprocessing as training) and stores the
captions. Finished uploads are searchable with BM25 over their captions.

Storage: <root>/<upload_id>/ holds the video, meta.json and one frame grid per
window (grid_<k>.jpg). Nothing is kept in memory that cannot be rebuilt from disk.
"""
from __future__ import annotations

import json
import queue
import shutil
import threading
import time
import uuid
from pathlib import Path

VIDEO_EXT = {".mp4", ".m4v", ".mov", ".avi", ".mkv", ".webm", ".mpg", ".mpeg", ".wmv"}
BROWSER_PLAYABLE = {".mp4", ".m4v", ".webm", ".mov"}
DECODING = {
    "beam3": {"label": "Beam 3, no repeated trigrams", "beams": 3, "no_repeat_ngram": 3},
    "greedy_nr": {"label": "Greedy, no repeated trigrams", "beams": 1, "no_repeat_ngram": 3},
    "greedy": {"label": "Greedy (as trained)", "beams": 1, "no_repeat_ngram": 0},
}
MAX_WINDOWS = 60


class Captioner:
    """Loads the trained model once, on first use, and captions clip tensors."""

    def __init__(self, ckpt: Path, factory=None):
        self.ckpt, self.factory = Path(ckpt), factory
        self.model = self.tok = self.device = None
        self.lock = threading.Lock()
        self.error = None

    def available(self) -> bool:
        return self.factory is not None or self.ckpt.exists()

    def status(self) -> dict:
        return {"available": self.available(), "loaded": self.model is not None,
                "checkpoint": str(self.ckpt), "error": self.error}

    def load(self):
        with self.lock:
            if self.model is not None:
                return
            import torch
            if self.factory is not None:
                self.model, self.tok = self.factory()
                self.device = next(self.model.parameters()).device
                return
            import sys
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
            from caption_video import load_model
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.model, self.tok = load_model(str(self.ckpt), self.device)

    @property
    def num_frames(self):
        return self.model.cfg.num_frames

    @property
    def img_size(self):
        return self.model.cfg.img_size

    def caption(self, video, **gen):
        import torch
        with torch.no_grad(), torch.autocast(self.device.type, enabled=self.device.type == "cuda"):
            (text, lp), = self.model.generate(self.tok, video=video[None].to(self.device), return_scores=True, **gen)
        return text, lp


class UploadStore:
    def __init__(self, root: Path, captioner: Captioner, analyzer=None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.captioner, self.analyzer = captioner, analyzer
        self.jobs: queue.Queue[str] = queue.Queue()
        self._index = None
        self._index_lock = threading.Lock()
        self.worker = threading.Thread(target=self._work, daemon=True)
        self.worker.start()
        for m in self.all():                       # resume jobs cut off by a restart
            if m["status"] in ("queued", "loading_model", "captioning"):
                self._save(m["id"], status="queued", progress=0)
                self.jobs.put(m["id"])

    # ----------------------------------------------------------- records
    def dir(self, uid: str) -> Path:
        if not uid.isalnum():
            raise KeyError(uid)
        return self.root / uid

    def meta(self, uid: str) -> dict | None:
        try:
            f = self.dir(uid) / "meta.json"
        except KeyError:
            return None
        return json.loads(f.read_text()) if f.exists() else None

    def _save(self, uid: str, **upd) -> dict:
        m = self.meta(uid) or {}
        m.update(upd)
        tmp = self.dir(uid) / "meta.tmp"
        tmp.write_text(json.dumps(m, indent=1))
        tmp.replace(self.dir(uid) / "meta.json")
        return m

    def all(self) -> list[dict]:
        out = [json.loads(f.read_text()) for f in self.root.glob("*/meta.json")]
        return sorted(out, key=lambda m: m.get("created", 0), reverse=True)

    def video_file(self, uid: str) -> Path | None:
        m = self.meta(uid)
        return self.dir(uid) / m["file"] if m else None

    def delete(self, uid: str) -> bool:
        m = self.meta(uid)
        if not m or m["status"] in ("loading_model", "captioning"):
            return False
        shutil.rmtree(self.dir(uid), ignore_errors=True)
        self._index = None
        return True

    # ----------------------------------------------------------- create
    def create(self, fileobj, filename: str, title: str, camera: str, segment_s: float, decoding: str) -> dict:
        ext = Path(filename).suffix.lower()
        if ext not in VIDEO_EXT:
            raise ValueError(f"Unsupported file type {ext or '(none)'}; use mp4, mov, avi, mkv or webm.")
        if decoding not in DECODING:
            raise ValueError("Unknown decoding setting.")
        segment_s = float(segment_s)
        if not 2 <= segment_s <= 60:
            raise ValueError("Window length must be between 2 and 60 seconds.")
        uid = uuid.uuid4().hex[:10]
        d = self.dir(uid)
        d.mkdir(parents=True)
        fileobj.save(str(d / f"video{ext}"))
        m = {"id": uid, "title": (title or Path(filename).stem)[:120], "camera": (camera or "Uploaded")[:40],
             "original_name": Path(filename).name[:200], "file": f"video{ext}", "playable": ext in BROWSER_PLAYABLE,
             "created": time.time(), "segment_s": segment_s, "decoding": decoding,
             "decoding_label": DECODING[decoding]["label"], "status": "queued", "progress": 0,
             "segments": [], "error": None}
        (d / "meta.json").write_text(json.dumps(m, indent=1))
        self.jobs.put(uid)
        return m

    # ----------------------------------------------------------- worker
    def _work(self):
        while True:
            uid = self.jobs.get()
            try:
                self._run(uid)
            except Exception as ex:  # noqa: BLE001 - report any failure on the upload page
                self._save(uid, status="error", error=f"{type(ex).__name__}: {ex}")

    def _run(self, uid: str):
        import cv2
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        from caption_video import clip_tensor
        m = self.meta(uid)
        if m is None:
            return
        if not self.captioner.available():
            self._save(uid, status="error", error="The trained model was not found, so the video cannot be captioned.")
            return
        self._save(uid, status="loading_model", progress=0)
        t0 = time.time()
        self.captioner.load()
        cap = cv2.VideoCapture(str(self.dir(uid) / m["file"]))
        if not cap.isOpened():
            self._save(uid, status="error", error="OpenCV could not read this video file.")
            return
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        dur = total / fps
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        seg = max(m["segment_s"], dur / MAX_WINDOWS)
        starts, s = [], 0.0
        while s < dur - 0.5 or not starts:
            starts.append(s)
            s += seg
        windows = [(a, min(a + seg, dur)) for a in starts]
        self._save(uid, status="captioning", progress=0, duration_s=round(dur, 2), fps=round(fps, 2),
                   width=w, height=h, windows=len(windows), segment_used_s=round(seg, 2))
        gen = {k: v for k, v in DECODING[m["decoding"]].items() if k != "label"}
        segs = []
        for k, (a, b) in enumerate(windows):
            video, grid = clip_tensor(cap, fps, total, a, b, n=self.captioner.num_frames, size=self.captioner.img_size)
            cv2.imwrite(str(self.dir(uid) / f"grid_{k}.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 85])
            t1 = time.time()
            text, lp = self.captioner.caption(video, **gen)
            segs.append({"k": k, "start_s": round(a, 2), "end_s": round(b, 2), "caption": text,
                         "mean_log_prob": round(float(lp), 3), "seconds": round(time.time() - t1, 2)})
            self._save(uid, segments=segs, progress=round(100 * (k + 1) / len(windows)))
        cap.release()
        self._save(uid, status="done", progress=100, finished=time.time(), seconds_total=round(time.time() - t0, 1),
                   device=str(self.captioner.device))
        self._index = None

    # ----------------------------------------------------------- search
    def search(self, query: str, limit: int = 30) -> list[dict]:
        rows = [(m, s) for m in self.all() if m["status"] == "done" for s in m["segments"]]
        if not rows:
            return []
        if not query.strip() or self.analyzer is None:
            return [dict(s, upload=m) for m, s in rows][:limit]
        with self._index_lock:
            if self._index is None or self._index[0] != len(rows):
                from survnlp.retrieval.bm25 import BM25
                self._index = (len(rows), rows, BM25(self.analyzer, 2.0, 0.5).fit([s["caption"] for _, s in rows]))
            _, rows, bm = self._index
        sc = bm.scores(query)
        order = [i for i in sc.argsort()[::-1] if sc[i] > 0][:limit]
        out = []
        for i in order:
            m, s = rows[i]
            out.append(dict(s, upload=m, match_score=round(float(sc[i]), 3),
                            matched_terms=sorted(set(self.analyzer(query)) & set(self.analyzer(s["caption"])))))
        return out
