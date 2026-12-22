"""Search engine behind the web app and the /api/v1 endpoints.

The archive is the UCA *test* split (4,331 event records, never used for
training or tuning). Each record carries FYP-style evidence fields:
evidence_id, camera_id, recorded_at (UTC), anomaly_score (synthetic, see
data.synthetic_metadata) and the stored captions.

Modes (returned to the caller as `mode`, SRS REQ-RET-10):
  hybrid   RRF(BM25 + aligned dual encoder)   - default, semantic index up
  semantic aligned dual encoder only
  lexical  BM25 only
  fallback filter-only listing (camera / time / score / fixed vocabulary),
           newest first; used when there is no description, when the
           semantic index is unavailable, or when requested.
Retrieval returns stored fields only - never narratives (REQ-RET-08).
"""
from __future__ import annotations

import base64
import hashlib
import json
import pickle
import time
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np

from .. import paths
from ..data import load_events
from .bm25 import BM25
from .fusion import rrf, score_to_rank
from .query_parser import ParsedQuery, parse_query, passes

MAX_PAGE = 100

# Fixed caption vocabulary for the Tier 3 fallback (TBD-9): scene and activity
# terms frequent in held-out captions. Matching is on lemmas.
FIXED_VOCAB = ("car", "truck", "motorcycle", "bicycle", "bus", "road", "parking", "door", "store", "counter",
               "room", "shelf", "street", "sidewalk", "walk", "run", "drive", "ride", "enter", "leave",
               "stop", "fall", "crowd", "smoke", "fire", "police", "dog", "child", "bag", "phone")


def evidence_id(event_id: str) -> str:
    return "EV-" + hashlib.sha256(event_id.encode()).hexdigest()[:8].upper()


@dataclass
class Hit:
    idx: int
    score: float
    ranks: dict


class SearchEngine:
    def __init__(self, model_file=None):
        t0 = time.time()
        self.events = list(load_events("test"))
        self.records = []
        for e in self.events:
            self.records.append({
                "evidence_id": evidence_id(e.event_id), "event_id": e.event_id, "camera_id": e.camera_id,
                "recorded_at": e.recorded_at, "anomaly_score": e.anomaly_score,
                "metadata_synthetic": True,
                "caption_generated": e.gen_mode, "captions_generated_window": list(dict.fromkeys(e.gen_window)),
                "caption_reference": e.text,
                "window_s": [round(e.start, 1), round(e.end, 1)], "video_duration_s": round(e.video_duration, 1),
                "localization": "unlocalized (full frame)",
            })
        # captions written by our own trained SwinBERT (results/own_captions), if present
        self.own = {}
        for key, fn in (("caption_ours", "test_g_nr3.json"), ("caption_ours_beam", "test_b3_nr3.json")):
            f = paths.ROOT / "results" / "own_captions" / fn
            if f.exists():
                pred = json.load(open(f, encoding="utf-8-sig"))["predictions"]
                for r in self.records:
                    r[key] = pred.get(r["event_id"])
                self.own[key] = True
        self.by_eid = {r["evidence_id"]: i for i, r in enumerate(self.records)}
        self.times = np.array([datetime.fromisoformat(r["recorded_at"].replace("Z", "+00:00")).timestamp() for r in self.records])
        self.now = datetime.fromtimestamp(self.times.max(), tz=timezone.utc)
        self.cameras = sorted({r["camera_id"] for r in self.records})
        self.semantic_ok = False
        self.load_error = None
        try:
            with open(model_file or paths.PROCESSED / "retrieval_models.pkl", "rb") as f:
                m = pickle.load(f)
            self.analyzer, self.tuned, self.aligned = m["analyzer"], m["tuned"], m["aligned"]
            k1, b = m["bm25_params"]
            self.index = {}
            kinds = [("generated", [e.gen_doc for e in self.events]), ("reference", [e.text for e in self.events])]
            if "caption_ours" in self.own:
                kinds.append(("ours", [r.get("caption_ours") or "" for r in self.records]))
            for kind, docs in kinds:
                bm = BM25(self.analyzer, k1, b).fit(docs)
                D = self.aligned.encode_queries(docs) if kind == "reference" else self.aligned.encode_docs(docs)
                self.index[kind] = {"bm25": bm, "dense": D}
            self.semantic_ok = True
        except Exception as ex:  # REQ-RET-10: keep filter search available
            self.load_error = f"{type(ex).__name__}: {ex}"
        self.vocab_lemmas = self._vocab_index()
        self.startup_s = round(time.time() - t0, 1)

    # -------------------------------------------------------------- helpers
    def _vocab_index(self):
        from ..text import Lemmatizer, simple_tokens
        lem = getattr(getattr(self, "analyzer", None), "lemmatizer", None) or Lemmatizer()
        out = []
        for e in self.events:
            toks = set(lem(e.gen_doc)) | set(simple_tokens(e.gen_doc))
            out.append({t for t in FIXED_VOCAB if t in toks})
        return out

    def indexes(self) -> list[str]:
        return ["generated", "reference"] + (["ours"] if "caption_ours" in self.own else [])

    def health(self) -> dict:
        return {"status": "ok" if self.semantic_ok else "degraded", "records": len(self.records),
                "semantic_index": "available" if self.semantic_ok else "unavailable",
                "semantic_error": self.load_error, "startup_seconds": self.startup_s,
                "indexes": self.indexes(),
                "archive": "UCA test split (held out); metadata fields are synthetic"}

    @staticmethod
    def encode_cursor(offset: int) -> str:
        return base64.urlsafe_b64encode(f"o:{offset}".encode()).decode()

    @staticmethod
    def decode_cursor(c: str | None) -> int:
        if not c:
            return 0
        try:
            return int(base64.urlsafe_b64decode(c.encode()).decode().split(":")[1])
        except Exception as ex:
            raise ValueError("invalid cursor") from ex

    def filter_mask(self, pq: ParsedQuery) -> np.ndarray:
        return np.array([passes(r, pq) for r in self.records])

    # -------------------------------------------------------------- search
    def search(self, query: str = "", method: str = "hybrid", index: str = "generated",
               cameras=None, time_from=None, time_to=None, min_score=None, terms=None,
               page_size: int = 20, cursor: str | None = None) -> dict:
        if method not in ("hybrid", "semantic", "lexical", "fallback"):
            raise ValueError("method must be one of hybrid, semantic, lexical, fallback")
        if index not in self.indexes():
            raise ValueError("index must be one of " + ", ".join(self.indexes()))
        page_size = max(1, min(int(page_size), MAX_PAGE))
        offset = self.decode_cursor(cursor)
        pq = parse_query(query, self.now) if (query or "").strip() else ParsedQuery(text="")
        # explicit filters from the form/API override the parsed ones
        if cameras:
            pq.cameras = sorted(set(cameras))
        if time_from:
            pq.time_from, pq.time_to = time_from, time_to or "2100-01-01T00:00:00Z"
        if min_score is not None:
            pq.min_score = float(min_score)
        mask = self.filter_mask(pq)
        terms = [t.lower() for t in (terms or []) if t.lower() in FIXED_VOCAB]
        if terms:
            mask &= np.array([set(terms) <= v for v in self.vocab_lemmas])

        mode = method
        notice = None
        if not pq.text:
            mode = "fallback"
        elif not self.semantic_ok and method != "fallback":
            mode, notice = "fallback", "Description search is unavailable; showing filter results only."
        if mode == "fallback":
            idx = np.where(mask)[0]
            idx = idx[np.argsort(-self.times[idx], kind="stable")]
            hits = [Hit(int(i), None, {}) for i in idx]
            if pq.text and not notice:
                notice = "Filter-only mode: the description was not used for ranking."
        else:
            ix = self.index[index]
            s_bm = ix["bm25"].scores(pq.text)
            q = self.aligned.encode_queries([pq.text])[0]
            s_de = ix["dense"] @ q
            if mode == "lexical":
                s = s_bm.astype(float)
                keep = mask & (s_bm > 0)
            elif mode == "semantic":
                s = s_de.astype(float)
                keep = mask
            else:
                p = self.tuned["rrf_aligned"]
                s = rrf([s_bm[None, :], s_de[None, :]], p["k"], [1.0, p["w_dense"]])[0]
                keep = mask
            r_bm = score_to_rank(np.where(mask, s_bm, -np.inf)[None, :])[0]
            r_de = score_to_rank(np.where(mask, s_de, -np.inf)[None, :])[0]
            idx = np.where(keep)[0]
            idx = idx[np.argsort(-s[idx], kind="stable")]
            hits = [Hit(int(i), float(s[i]), {"bm25": int(r_bm[i]), "aligned": int(r_de[i])}) for i in idx]

        page = hits[offset: offset + page_size]
        nxt = self.encode_cursor(offset + page_size) if offset + page_size < len(hits) else None
        results = []
        for h in page:
            r = dict(self.records[h.idx])
            r["match_score"] = None if h.score is None else round(h.score, 5)
            r["component_ranks"] = h.ranks
            if pq.text and self.semantic_ok:
                r["matched_terms"] = self.index[index]["bm25"].matched_terms(pq.text, h.idx)
                qt = set(r["matched_terms"])
                win = ([r.get("caption_ours") or ""] if index == "ours"
                       else (r["captions_generated_window"] or [r["caption_generated"]]))
                best = max(win, key=lambda c: (len(qt & set(self.analyzer(c))), c == r["caption_generated"]))
                r["caption_best_match"] = best
            results.append(r)
        return {"mode": mode, "index": index, "query": query, "semantic_text": pq.text,
                "interpreted": pq.interpreted + ([f"vocabulary terms: {', '.join(terms)}"] if terms else []),
                "filters": {"camera_ids": pq.cameras, "time_from": pq.time_from, "time_to": pq.time_to,
                            "hour_from": pq.hour_from, "hour_to": pq.hour_to, "min_score": pq.min_score, "terms": terms},
                "ambiguities": pq.ambiguities, "notice": notice, "total": len(hits),
                "results": results, "next_cursor": nxt}

    def record(self, evid: str) -> dict | None:
        i = self.by_eid.get(evid)
        if i is None:
            return None
        r = dict(self.records[i])
        e = self.events[i]
        siblings = [x for x in self.events if x.video == e.video]
        r["source_timeline"] = [{"evidence_id": evidence_id(x.event_id), "window_s": [x.start, x.end],
                                 "is_this": x.event_id == e.event_id} for x in siblings[:200]]
        r["provenance"] = {"dataset": "UCA (UCF-Crime Annotation), test split", "event_id": e.event_id,
                           "source_video": e.video, "note": "Research provenance only; not shown to operators."}
        return r
