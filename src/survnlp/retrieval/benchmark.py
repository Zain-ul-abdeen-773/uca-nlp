"""Step 3: retrieval experiments.

Collections (all built from the UCA *test* split; tuning uses the *val* split)
  E1 Event / generated index : every event is a record whose text is the
     SwinBERT captions inside its window; the query is the event's human UCA
     sentence (written from the footage, independent of the generated text).
  E2 Video split-half        : per video, odd-numbered events form the record
     (index), even-numbered events are queries (<= 10 per video). The record is
     indexed twice over the *same time windows*: with the human sentences and
     with the SwinBERT captions. Same queries, same targets -> the gap isolates
     captioning error from retrieval error.
  E3 UCA-100                 : 100 stratified records, 60 hand-written operator
     queries (20 val / 40 test), human and generated index.
  E4 Metadata filters        : E1 test with camera and camera+time filters
     (synthetic FYP metadata), identical filters for every ranking method.

Methods: BM25, TF-IDF, LSA, SIF-GloVe, SIF-Word2Vec, Aligned (ours, generated
index only), RRF(BM25 + best dense), RRF(BM25 + Aligned), convex score fusion.
"""
from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import pandas as pd

from .. import paths, viz
from .. import text as T
from ..data import load_events
from .align import AlignedEncoder
from .bm25 import BM25
from .encoders import ConcatEncoder, make_encoder
from .fusion import convex, rrf
from .metrics import bootstrap_ci, paired_randomization, ranks_from_scores, summarize
from .uca100 import load_queries, select_records

DENSE = ("tfidf", "lsa", "sif-glove", "sif-w2v")
LABEL = {"bm25": "BM25", "tfidf": "TF-IDF cosine", "lsa": "LSA (300-d)", "sif-glove": "SIF-GloVe",
         "sif-w2v": "SIF-Word2Vec (UCA)", "aligned": "Aligned dual encoder (ours)"}


@dataclass
class Setting:
    name: str
    queries: list[str]
    docs: list[str]                       # text used by BM25 / TF-IDF
    target: np.ndarray
    doc_sents: list[list[str]] | None = None  # for mean-pooled dense document vectors
    kind: str = "generated"               # generated | human
    q_video: np.ndarray | None = None
    d_video: np.ndarray | None = None
    valid: dict = field(default_factory=dict)  # filter name -> (Q, D) bool mask
    q_events: list | None = None          # the query events (for error analysis)


class Models:
    """Everything fitted on the training split only."""

    def __init__(self, verbose=True):
        t0 = time.time()
        tr = load_events("train")
        self.fit_texts = [e.text for e in tr] + [e.gen_doc for e in tr]
        self.lemmatizer = T.default_lemmatizer()
        self.analyzer = T.analyzer(self.lemmatizer)
        self.encs = {}
        for n in DENSE:
            self.encs[n] = make_encoder(n).fit(self.fit_texts)
            if verbose:
                print(f"  fitted {n} ({time.time() - t0:.0f}s)")
        base = ConcatEncoder([self.encs["lsa"], self.encs["sif-glove"], self.encs["sif-w2v"]])
        va = load_events("val")
        self.aligned = AlignedEncoder(base).fit(
            [e.text for e in tr], [e.gen_doc for e in tr],
            [e.text for e in va], [e.gen_doc for e in va], np.arange(len(va)))
        self.bm25_params = (1.2, 0.75)
        if verbose:
            print(f"  aligned encoder: val MRR {self.aligned.history[0]['val_MRR']} -> {self.aligned.best_val_mrr} "
                  f"({len(self.aligned.history) - 1} epochs, {time.time() - t0:.0f}s)")


def _dense_docs(enc_fn, st: Setting):
    if st.doc_sents is None:
        D = enc_fn(st.docs)
    else:
        flat = [s for ss in st.doc_sents for s in ss]
        E = enc_fn(flat)
        E = E.toarray() if hasattr(E, "toarray") else E
        D, i = [], 0
        for ss in st.doc_sents:
            v = E[i:i + len(ss)].mean(0)
            D.append(v / (np.linalg.norm(v) + 1e-12))
            i += len(ss)
        D = np.vstack(D)
    return D


def base_scores(m: Models, st: Setting, include_aligned: bool | None = None) -> dict[str, np.ndarray]:
    S = {}
    bm = BM25(m.analyzer, *m.bm25_params).fit(st.docs)
    S["bm25"] = bm.score_matrix(st.queries).astype(np.float32)
    for n in DENSE:
        enc = m.encs[n]
        Q = enc.encode(st.queries)
        D = _dense_docs(enc.encode, st)
        M = Q @ D.T
        S[n] = np.asarray(M.toarray() if hasattr(M, "toarray") else M, dtype=np.float32)
    if include_aligned if include_aligned is not None else st.kind == "generated":
        Q = m.aligned.encode_queries(st.queries)
        D = _dense_docs(m.aligned.encode_docs, st)
        S["aligned"] = (Q @ D.T).astype(np.float32)
    return S


def evaluate(S: np.ndarray, st: Setting, valid=None) -> np.ndarray:
    return ranks_from_scores(S, st.target, valid)


def video_ranks(S, st: Setting) -> np.ndarray:
    M = st.q_video[:, None] == st.d_video[None, :]
    t = np.where(M, S, -np.inf).max(1)
    return 1 + np.where(~M, S >= t[:, None], False).sum(1)


# --------------------------------------------------------------------------- settings
def setting_e1(split: str) -> Setting:
    ev = load_events(split)
    vid = {v: i for i, v in enumerate(dict.fromkeys(e.video for e in ev))}
    v = np.array([vid[e.video] for e in ev])
    cam = np.array([e.camera_id for e in ev])
    ts = np.array([datetime.fromisoformat(e.recorded_at.replace("Z", "+00:00")).timestamp() for e in ev])
    cam_mask = cam[:, None] == cam[None, :]
    time_mask = np.abs(ts[:, None] - ts[None, :]) <= 6 * 3600
    return Setting(f"E1-{split}", [e.text for e in ev], [e.gen_doc for e in ev], np.arange(len(ev)),
                   kind="generated", q_video=v, d_video=v,
                   valid={"camera": cam_mask, "camera+6h window": cam_mask & time_mask})


def setting_e2(split: str, kind: str, max_q_per_video: int = 10, seed: int = 0) -> Setting:
    ev = load_events(split)
    by_v: dict[str, list] = {}
    for e in ev:
        by_v.setdefault(e.video, []).append(e)
    rng = random.Random(seed)
    queries, target, docs, sents, q_events = [], [], [], [], []
    for vi, (v, es) in enumerate(e for e in by_v.items() if len(e[1]) >= 2):
        idx_docs = [e for e in es if e.idx % 2 == 1]
        idx_q = [e for e in es if e.idx % 2 == 0]
        if len(idx_q) > max_q_per_video:
            idx_q = rng.sample(idx_q, max_q_per_video)
        if kind == "human":
            ss = [e.text for e in idx_docs]
        else:
            ss = list(dict.fromkeys(c for e in idx_docs for c in e.gen_window))
        d = len(docs)
        docs.append(" . ".join(ss))
        sents.append(ss)
        for q in idx_q:
            queries.append(q.text)
            target.append(d)
            q_events.append(q)
    return Setting(f"E2-{split}-{kind}", queries, docs, np.array(target), doc_sents=sents, kind=kind, q_events=q_events)


def setting_e3(kind: str, split: str) -> Setting:
    recs = select_records()
    pos = {e.event_id: i for i, e in enumerate(recs)}
    qs = [q for q in load_queries() if q["split"] == split]
    docs = [e.text if kind == "human" else e.gen_doc for e in recs]
    return Setting(f"E3-{split}-{kind}", [q["query"] for q in qs], docs,
                   np.array([pos[q["target"]] for q in qs]), kind=kind)


# --------------------------------------------------------------------------- tuning
def tune(m: Models, log) -> dict:
    st = setting_e1("val")
    best = None
    bm = BM25(m.analyzer).fit(st.docs)
    grid = []
    for k1 in (0.6, 0.9, 1.2, 1.5, 2.0):
        for b in (0.3, 0.5, 0.75, 0.9, 1.0):
            r = summarize(evaluate(bm.set_params(k1, b).score_matrix(st.queries), st))["MRR"]
            grid.append({"k1": k1, "b": b, "MRR": r})
            if best is None or r > best[2]:
                best = (k1, b, r)
    m.bm25_params = best[:2]
    log(f"  BM25 tuned on val: k1={best[0]} b={best[1]} MRR={best[2]}")
    S = base_scores(m, st)
    val = {k: summarize(evaluate(v, st))["MRR"] for k, v in S.items()}
    best_dense = max(DENSE, key=lambda n: val[n])
    tuned = {"bm25": {"k1": best[0], "b": best[1], "grid": grid}, "val_MRR": val, "best_dense": best_dense}
    for partner in (best_dense, "aligned"):
        cands = []
        for k in (10, 30, 60, 100):
            for w in (0.5, 1.0, 2.0):
                r = summarize(evaluate(rrf([S["bm25"], S[partner]], k, [1.0, w]), st))["MRR"]
                cands.append((r, k, w))
        r, k, w = max(cands)
        tuned[f"rrf_{partner}"] = {"k": k, "w_dense": w, "val_MRR": r}
    cands = [(summarize(evaluate(convex(S["bm25"], S["aligned"], a), st))["MRR"], a) for a in np.round(np.arange(0, 1.01, 0.1), 2)]
    r, a = max(cands)
    tuned["convex_aligned"] = {"alpha_bm25": float(a), "val_MRR": r}
    log(f"  val MRR: {val}; best dense = {best_dense}; fusion: "
        f"{ {k: v for k, v in tuned.items() if k.startswith(('rrf', 'convex'))} }")
    return tuned


def all_methods(S: dict, tuned: dict) -> dict[str, np.ndarray]:
    out = dict(S)
    bd = tuned["best_dense"]
    p = tuned[f"rrf_{bd}"]
    out[f"rrf(bm25+{bd})"] = rrf([S["bm25"], S[bd]], p["k"], [1.0, p["w_dense"]])
    if "aligned" in S:
        p = tuned["rrf_aligned"]
        out["rrf(bm25+aligned)"] = rrf([S["bm25"], S["aligned"]], p["k"], [1.0, p["w_dense"]])
        out["convex(bm25,aligned)"] = convex(S["bm25"], S["aligned"], tuned["convex_aligned"]["alpha_bm25"])
    return out


def label(k: str) -> str:
    if k in LABEL:
        return LABEL[k]
    if k.startswith("rrf("):
        parts = k[4:-1].split("+")
        return "RRF(" + " + ".join(LABEL.get(p, p).replace(" (ours)", "") for p in parts) + ")"
    if k.startswith("convex("):
        return "Convex(BM25, Aligned)"
    return k


def table(methods: dict, st: Setting, ci=True, with_video=False) -> tuple[pd.DataFrame, dict]:
    rows, ranks = [], {}
    for k, S in methods.items():
        r = evaluate(S, st)
        ranks[k] = r
        row = {"method": label(k), **summarize(r)}
        if ci:
            lo, hi = bootstrap_ci(r)
            row["MRR 95% CI"] = f"[{lo}, {hi}]"
        if with_video:
            vr = video_ranks(S, st)
            row["video R@1"] = round(100 * float(np.mean(vr <= 1)), 2)
            row["video R@5"] = round(100 * float(np.mean(vr <= 5)), 2)
        rows.append(row)
    return pd.DataFrame(rows), ranks


MODEL_FILE = paths.PROCESSED / "retrieval_models.pkl"


def save_models(m: Models, tuned: dict) -> None:
    """Persist the fitted, training-split-only models for the web app."""
    import pickle
    with open(MODEL_FILE, "wb") as f:
        pickle.dump({"analyzer": m.analyzer, "bm25_params": m.bm25_params, "encs": {"tfidf": m.encs["tfidf"]},
                     "aligned": m.aligned, "tuned": {k: v for k, v in tuned.items() if k != "bm25"} | {
                         "bm25": {"k1": tuned["bm25"]["k1"], "b": tuned["bm25"]["b"]}}}, f)


# --------------------------------------------------------------------------- main
def run(verbose: bool = True) -> dict:
    log = print if verbose else (lambda *a: None)
    out: dict = {}
    log("[retrieval] fitting models on the training split")
    m = Models(verbose)
    out["aligned_history"] = m.aligned.history
    tuned = tune(m, log)
    out["tuned"] = {k: v for k, v in tuned.items()}
    save_models(m, tuned)

    # ---- E1
    st = setting_e1("test")
    S1 = all_methods(base_scores(m, st), tuned)
    df1, r1 = table(S1, st, with_video=True)
    df1.to_csv(paths.TABLES / "retrieval_E1_event_generated.csv", index=False)
    out["E1"] = df1.to_dict("records")
    log("\nE1 (test, generated index, %d queries)\n" % len(st.queries) + df1.to_string(index=False))
    sig = {}
    bd = tuned["best_dense"]
    for a, b in (("aligned", bd), ("rrf(bm25+aligned)", "bm25"), ("rrf(bm25+aligned)", "aligned"),
                 (f"rrf(bm25+{bd})", "bm25"), ("aligned", "bm25")):
        sig[f"{label(a)} vs {label(b)}"] = {"delta_MRR": round(100 * float(np.mean(1 / r1[a]) - np.mean(1 / r1[b])), 2),
                                            "p": paired_randomization(r1[a], r1[b])}
    out["E1_significance"] = sig
    log(json.dumps(sig, indent=1))

    # ---- E1 ablations: tokenisation for BM25, index granularity
    abl = []
    for name, an in (("lemmas, stop words removed (default)", m.analyzer),
                     ("lemmas, stop words kept", T.analyzer(m.lemmatizer, remove_stop=False)),
                     ("surface tokens, stop words removed", T.analyzer(None)),
                     ("surface tokens, stop words kept", T.analyzer(None, remove_stop=False))):
        bm = BM25(an, *m.bm25_params).fit(st.docs)
        abl.append({"ablation": "BM25 tokenisation", "variant": name, **summarize(evaluate(bm.score_matrix(st.queries), st))})
    ev = load_events("test")
    st_mode = Setting("E1-test-mode", st.queries, [e.gen_mode for e in ev], st.target)
    bm = BM25(m.analyzer, *m.bm25_params).fit(st_mode.docs)
    abl.append({"ablation": "Index text", "variant": "single majority caption (BM25)", **summarize(evaluate(bm.score_matrix(st.queries), st_mode))})
    abl.append({"ablation": "Index text", "variant": "all unique window captions (BM25, default)", **summarize(r1["bm25"])})
    m2 = m.aligned.history
    abl.append({"ablation": "Alignment", "variant": "identity maps (no training) = concat features",
                **summarize(evaluate((lambda e: e.encode(st.queries) @ e.encode(st.docs).T)(m.aligned.base), st))})
    abl.append({"ablation": "Alignment", "variant": f"trained ({len(m2) - 1} epochs)", **summarize(r1["aligned"])})
    dfa = pd.DataFrame(abl)
    dfa.to_csv(paths.TABLES / "retrieval_ablations.csv", index=False)
    out["ablations"] = dfa.to_dict("records")
    log("\nAblations\n" + dfa.to_string(index=False))

    # ---- E4 filters on E1
    rows = []
    for k in ("bm25", bd, "aligned", "rrf(bm25+aligned)"):
        for fname, mask in [("none", None)] + list(st.valid.items()):
            rows.append({"method": label(k), "filter": fname, **summarize(evaluate(S1[k], st, mask))})
    cand = {f: float(np.mean(mk.sum(1))) for f, mk in st.valid.items()}
    df4 = pd.DataFrame(rows)
    df4.to_csv(paths.TABLES / "retrieval_E4_filters.csv", index=False)
    out["E4"] = {"rows": df4.to_dict("records"), "mean_candidates": cand | {"none": len(st.docs)}}
    log("\nE4 filters (synthetic metadata)\n" + df4.to_string(index=False) + f"\nmean candidates: {cand}")
    del S1

    # ---- E2 human vs generated over the same windows
    e2rows, e2ranks = [], {}
    for kind in ("human", "generated"):
        st2 = setting_e2("test", kind)
        S2 = all_methods(base_scores(m, st2), tuned)
        df2, rk = table(S2, st2)
        df2.insert(0, "index", kind)
        e2rows.append(df2)
        e2ranks[kind] = rk
        log(f"\nE2 test, {kind} index ({len(st2.queries)} queries, {len(st2.docs)} videos)\n" + df2.to_string(index=False))
    df2 = pd.concat(e2rows)
    df2.to_csv(paths.TABLES / "retrieval_E2_video_human_vs_generated.csv", index=False)
    out["E2"] = df2.to_dict("records")
    out["E2_gap_p"] = {k: paired_randomization(e2ranks["human"][k], e2ranks["generated"][k])
                       for k in e2ranks["human"] if k in e2ranks["generated"]}

    # ---- E3 UCA-100
    e3 = []
    for split in ("val", "test"):
        for kind in ("human", "generated"):
            st3 = setting_e3(kind, split)
            S3 = all_methods(base_scores(m, st3), tuned)
            df3, _ = table(S3, st3, ci=(split == "test"))
            df3.insert(0, "index", kind)
            df3.insert(0, "queries", split)
            e3.append(df3)
    df3 = pd.concat(e3)
    df3.to_csv(paths.TABLES / "retrieval_E3_uca100.csv", index=False)
    out["E3"] = df3.to_dict("records")
    log("\nE3 UCA-100\n" + df3.to_string(index=False))

    _figures(out, tuned)
    with open(paths.JSON_OUT / "retrieval.json", "w") as f:
        json.dump(out, f, indent=2, default=float)
    return out


def _figures(out, tuned):
    plt = viz.plt
    # E1 bars
    df = pd.DataFrame(out["E1"])
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    y = np.arange(len(df))
    ax.barh(y - 0.2, df["R@10"], 0.38, color=viz.SERIES[0], label="R@10")
    ax.barh(y + 0.2, df["MRR"], 0.38, color=viz.SERIES[1], label="MRR")
    ax.set_yticks(y, df["method"])
    ax.invert_yaxis()
    ax.set_xlabel("%")
    ax.set_title("E1: human query to generated-caption index (UCA test, 4,331 records)")
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    viz.save(fig, paths.FIGURES / "retrieval_E1.png")
    # E2 human vs generated
    df = pd.DataFrame(out["E2"])
    meth = [m_ for m_ in df[df["index"] == "human"]["method"] if m_ in set(df[df["index"] == "generated"]["method"])]
    h = [float(df[(df["index"] == "human") & (df["method"] == m_)]["MRR"].iloc[0]) for m_ in meth]
    g = [float(df[(df["index"] == "generated") & (df["method"] == m_)]["MRR"].iloc[0]) for m_ in meth]
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    y = np.arange(len(meth))
    ax.barh(y - 0.2, h, 0.38, color=viz.HUMAN, label="Human-caption index")
    ax.barh(y + 0.2, g, 0.38, color=viz.GENERATED, label="SwinBERT-caption index")
    ax.set_yticks(y, meth)
    ax.invert_yaxis()
    ax.set_xlabel("MRR (%)")
    ax.set_title("E2: same queries, same time windows, two indexes")
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    viz.save(fig, paths.FIGURES / "retrieval_E2.png")


if __name__ == "__main__":
    run()
