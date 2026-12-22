"""Step 5: where retrieval fails (E2 test, human vs generated index).

Breaks per-query reciprocal ranks down by
  * event type: Normal vs anomalous classes, and per class;
  * whether the query uses rare anomaly vocabulary (text.ANOMALY_TERMS);
  * query length (tertiles);
and lists the worst failures of the aligned+BM25 hybrid on the generated index
with the captions it was matched against. Uses the fitted models saved by the
retrieval benchmark (data/processed/retrieval_models.pkl).
"""
from __future__ import annotations

import json
import pickle

import numpy as np
import pandas as pd

from .. import paths
from .. import text as T
from .benchmark import MODEL_FILE, setting_e2
from .bm25 import BM25
from .fusion import rrf
from .metrics import ranks_from_scores


def _scores(m, st, kind):
    bm = BM25(m["analyzer"], *m["bm25_params"]).fit(st.docs)
    Sb = bm.score_matrix(st.queries)
    al = m["aligned"]
    Q = al.encode_queries(st.queries)
    D = []
    enc = al.encode_docs if kind == "generated" else al.encode_queries
    for ss in st.doc_sents:
        v = enc(ss).mean(0)
        D.append(v / (np.linalg.norm(v) + 1e-12))
    Sd = Q @ np.vstack(D).T
    p = m["tuned"]["rrf_aligned"]
    return {"BM25": Sb, "Hybrid": rrf([Sb, Sd], p["k"], [1.0, p["w_dense"]])}


def run(verbose=True) -> dict:
    with open(MODEL_FILE, "rb") as f:
        m = pickle.load(f)
    lem = T.default_lemmatizer()
    out, frames = {}, []
    for kind in ("human", "generated"):
        st = setting_e2("test", kind)
        for meth, S in _scores(m, st, kind).items():
            r = ranks_from_scores(S, st.target)
            frames.append(pd.DataFrame({
                "index": kind, "method": meth, "rr": 1.0 / r, "hit10": r <= 10,
                "cls": [e.crime_class for e in st.q_events],
                "anomalous": [e.crime_class != "Normal" for e in st.q_events],
                "anomaly_term": [bool(set(lem(e.text)) & set(T.ANOMALY_TERMS)) for e in st.q_events],
                "words": [len(e.text.split()) for e in st.q_events],
            }))
            if kind == "generated" and meth == "Hybrid":
                worst = np.argsort(-r)[:5]
                out["worst_generated_hybrid"] = [{
                    "query": st.queries[i], "rank": int(r[i]), "class": st.q_events[i].crime_class,
                    "target_captions": st.doc_sents[st.target[i]][:4],
                    "top1_captions": st.doc_sents[int(np.argmax(S[i]))][:4]} for i in worst]
    df = pd.concat(frames)
    df["length"] = pd.qcut(df["words"], 3, labels=["short", "medium", "long"])
    agg = lambda g: pd.Series({"queries": len(g), "MRR": round(100 * g["rr"].mean(), 2), "R@10": round(100 * g["hit10"].mean(), 1)})
    tabs = {}
    for by in ("anomalous", "anomaly_term", "length", "cls"):
        t = df.groupby(["index", "method", by], observed=True).apply(agg, include_groups=False).reset_index()
        tabs[by] = t
        t.to_csv(paths.TABLES / f"error_by_{by}.csv", index=False)
    out["tables"] = {k: v.to_dict("records") for k, v in tabs.items()}
    with open(paths.JSON_OUT / "error_analysis.json", "w") as f:
        json.dump(out, f, indent=2, default=str)
    if verbose:
        for k in ("anomalous", "anomaly_term", "length"):
            print(tabs[k].to_string(index=False))
        print(json.dumps(out["worst_generated_hybrid"][:3], indent=1))
    return out


if __name__ == "__main__":
    run()
