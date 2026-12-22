"""Retrieval with the captions of our trained SwinBERT (E1 and E2 of benchmark.py,
same queries and targets, only the index text changes).

    python scripts/retrieval_own_captions.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from survnlp import paths  # noqa: E402
from survnlp.data import load_events  # noqa: E402
from survnlp.retrieval import benchmark as B  # noqa: E402
from survnlp.retrieval.metrics import bootstrap_ci, paired_randomization, summarize  # noqa: E402

OWN = ROOT / "results" / "own_captions"
VARIANTS = {"ours_greedy": "test_greedy.json", "ours_g_nr3": "test_g_nr3.json", "ours_b3_nr3": "test_b3_nr3.json"}


def own(name):
    d = json.load(open(OWN / VARIANTS[name], encoding="utf-8-sig"))
    return d["predictions"]


def e2_docs(kind, caps=None):
    st = B.setting_e2("test", "human")          # same queries/targets for every index text
    ev = load_events("test")
    by_v = {}
    for e in ev:
        by_v.setdefault(e.video, []).append(e)
    docs, sents = [], []
    for v, es in by_v.items():
        if len(es) < 2:
            continue
        odd = [e for e in es if e.idx % 2 == 1]
        if kind == "human":
            ss = [e.text for e in odd]
        elif kind == "released_window":
            ss = list(dict.fromkeys(c for e in odd for c in e.gen_window))
        elif kind == "released_mode":
            ss = [e.gen_mode for e in odd]
        else:
            ss = [caps[e.event_id] for e in odd]
        docs.append(" . ".join(ss))
        sents.append(ss)
    return B.Setting(f"E2-{kind}", st.queries, docs, st.target, doc_sents=sents,
                     kind="human" if kind == "human" else "generated")


def main():
    tuned = json.load(open(paths.JSON_OUT / "retrieval.json"))["tuned"]
    m = B.Models(verbose=True)
    m.bm25_params = (tuned["bm25"]["k1"], tuned["bm25"]["b"])
    bd = tuned["best_dense"]
    keep = ["bm25", bd, "aligned", f"rrf(bm25+{bd})", "rrf(bm25+aligned)"]
    rows, ranks = [], {}
    ev = load_events("test")
    st1 = B.setting_e1("test")
    e1_texts = {"released_window": [e.gen_doc for e in ev], "released_mode": [e.gen_mode for e in ev]}
    for k in VARIANTS:
        caps = own(k)
        e1_texts[k] = [caps[e.event_id] for e in ev]
    for name, docs in e1_texts.items():
        st = B.Setting(f"E1-{name}", st1.queries, docs, st1.target, kind="generated")
        S = B.all_methods(B.base_scores(m, st), tuned)
        for k in keep:
            r = B.evaluate(S[k], st)
            ranks[("E1", name, k)] = r
            lo, hi = bootstrap_ci(r)
            rows.append({"experiment": "E1 event (4,331 queries)", "index": name, "method": B.label(k),
                         **summarize(r), "MRR 95% CI": f"[{lo}, {hi}]"})
        print("E1", name, "done")
    for name in ["human", "released_window", "released_mode"] + list(VARIANTS):
        st = e2_docs(name, own(name) if name in VARIANTS else None)
        S = B.all_methods(B.base_scores(m, st, include_aligned=True), tuned)
        for k in keep:
            r = B.evaluate(S[k], st)
            ranks[("E2", name, k)] = r
            lo, hi = bootstrap_ci(r)
            rows.append({"experiment": f"E2 video ({len(st.queries)} queries, {len(st.docs)} videos)", "index": name,
                         "method": B.label(k), **summarize(r), "MRR 95% CI": f"[{lo}, {hi}]"})
        print("E2", name, "done")
    df = pd.DataFrame(rows)
    df.to_csv(paths.TABLES / "retrieval_own_captions.csv", index=False)
    sig = {}
    for ex in ("E1", "E2"):
        for k in ("bm25", "rrf(bm25+aligned)"):
            for a, b in (("ours_b3_nr3", "released_window"), ("ours_b3_nr3", "released_mode"), ("ours_b3_nr3", "ours_greedy")):
                ra, rb = ranks[(ex, a, k)], ranks[(ex, b, k)]
                sig[f"{ex} {B.label(k)}: {a} vs {b}"] = {
                    "delta_MRR": round(100 * float(np.mean(1 / ra) - np.mean(1 / rb)), 2), "p": paired_randomization(ra, rb)}
    json.dump({"rows": rows, "significance": sig}, open(paths.JSON_OUT / "retrieval_own_captions.json", "w"),
              indent=1, default=float)
    pd.set_option("display.width", 200)
    print(df[["experiment", "index", "method", "MRR", "R@1", "R@5", "R@10"]].to_string(index=False))
    print(json.dumps(sig, indent=1))


if __name__ == "__main__":
    main()
