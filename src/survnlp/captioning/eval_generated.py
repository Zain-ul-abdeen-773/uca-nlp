"""Step 2 (part A): event-level evaluation of the SwinBERT captions released
with UCA, against blind language-prior baselines and a retrieval-based
rewriting method.

Protocol
  * Test split, one human reference per event (as in UCA).
  * The released captions are snippet level (one per 16 frames). An event's
    generated caption is aggregated from the snippets inside its window
    (mode / middle / first). This is NOT the paper's event-clip protocol, so
    the numbers are not expected to equal the paper's table; they are a
    measurement of the released model outputs.
  * Every reported score uses the official COCO caption toolkit.

Systems
  SwinBERT-mode / -middle / -first : released outputs, aggregated
  Oracle snippet (upper bound)     : best snippet per event by CIDEr vs its own reference
  Constant consensus (blind)       : one train sentence for every event
  Class consensus (blind, oracle class label)
  kNN rewrite (ours)               : nearest training events by generated-caption
                                     similarity, then consensus reranking of their
                                     human sentences (Devlin et al., 2015). k tuned on val.
"""
from __future__ import annotations

import json
from collections import defaultdict

import numpy as np
import pandas as pd

from .. import paths
from ..data import load_events
from .metrics import FastCider, coco_scores

PAPER_REPORTED = {  # values quoted in the project proposal from the UCA paper (event-clip protocol)
    "SwinBERT (paper)": {"CIDEr": 25.29},
    "CoCap (paper)": {"CIDEr": 21.24},
}


def consensus_pick(cands: list[str], scorer: FastCider) -> str:
    if len(cands) == 1:
        return cands[0]
    M = scorer.matrix(cands, cands)
    np.fill_diagonal(M, 0.0)
    return cands[int(M.sum(1).argmax())]


class KNNRewriter:
    """Map a generated caption to human-style text via nearest training events."""

    def __init__(self, train_events, scorer: FastCider, k: int = 25):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from ..text import simple_tokens
        self.k, self.scorer = k, scorer
        self.train_human = [e.text for e in train_events]
        self.vec = TfidfVectorizer(tokenizer=simple_tokens, lowercase=False, token_pattern=None,
                                   ngram_range=(1, 2), sublinear_tf=True)
        self.X = self.vec.fit_transform([e.gen_doc for e in train_events])

    def __call__(self, gen_docs: list[str], k: int | None = None) -> list[str]:
        k = k or self.k
        Q = self.vec.transform(gen_docs)
        S = (Q @ self.X.T).toarray()
        out = []
        for row in S:
            nn = np.argpartition(-row, k)[:k]
            out.append(consensus_pick([self.train_human[i] for i in nn], self.scorer))
        return out


def run(verbose: bool = True) -> dict:
    tr, va, te = load_events("train"), load_events("val"), load_events("test")
    refs = {e.event_id: [e.text] for e in te}
    scorer = FastCider([e.text for e in tr])
    rng = np.random.default_rng(0)
    systems: dict[str, dict[str, str]] = {}

    systems["SwinBERT snippets: mode"] = {e.event_id: e.gen_mode for e in te}
    systems["SwinBERT snippets: middle"] = {e.event_id: e.gen_window[len(e.gen_window) // 2] for e in te}
    systems["SwinBERT snippets: first"] = {e.event_id: e.gen_window[0] for e in te}

    oracle = {}
    for e in te:
        cands = list(dict.fromkeys(e.gen_window))
        oracle[e.event_id] = cands[int(scorer.matrix(cands, [e.text])[:, 0].argmax())]
    systems["Oracle best snippet (upper bound)"] = oracle

    pool = [tr[i].text for i in rng.choice(len(tr), 3000, replace=False)]
    const = consensus_pick(pool, scorer)
    systems["Constant consensus (blind)"] = {e.event_id: const for e in te}

    by_cls = defaultdict(list)
    for e in tr:
        by_cls[e.crime_class].append(e.text)
    cls_pick = {}
    for c, texts in by_cls.items():
        sample = texts if len(texts) <= 2500 else [texts[i] for i in rng.choice(len(texts), 2500, replace=False)]
        cls_pick[c] = consensus_pick(sample, scorer)
    systems["Class consensus (blind, oracle class)"] = {e.event_id: cls_pick[e.crime_class] for e in te}

    # kNN rewrite: tune k on validation (CIDEr, no METEOR for speed)
    knn = KNNRewriter(tr, scorer)
    va_sub = [va[i] for i in rng.choice(len(va), 1200, replace=False)]
    tuning = {}
    for k in (25, 50, 100, 200, 400, 800):
        hyp = dict(zip([e.event_id for e in va_sub], knn([e.gen_doc for e in va_sub], k)))
        tuning[k] = coco_scores({e.event_id: [e.text] for e in va_sub}, hyp, meteor=False)["CIDEr"]
    best_k = max(tuning, key=tuning.get)
    systems[f"kNN rewrite of SwinBERT (ours, k={best_k})"] = dict(zip([e.event_id for e in te], knn([e.gen_doc for e in te], best_k)))

    rows, per_item = [], {}
    for name, hyp in systems.items():
        sc, items = coco_scores(refs, hyp, per_item=True)
        per_item[name] = items["CIDEr"]
        rows.append({"system": name, **{k_: float(v_) for k_, v_ in sc.items()}})
        if verbose:
            print(f"{name:45s}", sc)
    df = pd.DataFrame(rows)
    df.to_csv(paths.TABLES / "captioning_test.csv", index=False)

    # per-class CIDEr
    cls_of = {e.event_id: e.crime_class for e in te}
    pc = []
    for name in ("SwinBERT snippets: mode", f"kNN rewrite of SwinBERT (ours, k={best_k})", "Class consensus (blind, oracle class)"):
        d = defaultdict(list)
        for k_, v in per_item[name].items():
            d[cls_of[k_]].append(v)
        pc.append({"system": name, **{c: round(float(np.mean(v)), 1) for c, v in sorted(d.items())}})
    pd.DataFrame(pc).to_csv(paths.TABLES / "captioning_per_class_cider.csv", index=False)

    # Normal vs anomalous subsets
    sub = []
    for name in ("SwinBERT snippets: mode", f"kNN rewrite of SwinBERT (ours, k={best_k})"):
        for label, keep in (("Normal", lambda c: c == "Normal"), ("Anomalous classes", lambda c: c != "Normal")):
            ids = [e.event_id for e in te if keep(e.crime_class)]
            sc = coco_scores({i: refs[i] for i in ids}, {i: systems[name][i] for i in ids}, meteor=False)
            sub.append({"system": name, "subset": label, "events": len(ids), **sc})
    pd.DataFrame(sub).to_csv(paths.TABLES / "captioning_subsets.csv", index=False)

    examples = []
    for e in [te[i] for i in rng.choice(len(te), 8, replace=False)]:
        examples.append({"event_id": e.event_id, "class": e.crime_class, "reference": e.text,
                         "swinbert_mode": systems["SwinBERT snippets: mode"][e.event_id],
                         "knn_rewrite": systems[f"kNN rewrite of SwinBERT (ours, k={best_k})"][e.event_id]})
    out = {"test_events": len(te), "results": rows, "paper_reported": PAPER_REPORTED,
           "constant_caption": const, "class_captions": cls_pick, "knn_val_tuning_cider": tuning,
           "knn_best_k": best_k, "per_class_cider": pc, "subsets": sub, "examples": examples}
    with open(paths.JSON_OUT / "captioning.json", "w") as f:
        json.dump(out, f, indent=2)
    return out


if __name__ == "__main__":
    run()
