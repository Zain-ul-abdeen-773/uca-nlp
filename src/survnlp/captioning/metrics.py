"""Captioning metrics.

* `coco_scores` wraps the official COCO caption evaluation code
  (pycocoevalcap: PTB tokenizer, BLEU-1..4, METEOR 1.5, ROUGE-L, CIDEr-D),
  the same toolkit used by SwinBERT and the UCA paper. Scores are reported
  x100 as in the paper.
* `FastCider` is a vectorised CIDEr (tf-idf n-gram cosine with Gaussian length
  penalty, df fixed from a reference corpus). It is only used to *select*
  captions (consensus baselines, oracle upper bound); every reported number
  comes from `coco_scores`.
"""
from __future__ import annotations

import contextlib
import io
import os
import sys
from typing import Mapping, Sequence

import numpy as np


@contextlib.contextmanager
def _quiet():
    """Silence the Java tools' stderr chatter."""
    devnull = os.open(os.devnull, os.O_WRONLY)
    old = os.dup(2)
    os.dup2(devnull, 2)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            yield
    finally:
        os.dup2(old, 2)
        os.close(devnull)
        os.close(old)


def coco_scores(refs: Mapping[str, Sequence[str]], hyps: Mapping[str, str],
                per_item: bool = False, meteor: bool = True):
    """refs: id -> list of reference sentences; hyps: id -> generated sentence."""
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.rouge.rouge import Rouge
    from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer
    ids = [k for k in hyps if k in refs]
    gts = {k: [{"caption": r} for r in refs[k]] for k in ids}
    res = {k: [{"caption": hyps[k] if hyps[k].strip() else "empty"}] for k in ids}
    with _quiet():
        tok = PTBTokenizer()
        g, r = tok.tokenize(gts), tok.tokenize(res)
        out, items = {}, {}
        b, _ = Bleu(4).compute_score(g, r, verbose=0)
        for i in range(4):
            out[f"BLEU-{i + 1}"] = 100 * b[i]
        if meteor:
            from pycocoevalcap.meteor.meteor import Meteor
            m = Meteor()
            out["METEOR"] = 100 * m.compute_score(g, r)[0]
            del m
        out["ROUGE-L"] = 100 * Rouge().compute_score(g, r)[0]
        c, cs = Cider().compute_score(g, r)
        out["CIDEr"] = 100 * c
        items["CIDEr"] = dict(zip(sorted(g.keys()), (100 * np.asarray(cs)).tolist())) if per_item else None
    out = {k: round(v, 2) for k, v in out.items()}
    return (out, items) if per_item else out


class FastCider:
    """Vectorised CIDEr (no clipping) for ranking candidates against references."""

    def __init__(self, ref_corpus: Sequence[str], n: int = 4, sigma: float = 6.0):
        from sklearn.feature_extraction.text import CountVectorizer
        from ..text import simple_tokens
        self.n, self.sigma = n, sigma
        self.vecs = []
        for k in range(1, n + 1):
            cv = CountVectorizer(tokenizer=simple_tokens, lowercase=False, ngram_range=(k, k),
                                 token_pattern=None).fit(ref_corpus)
            df = np.asarray((cv.transform(ref_corpus) > 0).sum(axis=0)).ravel()
            idf = np.log(len(ref_corpus) / np.maximum(df, 1.0))
            self.vecs.append((cv, idf))
        self._tok = simple_tokens

    def _embed(self, texts):
        from scipy.sparse import diags
        from sklearn.preprocessing import normalize
        mats = []
        for cv, idf in self.vecs:
            X = cv.transform(texts).astype(np.float64)
            X = normalize(X @ diags(idf))
            mats.append(X)
        lens = np.array([len(self._tok(t)) for t in texts], dtype=float)
        return mats, lens

    def matrix(self, cands: Sequence[str], refs: Sequence[str]) -> np.ndarray:
        """CIDEr-like similarity, shape (len(cands), len(refs)), x10 scale."""
        cm, cl = self._embed(cands)
        rm, rl = self._embed(refs)
        sim = sum((a @ b.T).toarray() for a, b in zip(cm, rm)) / self.n
        pen = np.exp(-((cl[:, None] - rl[None, :]) ** 2) / (2 * self.sigma ** 2))
        return 10.0 * sim * pen
