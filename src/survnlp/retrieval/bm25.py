"""Okapi BM25 over a sparse document-term matrix (Robertson & Zaragoza, 2009).

score(q, d) = sum_{t in q} idf(t) * tf(t,d) * (k1 + 1) / (tf(t,d) + k1 * (1 - b + b * |d| / avgdl))
idf(t)      = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))      (non-negative variant, as in Lucene)

Query terms are counted once per occurrence (repeated query terms add up), the
behaviour of rank_bm25 / Lucene with boosts of 1. Verified against rank_bm25 in
tests/test_retrieval.py.
"""
from __future__ import annotations

from collections import Counter
from typing import Callable, Sequence

import numpy as np
from scipy import sparse


class BM25:
    def __init__(self, analyzer: Callable[[str], list[str]], k1: float = 1.2, b: float = 0.75):
        self.analyzer, self.k1, self.b = analyzer, k1, b

    def fit(self, docs: Sequence[str]) -> "BM25":
        toks = [self.analyzer(d) for d in docs]
        vocab: dict[str, int] = {}
        rows, cols, vals = [], [], []
        for i, ts in enumerate(toks):
            for t, c in Counter(ts).items():
                j = vocab.setdefault(t, len(vocab))
                rows.append(i)
                cols.append(j)
                vals.append(c)
        self.vocab = vocab
        self.N = len(docs)
        self.tf = sparse.csc_matrix((vals, (rows, cols)), shape=(self.N, len(vocab)), dtype=np.float32)
        self.dl = np.array([len(t) for t in toks], dtype=np.float32)
        self.avgdl = float(self.dl.mean()) if self.N else 0.0
        df = np.diff(self.tf.indptr)
        self.idf = np.log1p((self.N - df + 0.5) / (df + 0.5)).astype(np.float32)
        self._refresh()
        return self

    def _refresh(self):
        norm = self.k1 * (1 - self.b + self.b * self.dl / max(self.avgdl, 1e-9))
        tf = self.tf.tocoo()
        w = tf.data * (self.k1 + 1) / (tf.data + norm[tf.row])
        self.W = sparse.csc_matrix((w * self.idf[tf.col], (tf.row, tf.col)), shape=self.tf.shape)

    def set_params(self, k1: float, b: float) -> "BM25":
        self.k1, self.b = k1, b
        self._refresh()
        return self

    def query_vector(self, query: str) -> sparse.csr_matrix:
        c = Counter(t for t in self.analyzer(query) if t in self.vocab)
        if not c:
            return sparse.csr_matrix((1, len(self.vocab)), dtype=np.float32)
        cols = [self.vocab[t] for t in c]
        return sparse.csr_matrix((list(c.values()), ([0] * len(c), cols)), shape=(1, len(self.vocab)), dtype=np.float32)

    def scores(self, query: str) -> np.ndarray:
        return np.asarray((self.W @ self.query_vector(query).T).todense()).ravel()

    def score_matrix(self, queries: Sequence[str]) -> np.ndarray:
        """(n_queries, n_docs) dense score matrix."""
        Q = sparse.vstack([self.query_vector(q) for q in queries]).tocsr()
        return np.asarray((Q @ self.W.T).todense())

    def matched_terms(self, query: str, doc_index: int) -> list[str]:
        inv = {j: t for t, j in self.vocab.items()}
        q = self.query_vector(query)
        row = self.tf.getrow(doc_index) if hasattr(self.tf, "getrow") else self.tf[doc_index]
        hit = set(q.indices) & set(sparse.csr_matrix(row).indices)
        return sorted(inv[j] for j in hit)
