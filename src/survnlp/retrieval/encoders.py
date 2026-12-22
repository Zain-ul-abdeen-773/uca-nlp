"""Sentence encoders for dense retrieval and embedding analysis.

All encoders are fitted on the *training split only* (human sentences plus the
generated captions of training events) so nothing from val/test leaks into the
IDF weights, word frequencies or learned vectors.

* TfidfEncoder  - sparse TF-IDF (lemmatised, stop words removed), cosine.
* LSAEncoder    - TF-IDF + truncated SVD (latent semantic analysis).
* SIFEncoder    - smooth inverse frequency weighted average of word vectors
                  with first principal component removed (Arora et al., 2017).
                  Word vectors: general-domain GloVe-style vectors shipped with
                  spaCy en_core_web_lg, or a domain Word2Vec trained on UCA.
* SBERTEncoder  - optional sentence-transformers model (needs Hugging Face
                  access; not available in the environment used for the report).
"""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
from typing import Callable, Sequence

import numpy as np

from .. import text as T


def l2n(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return x / n


class Encoder:
    name = "encoder"

    def fit(self, texts: Sequence[str]) -> "Encoder":
        return self

    def encode(self, texts: Sequence[str]) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError


class TfidfEncoder(Encoder):
    name = "tfidf"

    def __init__(self, analyzer: Callable | None = None):
        self.analyzer = analyzer or T.analyzer(T.default_lemmatizer())

    def fit(self, texts):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(analyzer=self.analyzer, sublinear_tf=True, min_df=1, ngram_range=(1, 1))
        self.vec.fit(texts)
        return self

    def encode(self, texts):
        from sklearn.preprocessing import normalize
        return normalize(self.vec.transform(texts))  # sparse, L2-normalised


class LSAEncoder(TfidfEncoder):
    name = "lsa"

    def __init__(self, dim: int = 300, analyzer: Callable | None = None, seed: int = 0):
        super().__init__(analyzer)
        self.dim, self.seed = dim, seed

    def fit(self, texts):
        from sklearn.decomposition import TruncatedSVD
        super().fit(texts)
        X = super().encode(texts)
        self.svd = TruncatedSVD(n_components=min(self.dim, X.shape[1] - 1), random_state=self.seed).fit(X)
        return self

    def encode(self, texts):
        return l2n(self.svd.transform(super().encode(texts)))


@lru_cache(maxsize=1)
def spacy_vectors():
    import spacy
    return spacy.load("en_core_web_lg", exclude=["tagger", "parser", "ner", "lemmatizer", "attribute_ruler", "senter", "tok2vec"]).vocab


class SIFEncoder(Encoder):
    """Weighted bag of word vectors: w(t) = a / (a + p(t)), minus the first
    principal component estimated on the fitting corpus."""

    def __init__(self, source: str = "glove", a: float = 1e-3, remove_pc: bool = True,
                 w2v_kwargs: dict | None = None, seed: int = 0):
        self.source, self.a, self.remove_pc, self.seed = source, a, remove_pc, seed
        self.w2v_kwargs = w2v_kwargs or {}
        self.name = f"sif-{source}"

    def _build_vectors(self, token_lists, vocab):
        """word -> vector table restricted to the fitting vocabulary, so the
        fitted encoder is self-contained (no spaCy model needed at serve time)."""
        if self.source == "glove":
            sv = spacy_vectors()
            self.vectors = {w: sv.get_vector(w).astype(np.float32) for w in vocab if sv.has_vector(w)}
            self.dim = sv.vectors.shape[1]
        elif self.source == "w2v":
            from gensim.models import Word2Vec
            kw = dict(vector_size=200, window=5, min_count=2, sg=1, negative=10, epochs=30,
                      workers=1, seed=self.seed)
            kw.update(self.w2v_kwargs)
            wv = Word2Vec(sentences=token_lists, **kw).wv
            self.vectors = {w: wv[w].astype(np.float32) for w in wv.key_to_index}
            self.dim = wv.vector_size
        else:
            raise ValueError(self.source)

    def look(self, w):
        v = self.vectors.get(w)
        if v is None and self.source == "glove" and getattr(self, "allow_spacy_fallback", True):
            try:
                sv = spacy_vectors()
                if sv.has_vector(w):
                    v = self.vectors[w] = sv.get_vector(w).astype(np.float32)
            except (OSError, ImportError):
                self.allow_spacy_fallback = False
        return v

    def fit(self, texts):
        toks = [T.simple_tokens(t) for t in texts]
        cnt = Counter(w for ts in toks for w in ts)
        total = sum(cnt.values())
        self.p = {w: c / total for w, c in cnt.items()}
        self.min_p = 1.0 / total
        self._build_vectors(toks, set(cnt) | set(getattr(self, "extra_vocab", ())))
        self.pc = None
        if self.remove_pc:
            X = self._raw([" ".join(t) for t in toks])
            X = X[np.linalg.norm(X, axis=1) > 0]
            from sklearn.decomposition import TruncatedSVD
            svd = TruncatedSVD(n_components=1, n_iter=7, random_state=self.seed).fit(X)
            self.pc = svd.components_[0]
        return self

    def _raw(self, texts):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            acc, wsum = np.zeros(self.dim, dtype=np.float32), 0.0
            for w in T.simple_tokens(t):
                v = self.look(w)
                if v is None:
                    continue
                wt = self.a / (self.a + self.p.get(w, self.min_p))
                acc += wt * v
                wsum += wt
            if wsum > 0:
                out[i] = acc / wsum
        return out

    def encode(self, texts):
        X = self._raw(texts)
        if self.pc is not None:
            X = X - np.outer(X @ self.pc, self.pc)
        return l2n(X)


class SBERTEncoder(Encoder):
    def __init__(self, model: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model
        self.name = "sbert-" + model.split("/")[-1]

    def fit(self, texts):
        from sentence_transformers import SentenceTransformer  # optional dependency
        self.m = SentenceTransformer(self.model_name)
        return self

    def encode(self, texts):
        return np.asarray(self.m.encode(list(texts), batch_size=64, normalize_embeddings=True,
                                        show_progress_bar=False))


class ConcatEncoder(Encoder):
    """Concatenation of several L2-normalised encoders (input to alignment)."""

    def __init__(self, encoders: Sequence[Encoder]):
        self.encs = list(encoders)
        self.name = "+".join(e.name for e in self.encs)

    def fit(self, texts):
        for e in self.encs:
            e.fit(texts)
        return self

    def encode(self, texts):
        parts = []
        for e in self.encs:
            X = e.encode(texts)
            parts.append(X.toarray() if hasattr(X, "toarray") else X)
        return l2n(np.hstack(parts) / np.sqrt(len(parts)))


def make_encoder(name: str) -> Encoder:
    return {
        "tfidf": lambda: TfidfEncoder(),
        "lsa": lambda: LSAEncoder(),
        "sif-glove": lambda: SIFEncoder("glove"),
        "sif-w2v": lambda: SIFEncoder("w2v"),
        "sbert": lambda: SBERTEncoder(),
    }[name]()
