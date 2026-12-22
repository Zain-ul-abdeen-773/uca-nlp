"""Text processing shared by the analysis and retrieval code.

spaCy (en_core_web_sm) gives tokens, lemmas and universal POS tags. Parsed
corpora are cached to data/processed so the expensive pass runs once.
Retrieval uses a fast lemmatising tokenizer: a surface->lemma table learned from
the parsed corpus, with a spaCy fallback for words never seen before.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Sequence

from . import paths

TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")

# A compact English stop list (function words only). Content words such as
# colours, "man", "car" are kept because they carry retrieval signal here.
STOPWORDS = frozenset("""
a an the and or but if then than so as of at by for with from into onto to in on
out up down over under again further once here there when where why how all any
both each few more most other some such no nor not only own same too very can
will just should now is are was were be been being have has had having do does
did doing it its it's itself they them their theirs themselves he him his she her
hers we us our you your i me my this that these those which who whom what while
until about against between through during before after above below off also
""".split())

COLOUR_TERMS = frozenset("""
black white red blue green yellow gray grey brown orange pink purple silver gold
golden dark light beige khaki navy colored coloured
""".split())

PERSON_TERMS = {
    "male": {"man", "men", "boy", "boys", "he", "him", "his", "gentleman", "husband", "father", "guy", "guys"},
    "female": {"woman", "women", "girl", "girls", "she", "her", "hers", "lady", "ladies", "wife", "mother"},
    "neutral": {"person", "people", "persons", "child", "children", "kid", "kids", "someone", "individual", "pedestrian", "pedestrians", "passer"},
}

# Event vocabulary characteristic of the UCF-Crime anomaly classes (lemmas).
ANOMALY_TERMS = (
    "explode", "explosion", "fire", "smoke", "burn", "flame", "gun", "shoot", "shot",
    "pistol", "knife", "collide", "collision", "crash", "hit", "knock", "fall",
    "fight", "punch", "kick", "beat", "slap", "steal", "rob", "grab", "snatch",
    "break", "smash", "police", "arrest", "handcuff", "chase", "blood",
)


@lru_cache(maxsize=1)
def nlp():
    import spacy
    return spacy.load("en_core_web_sm", disable=["ner", "parser"])


def simple_tokens(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def parse(texts: Sequence[str], batch_size: int = 512) -> list[dict]:
    """[{tokens, lemmas, pos}] per text (punctuation and spaces removed)."""
    out = []
    for doc in nlp().pipe(texts, batch_size=batch_size):
        toks, lem, pos = [], [], []
        for t in doc:
            if t.is_punct or t.is_space:
                continue
            toks.append(t.text.lower())
            lem.append(t.lemma_.lower())
            pos.append(t.pos_)
        out.append({"tokens": toks, "lemmas": lem, "pos": pos})
    return out


def parse_cached(name: str, texts: Sequence[str]) -> list[dict]:
    """Parse once and cache as jsonl under data/processed/spacy_<name>.jsonl."""
    fn: Path = paths.PROCESSED / f"spacy_{name}.jsonl"
    if fn.exists():
        rows = [json.loads(l) for l in fn.read_text(encoding="utf-8").splitlines()]
        if len(rows) == len(texts) and all(r.get("text") == t for r, t in zip(rows[:50], texts[:50])):
            return rows
    rows = parse(texts)
    with open(fn, "w", encoding="utf-8") as f:
        for t, r in zip(texts, rows):
            r["text"] = t
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return rows


class Lemmatizer:
    """Fast lowercase surface -> lemma map with a spaCy fallback."""

    def __init__(self, table: dict[str, str] | None = None):
        self.table = dict(table or {})

    @classmethod
    def from_parsed(cls, rows: Iterable[dict]) -> "Lemmatizer":
        from collections import Counter, defaultdict
        c: dict[str, Counter] = defaultdict(Counter)
        for r in rows:
            for t, l in zip(r["tokens"], r["lemmas"]):
                c[t][l] += 1
        return cls({t: cnt.most_common(1)[0][0] for t, cnt in c.items()})

    def __call__(self, text: str) -> list[str]:
        toks = simple_tokens(text)
        missing = [t for t in toks if t not in self.table]
        if missing:
            try:
                for t, r in zip(missing, parse(missing)):
                    self.table[t] = r["lemmas"][0] if r["lemmas"] else t
            except (OSError, ImportError):  # spaCy model not installed: keep surface forms
                pass
        return [self.table.get(t, t) for t in toks]

    def save(self, fn: Path) -> None:
        fn.write_text(json.dumps(self.table), encoding="utf-8")

    @classmethod
    def load(cls, fn: Path) -> "Lemmatizer":
        return cls(json.loads(fn.read_text(encoding="utf-8")))


class Analyzer:
    """Picklable text -> index terms callable used by BM25 / TF-IDF."""

    def __init__(self, lemmatizer: Lemmatizer | None, remove_stop: bool = True):
        self.lemmatizer, self.remove_stop = lemmatizer, remove_stop

    def __call__(self, text: str) -> list[str]:
        toks = self.lemmatizer(text) if self.lemmatizer else simple_tokens(text)
        return [t for t in toks if not (self.remove_stop and t in STOPWORDS)]


def analyzer(lemmatizer: Lemmatizer | None, remove_stop: bool = True) -> Analyzer:
    return Analyzer(lemmatizer, remove_stop)


@lru_cache(maxsize=1)
def default_lemmatizer() -> Lemmatizer:
    fn = paths.PROCESSED / "lemma_table.json"
    if fn.exists():
        return Lemmatizer.load(fn)
    from .data import load_events
    texts = []
    for s in ("train", "val", "test"):
        ev = load_events(s)
        texts += [e.text for e in ev] + list({c for e in ev for c in e.gen_window})
    lem = Lemmatizer.from_parsed(parse(sorted(set(texts))))
    lem.save(fn)
    return lem
