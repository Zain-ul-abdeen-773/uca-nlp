"""Step 1: language analysis of the UCA text (and of the released SwinBERT
captions, for contrast).

Outputs (results/):
  tables/corpus_stats.csv, pos_distribution.csv, top_lemmas.csv,
  distinctive_terms.csv, anomaly_terms.csv, gender_terms.csv,
  human_vs_generated.csv
  json/language_analysis.json
  figures/*.png
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from . import paths, viz
from . import text as T
from .data import CRIME_CLASSES, SPLITS, load_events

CONTENT_POS = {"NOUN", "VERB", "ADJ", "ADV", "PROPN"}
POS_SHOWN = ["NOUN", "VERB", "ADP", "DET", "ADJ", "PRON", "ADV", "CCONJ", "AUX", "NUM", "PART", "SCONJ"]
TRUNC_END = {"the", "a", "an", "and", "of", "in", "to", "with", "on", "at", "his", "her", "their", "then", "from", "into"}


def _parsed(split: str, kind: str):
    ev = load_events(split)
    texts = [e.text if kind == "human" else e.gen_mode for e in ev]
    return ev, T.parse_cached(f"{kind}_{split}", texts)


def corpus_stats(rows, ev, train_vocab=None, label=""):
    lens = np.array([len(r["tokens"]) for r in rows])
    toks = [t for r in rows for t in r["tokens"]]
    lem = [t for r in rows for t in r["lemmas"]]
    c = Counter(toks)
    # Types per 10k tokens over a fixed random sample (TTR is size dependent).
    rng = np.random.default_rng(0)
    idx = rng.choice(len(toks), size=min(10_000, len(toks)), replace=False)
    ttr10k = len({toks[i] for i in idx})
    d = {
        "corpus": label, "videos": len({e.video for e in ev}), "sentences": len(rows),
        "hours_annotated": round(sum(e.end - e.start for e in ev) / 3600, 1),
        "tokens": len(toks), "mean_words": round(lens.mean(), 2), "sd_words": round(lens.std(), 2),
        "median_words": float(np.median(lens)), "types": len(c), "lemma_types": len(set(lem)),
        "types_per_10k_tokens": ttr10k, "hapax_pct_of_types": round(100 * sum(1 for v in c.values() if v == 1) / len(c), 1),
    }
    if train_vocab is not None:
        oov_tok = sum(1 for t in toks if t not in train_vocab)
        d["oov_token_rate_pct"] = round(100 * oov_tok / len(toks), 2)
        d["oov_type_rate_pct"] = round(100 * sum(1 for t in c if t not in train_vocab) / len(c), 1)
    return d


def pos_distribution(rows) -> dict:
    c = Counter(p for r in rows for p in r["pos"])
    n = sum(c.values())
    return {p: round(100 * c[p] / n, 2) for p in POS_SHOWN} | {"noun_verb_ratio": round(c["NOUN"] / max(c["VERB"], 1), 2)}


def top_lemmas(rows, pos, k=20):
    c = Counter(l for r in rows for l, p in zip(r["lemmas"], r["pos"]) if p == pos and l not in T.STOPWORDS)
    return c.most_common(k)


def log_odds_dirichlet(counts_by_class: dict[str, Counter], k=10, min_count=5):
    """Weighted log-odds ratio with an informative Dirichlet prior (Monroe,
    Colaresi & Quinn, 2008): each class vs all other classes."""
    total = Counter()
    for c in counts_by_class.values():
        total.update(c)
    a0 = sum(total.values())
    out = {}
    for cls, ci in counts_by_class.items():
        rest = total - ci
        ni, nj = sum(ci.values()), sum(rest.values())
        scores = []
        for w, aw in total.items():
            if ci[w] < min_count:
                continue
            yi, yj = ci[w], rest[w]
            d = math.log((yi + aw) / (ni + a0 - yi - aw)) - math.log((yj + aw) / (nj + a0 - yj - aw))
            var = 1 / (yi + aw) + 1 / (yj + aw)
            scores.append((w, d / math.sqrt(var), yi))
        scores.sort(key=lambda x: -x[1])
        out[cls] = scores[:k]
    return out


def zipf_fit(counts: Counter, lo=10, hi=1000):
    f = np.array(sorted(counts.values(), reverse=True), dtype=float)
    r = np.arange(1, len(f) + 1)
    sl = slice(lo - 1, min(hi, len(f)))
    s, b = np.polyfit(np.log(r[sl]), np.log(f[sl]), 1)
    return -s, f, r


def distinct_n(rows, n):
    grams = [tuple(r["tokens"][i:i + n]) for r in rows for i in range(len(r["tokens"]) - n + 1)]
    return len(set(grams)) / max(len(grams), 1)


def run(verbose: bool = True) -> dict:
    out: dict = {}
    parsed = {s: _parsed(s, "human") for s in SPLITS}
    gen_ev, gen_rows = _parsed("test", "generated")
    train_vocab = {t for r in parsed["train"][1] for t in r["tokens"]}

    # ---------------- corpus statistics
    stats = [corpus_stats(parsed[s][1], parsed[s][0], None if s == "train" else train_vocab, f"UCA {s} (human)") for s in SPLITS]
    allrows = [r for s in SPLITS for r in parsed[s][1]]
    allev = [e for s in SPLITS for e in parsed[s][0]]
    stats.append(corpus_stats(allrows, allev, None, "UCA all (human)"))
    stats.append(corpus_stats(gen_rows, gen_ev, train_vocab, "UCA test (SwinBERT, generated)"))
    df = pd.DataFrame(stats)
    df.to_csv(paths.TABLES / "corpus_stats.csv", index=False)
    out["corpus_stats"] = stats

    # ---------------- POS distribution
    pos = {"UCA all (human)": pos_distribution(allrows),
           "UCA test (human)": pos_distribution(parsed["test"][1]),
           "UCA test (SwinBERT)": pos_distribution(gen_rows)}
    pd.DataFrame(pos).T.to_csv(paths.TABLES / "pos_distribution.csv")
    out["pos"] = pos

    # ---------------- top lemmas
    tops = {p: top_lemmas(allrows, p) for p in ("NOUN", "VERB", "ADJ")}
    pd.DataFrame({p: [f"{w} ({c})" for w, c in v] for p, v in tops.items()}).to_csv(paths.TABLES / "top_lemmas.csv", index=False)
    out["top_lemmas"] = tops

    # ---------------- colours, trigrams
    def has_colour(r):
        return any(t in T.COLOUR_TERMS for t in r["tokens"])
    colour_c = Counter(t for r in allrows for t in r["tokens"] if t in T.COLOUR_TERMS)
    tri = Counter(tuple(r["tokens"][i:i + 3]) for r in allrows for i in range(len(r["tokens"]) - 2))
    out["colour"] = {
        "pct_sentences_with_colour": round(100 * np.mean([has_colour(r) for r in allrows]), 1),
        "pct_generated_with_colour": round(100 * np.mean([has_colour(r) for r in gen_rows]), 1),
        "top_colours": colour_c.most_common(10),
        "top_trigrams": [(" ".join(k), v) for k, v in tri.most_common(12)],
        "man_in_black_count": tri[("man", "in", "black")],
        "pct_sentences_man_in": round(100 * np.mean([" man in " in " " + " ".join(r["tokens"]) + " " for r in allrows]), 1),
    }

    # ---------------- gender terms and the gender-neutral release
    g = Counter()
    for r in allrows:
        for k, vocab in T.PERSON_TERMS.items():
            if any(t in vocab for t in r["tokens"]):
                g[k] += 1
    changed = sum(1 for e in allev if e.text_masked.strip().lower() != e.text.strip().lower())
    out["gender"] = {
        "pct_sentences_male_terms": round(100 * g["male"] / len(allrows), 1),
        "pct_sentences_female_terms": round(100 * g["female"] / len(allrows), 1),
        "pct_sentences_neutral_terms": round(100 * g["neutral"] / len(allrows), 1),
        "male_to_female_ratio": round(g["male"] / max(g["female"], 1), 2),
        "pct_sentences_changed_by_masking": round(100 * changed / len(allev), 1),
    }
    pd.DataFrame([out["gender"]]).to_csv(paths.TABLES / "gender_terms.csv", index=False)

    # ---------------- protected-attribute mentions (relevant to FYP caption policy REQ-CAP-10)
    eth = {"african", "american", "asian", "caucasian", "hispanic", "latino", "latina", "indian", "arab", "arabic", "mexican", "chinese", "negro"}
    eth_rows = [i for i, r in enumerate(allrows) if eth & set(r["tokens"])]
    gen_eth = sum(1 for r in gen_rows if eth & set(r["tokens"]))
    out["protected_attributes"] = {
        "ethnicity_terms": sorted(eth),
        "human_sentences_with_ethnicity_term": len(eth_rows),
        "human_pct": round(100 * len(eth_rows) / len(allrows), 2),
        "generated_test_captions_with_ethnicity_term": gen_eth,
        "examples": [allev[i].text for i in eth_rows[:3]],
    }

    # ---------------- distinctive vocabulary per class (content lemmas)
    by_cls: dict[str, Counter] = defaultdict(Counter)
    for e, r in zip(allev, allrows):
        by_cls[e.crime_class].update(l for l, p in zip(r["lemmas"], r["pos"]) if p in CONTENT_POS and l not in T.STOPWORDS)
    lo = log_odds_dirichlet(by_cls, k=8)
    pd.DataFrame([{"class": c, "terms": ", ".join(f"{w} ({z:.1f})" for w, z, _ in lo[c])} for c in CRIME_CLASSES if c in lo]).to_csv(
        paths.TABLES / "distinctive_terms.csv", index=False)
    out["distinctive_terms"] = {c: [(w, round(z, 2), n) for w, z, n in v] for c, v in lo.items()}

    # ---------------- rare anomaly vocabulary and how often SwinBERT recovers it
    lem_train = Counter(l for r in parsed["train"][1] for l in r["lemmas"])
    test_h = parsed["test"][1]
    rows_a = []
    for term in T.ANOMALY_TERMS:
        idx = [i for i, r in enumerate(test_h) if term in r["lemmas"]]
        hit = sum(1 for i in idx if term in gen_rows[i]["lemmas"])
        gen_any = sum(1 for r in gen_rows if term in r["lemmas"])
        rows_a.append({"term": term, "train_count": lem_train[term],
                       "train_per_10k_tokens": round(1e4 * lem_train[term] / sum(lem_train.values()), 2),
                       "test_ref_sentences": len(idx), "generated_recall_pct": round(100 * hit / len(idx), 1) if idx else None,
                       "generated_sentences_with_term": gen_any})
    dfa = pd.DataFrame(rows_a).sort_values("train_count", ascending=False)
    dfa.to_csv(paths.TABLES / "anomaly_terms.csv", index=False)
    any_ref = [i for i, r in enumerate(test_h) if set(r["lemmas"]) & set(T.ANOMALY_TERMS)]
    any_hit = sum(1 for i in any_ref if set(test_h[i]["lemmas"]) & set(gen_rows[i]["lemmas"]) & set(T.ANOMALY_TERMS))
    out["anomaly_terms"] = {"table": rows_a, "pct_test_refs_with_anomaly_term": round(100 * len(any_ref) / len(test_h), 1),
                            "generated_recall_any_pct": round(100 * any_hit / max(len(any_ref), 1), 1)}

    # ---------------- human vs generated
    gen_counts = Counter(e.gen_mode for e in gen_ev)
    top10 = sum(c for _, c in gen_counts.most_common(10))
    hvg = []
    for label, rows in (("human (UCA test)", test_h), ("SwinBERT (UCA test, mode)", gen_rows)):
        hvg.append({
            "captions": label, "mean_words": round(np.mean([len(r["tokens"]) for r in rows]), 2),
            "types": len({t for r in rows for t in r["tokens"]}),
            "distinct_1": round(distinct_n(rows, 1), 3), "distinct_2": round(distinct_n(rows, 2), 3),
            "unique_captions_pct": round(100 * len({" ".join(r["tokens"]) for r in rows}) / len(rows), 1),
            "truncated_pct": round(100 * np.mean([bool(r["tokens"]) and r["tokens"][-1] in TRUNC_END for r in rows]), 1),
            "with_colour_pct": round(100 * np.mean([has_colour(r) for r in rows]), 1),
        })
    out["human_vs_generated"] = hvg
    out["generated_top_captions"] = gen_counts.most_common(10)
    out["generated_top10_share_pct"] = round(100 * top10 / len(gen_ev), 1)
    pd.DataFrame(hvg).to_csv(paths.TABLES / "human_vs_generated.csv", index=False)

    # unsupported-detail proxy: colours / nouns in generated caption absent from the reference
    def unsupported(rows_g, rows_h, vocab_filter):
        num = den = 0
        for rg, rh in zip(rows_g, rows_h):
            g_terms = {l for l, p in zip(rg["lemmas"], rg["pos"]) if vocab_filter(l, p)}
            h_terms = set(rh["lemmas"]) | set(rh["tokens"])
            den += len(g_terms)
            num += len(g_terms - h_terms)
        return round(100 * num / max(den, 1), 1)
    out["unsupported_detail_proxy"] = {
        "colour_terms_not_in_reference_pct": unsupported(gen_rows, test_h, lambda l, p: l in T.COLOUR_TERMS),
        "nouns_not_in_reference_pct": unsupported(gen_rows, test_h, lambda l, p: p == "NOUN" and l not in T.COLOUR_TERMS),
        "verbs_not_in_reference_pct": unsupported(gen_rows, test_h, lambda l, p: p == "VERB"),
    }

    # ---------------- temporal structure
    durs = np.array([e.end - e.start for e in allev])
    lens = np.array([len(r["tokens"]) for r in allrows])
    per_video = Counter(e.video for e in allev)
    from scipy.stats import spearmanr
    rho, pval = spearmanr(durs, lens)
    out["temporal"] = {"median_event_s": round(float(np.median(durs)), 1), "mean_event_s": round(float(durs.mean()), 1),
                       "events_per_video_mean": round(float(np.mean(list(per_video.values()))), 2),
                       "events_per_video_max": max(per_video.values()),
                       "spearman_duration_vs_length": round(float(rho), 3), "spearman_p": float(pval)}
    class_counts = Counter(e.crime_class for e in allev)
    out["class_sentences"] = dict(class_counts.most_common())

    # ---------------- Zipf
    alpha, f, r = zipf_fit(Counter(t for r_ in allrows for t in r_["tokens"]))
    out["zipf_exponent"] = round(float(alpha), 3)

    # ---------------- embedding analysis (class separability of sentence embeddings)
    out["embedding_probe"] = embedding_probe(parsed)

    _figures(parsed, gen_rows, test_h, f, r, alpha, durs, lens, class_counts, pos)
    with open(paths.JSON_OUT / "language_analysis.json", "w") as fh:
        json.dump(out, fh, indent=2, default=str)
    if verbose:
        print(df.to_string(index=False))
        print(json.dumps({k: out[k] for k in ("colour", "gender", "temporal", "zipf_exponent", "human_vs_generated",
                                              "unsupported_detail_proxy", "embedding_probe")}, indent=1, default=str))
    return out


def embedding_probe(parsed) -> dict:
    """How much crime-class information do sentence embeddings carry?
    Logistic regression probe trained on train sentences, tested on test
    sentences (macro-F1), per encoder, plus a majority baseline."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    from .retrieval.encoders import make_encoder
    tr, te = parsed["train"][0], parsed["test"][0]
    ytr = [e.crime_class for e in tr]
    yte = [e.crime_class for e in te]
    res = {"majority_macro_f1": round(f1_score(yte, ["Normal"] * len(yte), average="macro"), 3)}
    fitted = {}
    for name in ("tfidf", "lsa", "sif-glove", "sif-w2v"):
        enc = make_encoder(name).fit([e.text for e in tr] + [e.gen_mode for e in tr])
        fitted[name] = enc
        Xtr, Xte = enc.encode([e.text for e in tr]), enc.encode([e.text for e in te])
        clf = LogisticRegression(max_iter=2000, C=4.0, class_weight="balanced").fit(Xtr, ytr)
        res[f"{name}_macro_f1"] = round(f1_score(yte, clf.predict(Xte), average="macro"), 3)
    # 2-D map of test sentence embeddings (GloVe-SIF), anomalous classes only for legibility
    from sklearn.manifold import TSNE
    sel = [i for i, e in enumerate(te) if e.crime_class in ("RoadAccidents", "Explosion", "Shoplifting", "Fighting")]
    X = fitted["sif-glove"].encode([te[i].text for i in sel])
    Y = TSNE(n_components=2, perplexity=30, init="pca", random_state=0).fit_transform(X)
    fig, ax = viz.plt.subplots(figsize=(5.2, 4.2))
    for j, cls in enumerate(("RoadAccidents", "Explosion", "Shoplifting", "Fighting")):
        m = np.array([te[i].crime_class == cls for i in sel])
        ax.scatter(Y[m, 0], Y[m, 1], s=9, color=viz.SERIES[j], label=cls, edgecolor="white", linewidth=0.3)
    ax.set_title("t-SNE of SIF sentence embeddings (UCA test, 4 classes)")
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8, markerscale=1.5)
    viz.save(fig, paths.FIGURES / "tsne_sentence_embeddings.png")
    return res


def _figures(parsed, gen_rows, test_h, f, r, alpha, durs, lens, class_counts, pos):
    plt = viz.plt
    # sentence length, human vs generated (test)
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    bins = np.arange(0, 61, 2)
    ax.hist([[len(x["tokens"]) for x in test_h], [len(x["tokens"]) for x in gen_rows]], bins=bins,
            color=[viz.HUMAN, viz.GENERATED], label=["Human (UCA)", "SwinBERT (generated)"], rwidth=0.9)
    ax.set_xlabel("Words per sentence"); ax.set_ylabel("Sentences")
    ax.set_title("Sentence length, UCA test split"); ax.legend()
    viz.save(fig, paths.FIGURES / "sentence_length.png")

    # Zipf
    fig, ax = plt.subplots(figsize=(4.4, 3.2))
    ax.loglog(r, f, color=viz.HUMAN, linewidth=1.6, label="UCA tokens")
    ax.loglog(r[9:1000], f[9] * (r[9:1000] / r[9]) ** (-alpha), color=viz.TEXT2, linestyle="--", linewidth=1, label=f"fit, slope -{alpha:.2f}")
    ax.set_xlabel("Rank"); ax.set_ylabel("Frequency"); ax.set_title("Rank-frequency (Zipf)"); ax.legend()
    viz.save(fig, paths.FIGURES / "zipf.png")

    # classes
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    items = sorted(class_counts.items(), key=lambda x: x[1])
    ax.barh([k for k, _ in items], [v for _, v in items], color=viz.HUMAN, height=0.7)
    for i, (_, v) in enumerate(items):
        ax.text(v, i, f" {v:,}", va="center", fontsize=7, color=viz.TEXT2)
    ax.set_xlabel("Sentences"); ax.set_title("Annotated sentences per UCF-Crime class"); ax.grid(axis="y", visible=False)
    viz.save(fig, paths.FIGURES / "class_distribution.png")

    # POS
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    tags = POS_SHOWN[:9]
    x = np.arange(len(tags))
    ax.bar(x - 0.2, [pos["UCA test (human)"][t] for t in tags], 0.38, color=viz.HUMAN, label="Human (UCA test)")
    ax.bar(x + 0.2, [pos["UCA test (SwinBERT)"][t] for t in tags], 0.38, color=viz.GENERATED, label="SwinBERT (generated)")
    ax.set_xticks(x, tags); ax.set_ylabel("% of tokens"); ax.set_title("Part-of-speech distribution"); ax.legend()
    ax.grid(axis="x", visible=False)
    viz.save(fig, paths.FIGURES / "pos_distribution.png")

    # duration vs length
    fig, ax = plt.subplots(figsize=(4.4, 3.2))
    ax.scatter(np.clip(durs, 0, 120), lens, s=3, alpha=0.25, color=viz.HUMAN, edgecolor="none")
    ax.set_xlabel("Event duration (s, clipped at 120)"); ax.set_ylabel("Words")
    ax.set_title("Event duration vs sentence length")
    viz.save(fig, paths.FIGURES / "duration_vs_length.png")


if __name__ == "__main__":
    run()
