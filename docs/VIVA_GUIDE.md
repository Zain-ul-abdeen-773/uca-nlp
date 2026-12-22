---
title: "Viva preparation guide"
subtitle: "Towards Surveillance Video-and-Language Understanding (UCA, CVPR 2024): captioning and evidence retrieval"
author: "Omer Khan (2023578), Zain Ul Abdeen (2023773), Muhammad Umar (2023535)"
---

# How to use this guide

The viva is marked out of 100 in five parts. This guide follows them.

| Rubric part | Marks | What the examiner checks | Where in this guide | Who leads |
|------------|----|----------------------------|--------------------|------------|
| A. Paper and theory | 20 | Problem and motivation (4), method and contribution (5), NLP concepts and maths (5), architecture (3), limitations (3) | Parts 1, 2, 5, 6, 7, 10; questions A1-A30 in Part 13 | Everyone; Omer for architecture |
| B. Code | 35 | Data and preprocessing (5), model code and shapes (8), code flow (6), training (5), loss and metrics (4), modification and debugging (7) | Parts 4, 5, 6, 11; questions B1-B35 and the modification table in Part 13 | Each member for their own files |
| C. Live demo | 20 | Runs it (4), shows data and preprocessing (3), unseen input (5), explains outputs (4), explains the workflow (4) | Part 12; questions C1-C6 | Omer runs; Umar the web app |
| D. Results | 15 | Metrics (4), comparison with the paper (4), plots and tables (3), error analysis (2), reproducibility (2) | Parts 8, 9, 10; questions D1-D15 | Zain for metrics; Umar for retrieval |
| E. Individual | 10 | Own part, own vs reused work (4), clear technical language (3), follow-up questions (3) | Parts 14, 15 | Each member |

Three rules for the whole viva:

1. **Say the number, then what it means.** "CIDEr 15.8 on 4,331 test events; that is 62% of the paper's 25.3, mainly because our video encoder was frozen."
2. **Separate what the paper did, what we reused and what we built.** Examiners mark this directly (B, E).
3. **If you do not know, reason aloud.** "I have not measured that. I would expect X because Y, and I would check it by running Z." This earns marks under E ("acknowledges uncertainty").

---

# Part 1. The paper in five minutes

**Citation.** T. Yuan, X. Zhang, K. Liu, B. Liu, C. Chen, J. Jin and Z. Jiao, "Towards Surveillance Video-and-Language Understanding: New Dataset, Baselines, and Challenges", CVPR 2024 (arXiv 2309.13925). Data and code: github.com/Xuange923/Surveillance-Video-Understanding.

## 1.1 The problem and the gap

* Video-and-language research (captioning, grounding, retrieval) uses web or everyday video: MSR-VTT, VATEX, ActivityNet Captions.
* Surveillance video is different: low resolution, fixed high cameras, cluttered scenes, small people, short events inside long boring footage.
* The main surveillance dataset, UCF-Crime (Sultani et al., CVPR 2018), only has **labels**: which of 13 crime classes, and roughly when. There were **no sentence descriptions with timestamps**, so no one could train or test language models on surveillance video.
* **Gap the paper fills:** a large surveillance dataset with time-stamped English sentences, and a benchmark of existing models on it.

## 1.2 What the paper contributes

1. **UCA (UCF-Crime Annotation)**, the first large surveillance video-and-language dataset.
   * Started from the 1,900 UCF-Crime videos; removed 46 low-quality ones (occlusion, blur, very fast playback, duplicates), leaving **1,854 videos**.
   * Ten trained volunteers with a computer-science background wrote the sentences; three researchers reviewed them, checking every 100 entries; about two months.
   * Every change in a person's or object's state is a separate event with start and end times to **0.1 s**.
   * **23,542 sentences**, about 20 words each, **110.7 annotated hours** (121.9 h of video).
   * Official splits: train 1,165 videos / 15,677 sentences; validation 379 / 3,534; test 310 / 4,331.
2. **Benchmarks of four tasks** with published models:

| Task | Input -> output | Models tested | Metrics |
|----------------|----------------|--------------------|----------------|
| Temporal sentence grounding (TSGV) | sentence + long video -> start and end time | CTRL, SCDM, A2C, 2D-TAN, LGI, MMN, MomentDiff | R@1, R@5 at IoU 0.3/0.5/0.7 |
| Video captioning (VC) | short clip -> one sentence | S2VT, RecNet, MARN, SGN, **SwinBERT**, CoCap | BLEU-1..4, METEOR, ROUGE-L, CIDEr |
| Dense video captioning (DVC) | long video -> all events with times and sentences | TDA-CG, PDVC, UEDVC | same caption metrics + localisation |
| Multimodal anomaly detection (MAD) | video + captions -> anomaly score | TEVAD, and TEVAD with a surveillance-caption branch | AUC |

3. **Findings:** models that lead on web-video benchmarks do poorly on surveillance video; captions written for surveillance help anomaly detection. For captioning, the reported test CIDEr is **25.29 for SwinBERT** and **21.24 for CoCap**.
4. **Released outputs:** besides the annotations, the authors released `ucf_captions_swin.txt`, the captions their UCA-trained SwinBERT produced for every 16-frame snippet of all 1,900 videos (used for their MAD experiment). We use this file heavily.

## 1.3 Limitations of the paper (useful for A, "critical understanding")

* It reports captioning metrics but never asks whether the captions are **useful**, for example for finding events. That is exactly our extension.
* n-gram metrics on UCA reward the dataset's **template wording** ("a man in black ... side of the screen"); the paper does not test blind baselines, so it cannot show how much of a score is real visual understanding. We did.
* The annotations are heavily appearance-based (colours, screen positions), gendered (male terms 2.85 times as frequent as female) and a few mention ethnicity. A system trained on them can repeat these biases.
* One reference sentence per event, so metrics punish correct captions that mention different details.

---

# Part 2. Why this paper, and how our project connects to it

## 2.1 Why we chose it

* **Our FYP needs it.** The FYP, *Real-Time Suspicious Activity Detection with Super-Resolution Enhanced Evidence Logging and Retrieval* (RTSAD), stores each detected event as an evidence record and must let an operator find evidence by description, filtered by camera, time and anomaly score (SRS business objective BO-8, Tier 3). That is a captioning and retrieval problem: an NLP problem.
* **It is the only large dataset of its kind**: surveillance video with time-stamped sentences, so events map one-to-one onto evidence records.
* **Public data, code, splits and model outputs**, so results are reproducible and comparable.
* **Real NLP content**: tokenisation, embeddings, transformers, masked language modelling, decoding, text metrics and information retrieval, all from the course.

## 2.2 What we took from the paper and what we added

| Paper | Our project |
|----------------|------------------------|
| UCA annotations and official splits | Used unchanged; all tuning on validation, one evaluation on test |
| Video captioning task, SwinBERT baseline | (1) Evaluated the released SwinBERT outputs with the same COCO metrics; (2) **re-implemented SwinBERT and trained it ourselves** on an RTX 4070 Super |
| Caption metrics only | Added **blind baselines** (no video) and a diversity analysis that show what the metrics reward |
| Released snippet captions, used for anomaly detection | Used them as a **search index** for evidence retrieval |
| Temporal grounding: find *when* in *one* video | Our retrieval finds *which* event among *all* archive records (text-to-record ranking). Related, but archive-wide |
| No language analysis | Corpus analysis of UCA: templates, vocabulary, POS, class words, bias terms |
| Dense captioning and anomaly detection | Reviewed as paper results only (proposal said so); the anomaly detector belongs to our separate CV project |

**One sentence for the examiner:** "We reproduced the paper's captioning baseline, then asked the question the paper does not: are these captions good enough for an operator to find an event by description? We built and measured that search layer for our FYP."

---

# Part 3. Our project at a glance

**Problem statement.** Given an archive where each event is represented only by automatically generated captions, how well can an operator's free-text description find the right event, what limits it, and how should captioning and retrieval be built and evaluated?

**Pipeline.**

```
OFFLINE    video event -> 32 frames -> SwinBERT -> captions -> evidence index
                                                   (+ camera, time, score)
QUERY TIME "man breaking a car window at night on camera 3"
           -> query parser -> description + filters -> ranking (BM25, embeddings,
              aligned encoder, fusion) -> ranked records -> web app / REST API
NEW VIDEO  upload -> windows of 8 s -> 32 frames each -> our SwinBERT -> captions
           -> played with captions on screen, and added to the search index
```

**The five proposal steps and where they are.**

| Step | What | Report | Lead |
|----|----------------------------|--------|------------|
| 1 | Language analysis of UCA | Ch. 4 | Zain |
| 2 | Captioning: released SwinBERT evaluated, ours re-implemented and trained | Ch. 5 | Omer (training), Zain (evaluation) |
| 3 | Retrieval: BM25, embeddings, aligned encoder, fusion; human vs generated index | Ch. 6 | Umar |
| 4 | FYP link: web app and API following the SRS, metadata filters | Ch. 7 | Umar |
| 5 | Error analysis | Ch. 8 | Shared |

**Five contributions (say these if asked "what did you contribute beyond the paper?").**

1. Blind baselines: a single constant sentence beats the released SwinBERT captions on BLEU and METEOR.
2. A tested SwinBERT re-implementation in current PyTorch, trained on all 23,542 events on a consumer GPU with a 10.2 GB frame cache; a decoding study adds 1.9 CIDEr without retraining.
3. An aligned dual encoder (InfoNCE) that maps operator language to model-caption language; best single method on generated captions.
4. A controlled measurement of what caption errors cost search: same queries, same windows, MRR 51.1 with human captions and 9.1 with generated ones; and better CIDEr does not mean better search.
5. A working web application and versioned API mapped to our SRS, with video upload and captioning, and 43 automated tests.

---

# Part 4. The data

* **UCF-Crime:** 1,900 untrimmed real CCTV videos, 13 anomaly classes (Abuse, Arrest, Arson, Assault, Burglary, Explosion, Fighting, RoadAccidents, Robbery, Shooting, Shoplifting, Stealing, Vandalism) plus Normal. Video is about 96 GB as zip files.
* **UCA annotations:** JSON per split; each entry is (video, start, end, sentence). We use the official splits from the authors' repository.
* **Class imbalance:** 15,195 of 23,542 sentences describe Normal videos; anomaly classes range from 1,134 (Robbery) to 267 (Arson). Even in anomalous videos most sentences describe routine activity.
* **Released SwinBERT captions** (`ucf_captions_swin.txt`): one caption per 16-frame snippet, about 1.88 per second. 152 of 1,900 lines use Python list syntax and needed a separate parser. We align snippets to each event window by time (median 24 snippets per event).
* **Synthetic FYP metadata:** UCA has no camera ID, clock time or anomaly score, which FYP records have. We attach deterministic, clearly flagged stand-ins: 12 cameras (fixed per video), a November 2026 timestamp plus the event offset, and a score following the SRS contract (Normal 0.55-1.10, other classes 1.0-3.2). Every record has `metadata_synthetic` and the web app labels it.
* **Leakage prevention:**
  * official video-level splits, so no video appears in two splits;
  * every model (BM25 statistics, embeddings, aligned encoder, SwinBERT) is fitted on train only;
  * hyperparameters (BM25 k1, b; RRF k; aligned encoder early stopping; checkpoint; decoding setting) chosen on validation;
  * test decoded or scored once per pre-chosen setting;
  * for retrieval, the human sentence used as the query was written independently of the generated captions that form the index.
* **Preprocessing for the model** (`prepare_frames.py`, Omer): read each UCF-Crime zip without extracting it, sample **32 frames evenly** across the event window, resize the short side to 224 and centre-crop to 224 x 224, save as one 4 x 8 JPEG grid per event, delete the zip when all its events are done. 23,542 events in 10.2 GB at about 2 events/s. At training time (`dataset.py`) the grid is cut back into 32 frames, scaled to [0, 1] and normalised with the Kinetics mean and standard deviation; the caption is tokenised with BERT WordPiece and padded or truncated to 50 tokens.
* **Preprocessing for language analysis and retrieval** (`text.py`, Zain): spaCy `en_core_web_sm` for tokens, lemmas and POS tags; lowercase; for BM25 lemmas with stop words removed.

---

# Part 5. Concepts: what each one is, why we used it, where it is

## 5.1 Text processing

| Concept | What it is | Why we used it | Where |
|------------|--------------------|--------------------|------------|
| Tokenisation (spaCy) | Splitting text into words and punctuation by rules | Language analysis, BM25 and embeddings need words | `text.py` |
| WordPiece tokenisation | BERT's subword vocabulary of 30,522 pieces; rare words split into pieces (`motorcycle` may become `motor ##cycle`) | The model must use BERT's own vocabulary to reuse its pretrained weights; no out-of-vocabulary words | `dataset.py`, `transformers` |
| Special tokens | `[CLS]` start, `[SEP]` end, `[PAD]` filler, `[MASK]` hidden word | Fixed-length batches; masked language modelling; generation | `model.py` |
| Padding and attention mask | Pad every caption to 50 tokens; a mask tells attention to ignore pads | Batches need equal length | `dataset.py`, `attention_bias` |
| Lemmatisation | Reduce a word to its dictionary form (walked -> walk) | BM25 matches "walks" to "walked"; ablation: +20% relative MRR with stop-word removal | `text.py` |
| Stop words | Very common words (the, of) removed for BM25 | They carry no search signal | `text.py` |
| POS tagging | Label each token noun, verb, adjective... | Shows UCA is noun-heavy (27.0% nouns, 12.2% verbs) and generated captions use fewer verbs | `analysis.py` |
| Zipf's law | Word frequency falls as a power of rank | Checks UCA behaves like natural language (slope 1.50) | `analysis.py` |
| Weighted log-odds with Dirichlet prior (Monroe et al. 2008) | Which words are most typical of one class compared with others, corrected for frequency | Finds event words per class: RoadAccidents *hit* (z 8.7), Robbery *gun* (10.6), Arson *gasoline* (7.7) | `analysis.py` |
| Distinct-n | Unique n-grams divided by all n-grams | Measures caption diversity (human 0.140, released 0.018 for bigrams) | `analysis.py` |

## 5.2 Representations

| Concept | What it is | Why | Where |
|------------|--------------------|--------------------|------------|
| TF-IDF | Word counts weighted by inverse document frequency, compared with cosine | Simple strong vector baseline; also the core of CIDEr | `retrieval/encoders.py` |
| LSA | TF-IDF reduced to 300 dimensions with truncated SVD, so related words share dimensions | Handles synonyms a little; dense baseline | `encoders.py` |
| word2vec (skip-gram) | Word vectors learned by predicting context words | Trained on UCA training text (200-d), so vectors know surveillance vocabulary | `encoders.py` |
| GloVe | Word vectors from global co-occurrence counts | General-English vectors from spaCy `en_core_web_lg` | `encoders.py` |
| SIF sentence embedding | Weighted average of word vectors, weight a/(a+p(w)), then remove the first principal component | Strong unsupervised sentence vector; frequent words get small weight | `encoders.py` |
| Sentence-BERT | Transformer fine-tuned for sentence similarity | Planned; Hugging Face was blocked in the development environment, so the class is wired but not used in results | `encoders.py` |
| Aligned dual encoder (ours) | Two linear maps, one for queries, one for captions, trained with InfoNCE so a query lands near the captions of its own event | Operator language and model-caption language differ; alignment bridges them | `retrieval/align.py` |

## 5.3 The model

| Concept | What it is | Why it matters here |
|------------|------------------------|------------------------|
| Transformer self-attention | Each token builds its new vector as a weighted sum of all tokens' values; weights from query-key dot products | The core of BERT and Video Swin |
| Multi-head attention | Several attention maps in parallel (12 heads in BERT-base), concatenated | Different heads learn different relations |
| Positional embeddings | Learned vectors added so order is known | Text positions from BERT; we learn one vector per video token (`v_pos`) |
| BERT-base | 12-layer transformer encoder, hidden 768, 12 heads, about 110 M parameters, pretrained with masked language modelling | Gives SwinBERT its language knowledge |
| Masked language modelling (MLM) | Hide some tokens, predict them from the rest | SwinBERT's training objective |
| Video Swin Transformer | Transformer for video: 3D patches (2 x 4 x 4), attention inside shifted 3D windows, four stages that merge patches | Encodes raw frames into space-time tokens; Swin-B = 88.0 M parameters, Kinetics-400 top-1 79.4% (torchvision weights) |
| Kinetics-400 | 400-class human action video dataset | Video Swin is pretrained on it; web video, not CCTV, a reason for the domain gap |
| SwinBERT | Video tokens and caption tokens in one BERT, end to end, with a learnable sparse mask over video-to-video attention | The paper's captioning baseline we re-implemented |
| Sparse attention mask | A learnable 256 x 256 matrix S; sigmoid(S) scales which video tokens can attend to which; an L1 penalty pushes it towards sparse | Lets the model focus on informative space-time positions |
| Freezing | Not updating some weights | We froze Video Swin-B to fit 12 GB and about two hours |
| Stochastic depth | Randomly skips residual blocks during training (regularisation) | Must be off in a frozen backbone, otherwise features are noisy: our bug |

## 5.4 Training

| Concept | Our setting | Why |
|------------|--------------------|--------------------|
| Epoch / step / batch | 6 epochs, 1,959 steps each, batch 8 | Batch 12 used 11.8 of 12.3 GB in the trial; 8 leaves margin |
| AdamW | Adam with decoupled weight decay; lr 3e-4, weight decay 0.05 | Standard for transformers |
| Warm-up then linear decay | lr rises over the first 10% of steps, then falls linearly to 0 | Stable start for a pretrained model, then settle |
| Mixed precision (fp16) + GradScaler | Matrix maths in half precision; loss scaled so small gradients do not round to zero | About twice as fast and half the memory on the RTX 4070 Super |
| Gradient clipping | Rescale gradients if their norm exceeds 1.0 | Prevents rare huge updates |
| Backpropagation | Gradients of the loss flow from the MLM head through BERT and the projection; Video Swin is frozen so no gradient enters it | |
| Checkpointing | After each epoch: CIDEr on the first 600 validation events; best saved as `best.pt` | Chose epoch 3 (CIDEr 12.41) |
| Device | `cuda` when available; the app and scripts fall back to CPU | |
| Seed | 42 | Reproducibility (one run only) |

## 5.5 Decoding

| Concept | What | Effect we measured |
|------------|--------------------|--------------------|
| Greedy | Take the most probable word each step | Fast; 41.9% of test captions repeat a trigram |
| Beam search (k) | Keep the k best partial sentences by summed log-probability; pick the best divided by length | Beam 3 best CIDEr on validation (15.23); beam 5 worse (13.56): wider beams prefer generic sentences |
| Trigram blocking | Forbid any word that would repeat a three-word sequence | Improves every metric; removes loops |
| [MASK]-append generation | Append [MASK], predict it, replace it, repeat | How an MLM model generates left to right |
| Mean log-probability per word | Average of log p(chosen word); the app shows exp of it as "average word probability" | Model confidence, **not** correctness |

## 5.6 Metrics

| Metric | What it measures | Note for UCA |
|------------|------------------------|--------------------|
| BLEU-n | Precision of 1- to n-word overlaps with the reference, geometric mean, brevity penalty | Rewards common template words; a constant sentence gets BLEU-1 32.8 |
| METEOR | Word alignment with stems and synonyms, weights recall | Needs Java (pycocoevalcap) |
| ROUGE-L | Longest common subsequence F-score | Rewards word order |
| CIDEr-D | TF-IDF weighted n-gram cosine against references, averaged over n = 1..4, with clipping and a length penalty | Down-weights phrases shared by all references, so it is the metric least fooled by templates; the paper's headline metric |
| x 100 | All caption metrics are reported times 100, as in the paper | |
| MRR | Mean of 1/rank of the one correct record | Our main retrieval metric |
| Recall@k | Share of queries with the correct record in the top k | With one relevant record, this is the hit rate |
| Bootstrap 95% CI | Resample queries 1,000 times | Uncertainty of MRR |
| Paired randomisation test | Randomly swap two methods' scores per query 5,000 times | Significance (p-values) |

---

# Part 6. Architecture and tensor shapes

**Data flow.** Raw video window -> 32 frames 224 x 224 -> Video Swin-B -> 16 x 7 x 7 x 1024 features -> 2 x 2 average pooling -> 256 video tokens -> Linear + LayerNorm to 768, + position and type embeddings -> concatenated after the caption token embeddings -> 12 BERT layers with our attention mask -> MLM head -> a probability over 30,522 WordPieces at every caption position.

**Attention rules (the mask).**

| From \\ To | Caption tokens | Video tokens |
|--------|------------|----------------|
| Caption token i | Only positions j <= i (causal) | All |
| Video token | None | Through the learnable sparse mask sigmoid(S) |

Blocked pairs get -10,000 added before the softmax, so their weight is effectively zero.

| Stage | Shape | Note |
|----------------|----------------|--------------------|
| Input clip | 1 x 3 x 32 x 224 x 224 | batch, RGB, frames, height, width |
| Video Swin-B output | 1 x 16 x 7 x 7 x 1024 | patch 2 x 4 x 4 halves time; 224/32 = 7 |
| 2 x 2 pooling, flatten | 1 x 256 x 1024 | 16 x 4 x 4 = 256 tokens (784 without pooling) |
| Projection + position + type | 1 x 256 x 768 | BERT width |
| Caption embeddings | 1 x 50 x 768 | max 50 WordPieces |
| Joint sequence | 1 x 306 x 768 | 50 text + 256 video |
| Attention bias | 1 x 1 x 306 x 306 | 0 allowed, -10000 blocked |
| Logits | 1 x 50 x 30522 | per caption position |
| Sparse mask | 256 x 256 | sigmoid of learnable logits, initialised at 4.0 (about 0.98, dense start) |

Parameters: 198.2 M (Video Swin-B 88.0 M frozen; BERT-base about 110 M, projection and mask trained).

**Differences from the paper's SwinBERT (say these honestly).** Frozen Video Swin (paper: trained end to end); 2 x 2 token pooling (784 -> 256) to fit memory; 6 epochs, one seed; current PyTorch and torchvision weights instead of the original code; normalisation uses the Kinetics mean and standard deviation, while torchvision's Swin3D recipe uses ImageNet statistics (a small mismatch worth naming if asked).

---

# Part 7. Equations to write on the board

* **Attention:** Attention(Q, K, V) = softmax(QK^T / sqrt(d_k) + M) V, with Q = XW_Q, K = XW_K, V = XW_V; M is 0 or -10^4.
* **Training loss:** L = L_MLM + lambda L_sparse, with L_MLM = -(1/|M|) sum over masked i of log p(w_i | masked caption, video), L_sparse = mean of sigmoid(S), lambda = 0.5. Masking: 50% of caption tokens, at most 25; of those 80% [MASK], 10% random, 10% unchanged.
* **Beam score:** sum over t of log p(w_t | w_<t, video), divided by caption length at the end.
* **BLEU-N** = BP x exp((1/N) sum log p_n), BP = min(1, exp(1 - r/c)).
* **CIDEr** = (1/4) sum over n of average cosine between TF-IDF n-gram vectors of candidate and references.
* **BM25(q, d)** = sum over t in q of IDF(t) x f(t,d)(k1 + 1) / (f(t,d) + k1(1 - b + b |d|/avgdl)), IDF(t) = log(1 + (N - n_t + 0.5)/(n_t + 0.5)); k1 = 2.0, b = 0.5.
* **SIF:** v_s = (1/|s|) sum a/(a + p(w)) v_w, minus its projection on the first principal component; a = 0.001.
* **Symmetric InfoNCE:** L = -(1/2B) sum_i [log e^{s_ii/tau} / sum_j e^{s_ij/tau} + log e^{s_ii/tau} / sum_j e^{s_ji/tau}], s_ij = cos(W_q x_i, W_d y_j), tau = 0.05.
* **RRF(d)** = sum over methods m of w_m / (k + rank_m(d)); k = 10, dense weight 2.
* **MRR** = (1/Q) sum 1/rank_i; **R@k** = (1/Q) sum [rank_i <= k].

---

# Part 8. Results to know by heart

**Captioning (test, 4,331 events).**

| System | B-1 | B-4 | METEOR | ROUGE-L | CIDEr |
|----------------------------|--------|--------|--------|--------|--------|
| SwinBERT, UCA paper (clip protocol) | 25.02 | 6.33 | 11.15 | 27.16 | 25.29 |
| Released SwinBERT captions, event level | 23.33 | 5.85 | 9.96 | 25.81 | 20.30 |
| Constant sentence (blind) | 32.77 | 8.39 | 11.70 | 27.43 | 17.67 |
| Class sentence (blind, true class) | 33.79 | 10.29 | 12.01 | 28.15 | 23.03 |
| Oracle best snippet (upper bound) | 34.41 | 10.60 | 14.55 | 33.37 | 46.01 |
| **Ours, greedy** | 27.74 | 4.06 | 10.43 | 26.19 | 13.87 |
| **Ours, beam 3 + no repeated trigrams (primary)** | **28.67** | 3.78 | 10.64 | 24.58 | **15.77** |

**Training.** Validation CIDEr per epoch 2.5, 5.7, 2.7, **12.4**, 11.3, 12.0; 22 min per epoch, 2 h 15 min total; epoch 3 kept.

**Decoding (validation).** Greedy 12.41; greedy + blocking 14.05; **beam 3 + blocking 15.23**; beam 5 + blocking 13.56.

**Diversity (test).** Human: 4,206 different sentences, vocabulary 2,394. Released: 1,701, 248. Ours beam 3: **264 different sentences**, vocabulary 162; one sentence is used for **989 events**.

**Language analysis.** 448,358 tokens, 3,849 types; 63.0% of sentences name a colour; "the man in" 4,618 times; noun/verb ratio 2.22; only 8.2% of test references contain an anomaly word and the released caption repeats it in only 3.9% of those; male:female terms 2.85; 48 sentences mention ethnicity; crime-class probe macro-F1 0.396 (TF-IDF) vs 0.054 majority.

**Retrieval.**

| Experiment | Key number |
|------------------------|--------------------|
| E2, same windows: human vs generated index (BM25 MRR) | **51.07 vs 9.11** |
| E2, best on generated: RRF(BM25 + aligned) | MRR 12.81 (aligned alone 12.26) |
| E1, one sentence vs 4,331 records | aligned 2.05 vs BM25 1.15 MRR (p < 0.001) |
| E3, 40 operator-style queries, generated index | aligned 22.0 vs BM25 11.0 MRR |
| E4, camera + 6 h filter | MRR 1-2 -> 20-22 (11 to 17 times); R@10 about 49% |
| Our captions as the index (E2, BM25) | beam 3: 5.79; released: 9.11; human: 51.07 |
| Ablations | lemmas + stop words +20% MRR; all window captions +44%; trained alignment +49% |

---

# Part 9. Comparison with the paper: what to say

* **"Your CIDEr is 15.8, the paper's 25.3. Why?"** (1) Frozen Video Swin: the paper fine-tunes the video encoder end to end, so it can learn surveillance actions; ours only has Kinetics features. (2) Six epochs and two hours on a 12 GB GPU. (3) Pooled tokens (256 instead of 784). (4) One seed. (5) Protocol: the paper evaluates its own clip-level setup; we use our event windows and the same metric code for every row.
* **"But your BLEU-1 is higher than the paper's."** BLEU-1 rewards common words. Our model learned UCA's template ("a man wearing a white shirt and black pants walked...") very well, so unigram overlap is high, but captions are generic, which CIDEr punishes. A blind constant sentence gets even higher BLEU-1 (32.8).
* **"Released captions score 20.3, not 25.3."** They are per-16-frame snippet captions. We aggregate them over each event window (mode, middle, first), which is not the paper's clip protocol. The oracle (46.0) shows good snippet captions exist inside windows.
* **Fairness.** Same splits, same COCO toolkit, same x 100 scaling, test decoded once with the setting chosen on validation.

---

# Part 10. Error analysis and limitations

**Captioner failure modes.** Mode collapse (989 events, one sentence); truncation at the length limit (10.8% of released captions end mid-phrase); repetition ("the man in blue and the man in blue"; 41.9% of our greedy captions); unsupported detail (74.4% of generated colour words absent from the reference: a lexical proxy, not a human judgement).

**Retrieval failures.** Anomalous events are harder even with human captions (MRR 43.4 vs 62.7 for Normal); short generic queries are ambiguous (36.0 vs 65.9 for long ones); anomaly words rarely appear in generated captions, so keyword search on "hit" or "gun" finds little, while the aligned encoder partly compensates; a few references are noise ("Start subtitles").

**Limitations.** One training run and seed; frozen encoder; model selection on a 600-event validation subset; synthetic metadata; E3 has 40 queries (wide intervals); we assume the released SwinBERT never saw test videos; Sentence-BERT not run (Hugging Face blocked in development); crop captioning with super-resolution not done (needs FYP crops).

**Ethics.** Generated text must not name protected attributes (SRS REQ-CAP-10), so a filter is needed; the system returns stored records and never writes a narrative of intent; anomaly scores are shown as scores, not probabilities of guilt.

**Main lesson for the FYP.** Choose a captioner for search on a retrieval metric and a diversity measure, not CIDEr alone; fine-tune the video encoder; always combine description search with camera and time filters; show all captions of a window.

---

# Part 11. Code map

Paths are under `src/survnlp/` unless they start with `scripts/`, `webapp/` or `uca.py`.

| Topic | File: function | Owner |
|----------------|--------------------------------|----|
| One command for every demo step | `uca.py`: `check`, `test`, `results`, `pipeline`, `caption`, `serve`, `demo` | Shared |
| Load UCA, splits, align released captions | `data.py`: `load_events`, `Event`, `captions_in_window`, `mode_caption` | Zain |
| spaCy processing, lemmatiser, analyser | `text.py`: `parse`, `Lemmatizer`, `analyzer` | Zain |
| Corpus analysis | `analysis.py`: `corpus_stats`, `log_odds_dirichlet`, `zipf_fit`, `distinct_n`, `embedding_probe` | Zain |
| Caption metrics | `captioning/metrics.py`: `coco_scores`, `FastCider` | Zain |
| Released-caption evaluation, blind and kNN baselines | `captioning/eval_generated.py` | Zain |
| Frames from zips | `captioning/swinbert/prepare_frames.py`: `run_zip`, `sample_rgb`, `to_grid`, `from_grid` | Omer |
| Dataset, normalisation, padding | `captioning/swinbert/dataset.py`: `MEAN`, `STD`, `collate` | Omer |
| Model | `captioning/swinbert/model.py`: `VideoEncoder`, `SwinBERT.attention_bias`, `forward`, `generate`, `mask_tokens`, `_ban_repeats` | Omer |
| Training loop | `captioning/swinbert/train.py`: `main`, `evaluate` | Omer |
| Caption a new video | `scripts/caption_video.py`: `clip_tensor`, `caption` | Omer |
| Pipeline walkthrough | `scripts/demo_pipeline.py`: `run` | Omer |
| Video upload in the web app | `webapp/uploads.py`: `Captioner`, `UploadStore._run` | Omer |
| BM25 | `retrieval/bm25.py`: `BM25.fit`, `scores` | Umar |
| TF-IDF, LSA, SIF | `retrieval/encoders.py` | Umar |
| Aligned dual encoder | `retrieval/align.py` | Umar |
| Fusion | `retrieval/fusion.py`: `rrf`, `convex` | Umar |
| Experiments E1-E4, bootstrap, randomisation | `retrieval/benchmark.py` | Umar |
| Query parser | `retrieval/query_parser.py`: `parse_query` | Umar |
| Search engine | `retrieval/engine.py`: `SearchEngine.search` | Umar |
| Web app and API | `webapp/app.py`: `create_app` | Umar |

---

# Part 12. The live demo (rubric C, about 12 minutes)

**Before the examiner arrives.** Anaconda PowerShell Prompt: `conda activate uca`, `cd D:\uca-nlp`. Run `python uca.py check --frames D:\uca_frames` (all PASS). Start the web app in a second window: `python uca.py serve --frames D:\uca_frames --open`. Have 2 or 3 of your own phone clips in `D:\demo\` (5-15 s, camera held still: someone walking past a car, picking up a bag, two people pushing each other, staged safely). Run every command once the day before.

| Min | Show | Command / page | Rubric C criterion |
|----|----------------------------|----------------|------------|
| 0-1 | The problem in one sentence; environment check (GPU, checkpoint, frames) | `python uca.py check` | Execution (4) |
| 1-4 | One UCA test event through every stage: annotation, 32 frames, WordPiece tokens, masked input, every tensor shape, loss, top-3 masked-word predictions, generated caption vs human sentence | `python uca.py pipeline --event Fighting043_x264__01` | Data and preprocessing (3), workflow (4) |
| 4-6 | Unseen input in the terminal: your own clip, three decoding settings side by side | `python uca.py caption --video D:\demo\clip1.mp4 --compare` | Unseen input (5), outputs (4) |
| 6-9 | Web app: Caption a video, upload clip 2, captions appear window by window, play with captions on screen, click a caption to jump, show the 32 frames the model saw; then Search: your uploads, and an archive query such as *man breaking a car window at night on camera 3*; show the filter chips; open a record | browser | Unseen input, outputs, workflow |
| 9-11 | Results: Evaluation page (training curve, test table vs paper, diversity, E2 chart) | browser or `python uca.py results` | D |
| 11-12 | Team page; two-sentence limitations | browser | E, A |

**Explaining the outputs correctly (C, "interprets them correctly").**

* "Average word probability 0.62" means the model was fairly sure of the words it chose. It does not mean the caption is 62% correct.
* The caption describes appearance and direction ("a man in black walked to the left"), because that is what UCA sentences mostly describe and what frozen Kinetics features separate best. That is expected, and it is our main finding.
* The anomaly score in search results is synthetic and "not a probability".
* Search ranks are relative: rank 1 is the best match in this archive, not a verified identification.

**If something fails, debug aloud.** Read the error; check the conda environment, the checkpoint path (`runs\swinbert_frozenB\best.pt`), the frames folder, the GPU (`nvidia-smi`). Calm debugging scores under B (7) and E.

---

# Part 13. Question bank with answers

## A. Paper and theory (20)

**A1. What problem does the paper address?** No large surveillance dataset had time-stamped sentence descriptions, so video-language models could not be trained or tested on surveillance video. UCA adds 23,542 sentences to UCF-Crime and benchmarks four tasks.

**A2. Who are the users?** Surveillance operators and investigators who need to find or describe events; researchers in video understanding. In our FYP, the operator searching evidence.

**A3. Why does this matter?** Most CCTV footage is never watched; label-based anomaly detectors only say "unusual" or a fixed class; operators need to search by description.

**A4. What is new compared with UCF-Crime?** Sentences and 0.1 s timestamps per event instead of video-level labels; multimodal benchmarks.

**A5. How was UCA built?** 1,900 videos, 46 removed, 1,854 kept; ten trained annotators; three reviewers checking every 100 entries; a separate entry for every change of state.

**A6. Name the four tasks.** Temporal sentence grounding, video captioning, dense video captioning, multimodal anomaly detection.

**A7. What did they find?** Models strong on web-video benchmarks drop sharply on surveillance video; surveillance captions help anomaly detection.

**A8. Why did you implement video captioning and not grounding?** Our FYP stores a caption per evidence event and searches it; captioning plus retrieval is exactly that layer. Grounding and dense captioning were reviewed as paper results, as the proposal stated.

**A9. What is SwinBERT's key idea?** End-to-end video captioning: raw frames become tokens with a Video Swin Transformer, joined with caption tokens in one BERT, trained with masked language modelling, plus a learnable sparse attention mask over video tokens.

**A10. Why masked language modelling instead of next-word prediction?** It reuses BERT's pretrained MLM head and objective. With the causal mask on text, predicting a [MASK] appended at the end is next-word prediction at inference.

**A11. Why the causal mask on text?** At inference the model cannot see future words. Training must match, so each caption token sees only earlier caption tokens (plus all video).

**A12. Why can video tokens not attend to text?** Video representations should not depend on the caption being generated; it keeps the video encoding the same at training and inference.

**A13. What does the sparse mask do?** A learnable sigmoid weight for every pair of video tokens; the L1 penalty pushes many towards zero, so attention focuses on informative space-time positions and redundant background is ignored.

**A14. Explain self-attention in one minute.** Each token makes a query, key and value by linear maps; attention weights are softmax(QK^T / sqrt(d_k)); the output is the weighted sum of values. sqrt(d_k) keeps the dot products from growing with dimension and saturating the softmax.

**A15. What is WordPiece and why not spaCy tokens for the model?** A subword vocabulary of 30,522 pieces; rare words split into known pieces, so nothing is out of vocabulary, and it is the vocabulary BERT was pretrained with.

**A16. What is an embedding?** A dense vector for a token (or sentence) learned so that similar items are close; BERT's are 768-d; our SIF and aligned encoders make sentence embeddings.

**A17. Explain the 80/10/10 rule.** Of the selected tokens, 80% become [MASK], 10% a random token, 10% stay. The model then cannot rely on seeing [MASK] to know where to predict, which matches real input better.

**A18. Why mask 50% and not BERT's 15%?** SwinBERT's setting for short captions; more targets per caption give a stronger training signal and force use of the video.

**A19. What is BLEU, and why is it weak here?** n-gram precision with a brevity penalty. UCA sentences share templates, so a sentence that never looks at the video scores high (our constant baseline beats SwinBERT on BLEU-1 and BLEU-4).

**A20. Why is CIDEr the headline metric?** It weights n-grams by TF-IDF across references, so template phrases count little and event words count more. It was designed for captioning consensus.

**A21. What is BM25?** A ranking function: for each query term, IDF times a saturating term-frequency with document-length normalisation. k1 controls saturation, b length normalisation.

**A22. What is InfoNCE?** A contrastive loss: for each pair in a batch, make its similarity high relative to all other pairs in the batch (a softmax classification of the right partner). Temperature tau sharpens the softmax.

**A23. Why a dual encoder, not one shared encoder?** Queries are operator language (long, specific, event words) and captions are model language (short, templated). Two maps let each side move into a shared space differently.

**A24. What is reciprocal rank fusion?** Sum of 1/(k + rank) across methods; no score calibration needed, and it rewards documents that several methods rank high.

**A25. Main assumptions of the approach?** One reference per event is enough to judge a caption; Kinetics features transfer to CCTV; the released captions were trained on the training split only.

**A26. When would the approach fail?** Very small or brief actions (Shooting CIDEr 1.1), night or blurred footage, crowded scenes, events that differ only in an object (gun, wallet), and any query whose key word the captioner never produces.

**A27. What are the paper's limitations?** Captioning judged by n-gram metrics only, no blind baselines, no usefulness test; appearance-centred and gendered annotations; one reference per event.

**A28. What did you contribute beyond the paper?** Blind baselines; our own trained SwinBERT and decoding study; the aligned encoder; the controlled human-vs-generated retrieval experiment; the web app and API with video upload.

**A29. How does Video Swin differ from an image ViT?** It works on 3D patches (2 frames x 4 x 4 pixels), computes attention inside local shifted 3D windows (efficient), and merges patches stage by stage like a CNN pyramid.

**A30. Why is surveillance video hard for these models?** Low resolution, fixed high angle, small people, short events, long uneventful stretches, and pretraining on web video with different viewpoints.

## B. Code and implementation (35)

**B1. Where do the splits come from and how do you prevent leakage?** Official UCA JSON splits (video-level). Every model is fitted on train; tuning on validation; test once. `data.py: load_events`.

**B2. Walk me through preprocessing for one event.** `prepare_frames.py`: open the video from the zip, compute 32 evenly spaced frame indices inside [start, end], resize the short side to 224, centre-crop 224 x 224, save as a 4 x 8 grid JPEG. `dataset.py`: split back into 32 frames, scale to [0,1], normalise with mean (0.432, 0.395, 0.376) and std (0.228, 0.221, 0.217), shape 3 x 32 x 224 x 224; tokenise the caption, pad or truncate to 50.

**B3. Why 32 frames, evenly spaced?** SwinBERT's setting; even spacing covers the whole event whatever its length.

**B4. Why store a grid JPEG instead of frames?** Disk: the zips were 96 GB and we had about 100 GB free. One JPEG per event gave 10.2 GB for all 23,542 events, and we deleted each zip after processing.

**B5. What is the vocabulary and how are captions encoded?** BERT WordPiece, uncased, 30,522 tokens; `[CLS] tokens [SEP] [PAD]...`, length 50, attention mask 1 for real tokens.

**B6. How are batches formed?** `collate` stacks videos (8 x 3 x 32 x 224 x 224), input ids, masks and labels; batch size 8.

**B7. Show the forward pass.** `model.py: forward`: encode video -> project and add position/type -> embed caption -> concatenate -> `attention_bias` -> BERT encoder -> MLM head on caption positions -> loss on masked positions + lambda x sparsity.

**B8. Where is the attention mask built? Explain the code.** `attention_bias`: an L x L matrix m, 1 allowed / 0 blocked; text-to-text lower-triangular (causal) times the padding mask; text-to-video all 1; video-to-video sigmoid of `sparse_logits`; video-to-text 0; returned as (1 - m) x -10000.

**B9. What shape goes into BERT?** 8 x 306 x 768 in training (50 text + 256 video).

**B10. Where do 256 video tokens come from?** Swin-B gives 16 x 7 x 7 = 784; we average-pool 2 x 2 spatially (ceil mode) to 16 x 4 x 4 = 256.

**B11. How many parameters and which train?** 198.2 M total; Video Swin-B (88.0 M) frozen; BERT, projection, video position and type embeddings, and the sparse mask train.

**B12. How does generation work in code?** `generate`: start with [CLS]; repeat up to 49 times: append [MASK], run the model, read the logits at the [MASK], pick the next token (greedy or beam), stop at [SEP]. `_ban_repeats` sets forbidden tokens to minus infinity for trigram blocking.

**B13. How does beam search choose the final caption?** Each beam's summed log-probability divided by its length (length penalty 1.0); the best is returned.

**B14. What optimiser and schedule?** AdamW, lr 3e-4, weight decay 0.05, 10% linear warm-up then linear decay to 0 (`LambdaLR`), gradient clipping at norm 1.0.

**B15. What is GradScaler doing?** Under fp16, small gradients underflow to zero. The scaler multiplies the loss by a large factor before backward, unscales before the optimiser step, and skips steps with infinite gradients.

**B16. How many steps per epoch and why?** 15,677 training events / batch 8 = 1,959 steps.

**B17. How is the checkpoint chosen?** After every epoch, greedy decoding on the first 600 validation events, CIDEr computed; the best epoch saved as `best.pt` (epoch 3, 12.41).

**B18. Why did validation CIDEr drop at epoch 2?** Greedy decoding drifted into repeated phrases with a high learning rate; it recovered as the rate decayed. One reason we added trigram blocking.

**B19. What bug did you find and how?** Stochastic depth stayed on inside the frozen Video Swin, so the video features changed every step; the model learned to ignore the video and memorise captions. We found it by comparing training loss with and without video input; fixed by keeping the frozen backbone in eval mode (`SwinBERT.train` override) with a test for determinism.

**B20. What tests do you have?** 43 tests (`python uca.py test`): attention-mask structure, frozen-backbone determinism, overfitting four clips, decoding options, trigram blocking, frame preparation and zip deletion, BM25 against `rank_bm25` and a hand-computed score, fusion, query parser, API and pages, video upload end to end, split sizes, metrics, log-odds, distinct-n.

**B21. Why is the loss averaged only over masked positions?** Only those have labels (others are -100 and ignored), and averaging makes the loss independent of how many tokens were masked.

**B22. How are caption metrics computed?** `metrics.py: coco_scores`: PTB tokenisation of hypotheses and references, then the COCO toolkit's BLEU, METEOR (Java), ROUGE-L and CIDEr-D, times 100.

**B23. How do you compute MRR?** Rank all records for a query by score; find the correct record's rank (ties ranked pessimistically); average 1/rank over queries.

**B24. What are k1 and b and how did you choose them?** k1 = term-frequency saturation, b = length normalisation; grid search on validation gave k1 2.0, b 0.5.

**B25. How is the aligned encoder trained?** Pairs (human sentence, generated captions of the same window) from train; features = concatenated LSA, SIF-GloVe, SIF-Word2Vec; two linear maps initialised at identity; symmetric InfoNCE, tau 0.05, batch 256; early stopping on validation MRR (1.49 -> 2.53).

**B26. How does the query parser work?** Rules and regular expressions turn "on camera 3 at night" into camera CAM-03 and hours 20:00-06:00, "yesterday evening" into a date and window, "score above 2" into a minimum score; it reports ambiguity ("camera" without a number, "after 5" without am/pm) instead of guessing; the rest of the text is the description.

**B27. How does the upload feature work?** `webapp/uploads.py`: save the file, queue a job; a worker thread loads the model once, cuts the video into windows (8 s default, at most 60), runs `clip_tensor` (same preprocessing as training) and `generate` per window, saves captions and the 32-frame grid per window to `runs/uploads/<id>/meta.json`; the page polls `/api/v1/uploads/<id>` and draws captions over the video; finished uploads are indexed with BM25 for search.

**B28. What device code is there?** `torch.device("cuda" if available else "cpu")`; autocast only on CUDA; the model is moved once.

**B29. What does `uca.py check` verify?** Python, PyTorch, GPU name and memory, packages, Java, annotations, checkpoint, frame cache, result tables, free disk.

**B30. What happens if the checkpoint is missing?** The web app still searches; upload returns 503 "model not found" and the page explains it; `uca.py check` shows WARN with the fix.

**B31. Why seed 42?** Reproducible masking, shuffling and initialisation; we ran one seed, which is a limitation.

**B32. Where is the sparsity loss computed?** `sparsity_loss`: mean of sigmoid(`sparse_logits`), times 0.5, added to the MLM loss.

**B33. What does `clip_tensor` do?** For a new video: sample 32 frames over [start, end], resize and crop like training, JPEG round trip (to match the training cache), normalise, return 3 x 32 x 224 x 224.

**B34. Why the JPEG round trip for new videos?** Training frames came from JPEG grids; compressing new frames the same way keeps the input distribution identical.

**B35. How would you add a new decoding option?** Add a parameter to `generate`, apply it to the log-probabilities before choosing tokens (like `_ban_repeats`), expose it in `caption_video.py` and `train.py --eval_only`, choose its value on validation, then test once.

### Live modification and debugging (7 marks): practise all of these

| # | Request | How | Predict, then check |
|----|------------|------------------------|--------------------|
| 1 | Beam 3 -> 5 | `python uca.py caption --video D:\demo\clip1.mp4 --beams 5` | More generic sentence; validation CIDEr fell 15.2 -> 13.6 |
| 2 | Turn off trigram blocking | `python uca.py caption --video D:\demo\clip1.mp4 --beams 1 --no_repeat_ngram 0` | Loops possible; 41.9% of greedy test captions repeat a trigram |
| 3 | Masking rate 0.5 -> 0.15 | `python uca.py pipeline --event Fighting043_x264__01 --mask_prob 0.15` | Fewer targets, more context visible, loss usually lower |
| 4 | Different masking draw | `python uca.py pipeline --event Fighting043_x264__01 --seed 7` | Different positions masked, different predictions |
| 5 | Caption every 4 s instead of 8 | Web app "Caption every 4 seconds", or `python uca.py caption --video D:\demo\clip1.mp4 --every 4` | More windows, shorter context per caption |
| 6 | Debug: wrong frame count | feed 16 frames to the model | Size mismatch: 16 frames -> 128 video tokens, but `v_pos` has 256. Diagnose from the shapes in Part 6 |
| 7 | Debug: Java missing | run metrics without Java | METEOR/PTB tokenizer error; `uca.py check` shows WARN for Java |
| 8 | Change BM25 k1 | in `retrieval/engine.py`, after `k1, b = m["bm25_params"]` add `k1 = 1.2`; restart the app | Higher k1 lets repeated words count more; validation chose 2.0 |
| 9 | Switch search index | web app: Released / Ours / Uploads / Human | Human index finds far more (E2 MRR 51 vs 9) |

## C. Live demo questions

**C1. What happens between the file and the caption?** Read with OpenCV -> 32 frames over the window -> resize/crop 224 -> normalise -> Video Swin-B -> 256 tokens -> BERT with [CLS] and [MASK] appended -> word by word until [SEP] -> detokenise.

**C2. Is this input really unseen?** Yes: recorded by us on a phone, never in UCF-Crime or training.

**C3. Why is the caption about clothes and direction, not the action?** UCA sentences are mostly appearance and direction (63% name a colour), and frozen Kinetics features separate clothes and motion direction better than crime actions.

**C4. What does the confidence mean?** Mean log-probability per word (shown as average word probability). Fluency/certainty, not correctness.

**C5. Show the preprocessing.** `uca.py pipeline` prints the frame grid, tokens, ids, padding, masking, and every tensor shape; the upload page shows the 32 frames per window.

**C6. Why do neighbouring windows get the same caption?** Template collapse: our model uses 264 different sentences for 4,331 test events.

## D. Results and analysis

**D1. Interpret BLEU-4 3.78.** Few 4-word sequences match the reference exactly; with one reference and long, varied UCA sentences, BLEU-4 is naturally low.

**D2. Why compare with blind baselines?** To see what a metric gives for free. A constant sentence beating SwinBERT on BLEU shows the metric rewards templates.

**D3. What does the oracle 46.0 tell you?** Within a window some snippet caption usually describes the event well; better temporal aggregation would help.

**D4. Why did beam 3 beat beam 5?** Wider beams favour high-probability generic sentences (known degeneration).

**D5. Why did you pick the decoding on validation?** To avoid tuning on test; test was decoded once per pre-chosen setting.

**D6. Why do your captions retrieve worse than the released ones despite similar CIDEr?** 989 events share one sentence, so no query can separate them. Captioning metrics reward the typical sentence; search needs captions that differ between events.

**D7. What does E2 isolate?** The cost of captioning errors: same queries, same windows, only the index text changes (human vs generated). MRR 51.1 vs 9.1, p < 0.001.

**D8. Is the aligned encoder's gain significant?** On E1, aligned 2.05 vs BM25 1.15, p < 0.001 (paired randomisation); aligned vs RRF(BM25 + aligned) not significant (p = 0.22).

**D9. What do filters do?** Camera filter about 5x MRR; camera + 6 h window 11-17x; top-10 about half the time. Metadata is synthetic, so this shows potential.

**D10. Which plots do you show?** Validation CIDEr per epoch; class distribution; sentence length and POS; t-SNE of SIF embeddings; E2 bars for four index texts.

**D11. Error analysis in one minute.** Four caption failure modes (collapse, truncation, repetition, unsupported detail); anomalous events and short queries are hardest; event words rarely appear in captions.

**D12. How reproducible is it?** Fixed seeds; `scripts/run_all.py` regenerates every CPU table identically; re-scoring `best.pt` gave exactly the epoch-3 numbers; every GPU command is in Appendix A; `uca.py results` prints the tables.

**D13. What would most improve results?** Fine-tune Video Swin end to end (gradient checkpointing), select the captioner on retrieval and diversity, aggregate snippet captions, a pretrained Sentence-BERT for the dense side.

**D14. Is one seed enough?** No; validation CIDEr moved up to 10 points between epochs, so 1-2 point differences are within noise.

**D15. Precision/recall/F1 anywhere?** The crime-class probe uses macro-F1 (TF-IDF 0.396 vs 0.054 majority); retrieval uses Recall@k and MRR because each query has one relevant record.

---

# Part 14. Individual contributions (rubric E)

Each of you will be asked: what did **you** do, show it in the code, explain a line, change something, and what did you **reuse**. Prepare a 60-second answer, know your files cold, and be able to answer two questions on each teammate's part.

**Reused by the group (say this plainly):** the COCO caption evaluation toolkit (pycocoevalcap), torchvision's Kinetics-400 Video Swin-B weights, Hugging Face's `bert-base-uncased`, spaCy models (`en_core_web_sm`, `en_core_web_lg`), the UCA annotations and released captions, and standard libraries (PyTorch, scikit-learn, gensim, Flask, OpenCV). Everything else was written by the team. Declare any AI assistance your course requires.

## Omer Khan (2023578): video captioning, model, training and inference

**60-second answer.** "I re-implemented SwinBERT in current PyTorch: Video Swin-B for the frames, a projection into BERT, the attention mask with the learnable sparse part, and masked language modelling. Because the PC had only 100 GB free, I wrote a frame pipeline that reads the UCF-Crime zips without extracting them and stores 32 frames per event, 10.2 GB for all 23,542 events. I trained on the RTX 4070 Super: a 2% trial to size the batch, then six epochs of 22 minutes, keeping epoch 3 by validation CIDEr. Then I compared decoding settings on validation and chose beam 3 with trigram blocking, which took test CIDEr from 13.9 to 15.8. I also built the video upload and captioning in the web app and the demo scripts."

**Files to know:** `model.py`, `train.py`, `dataset.py`, `prepare_frames.py`, `scripts/caption_video.py`, `scripts/demo_pipeline.py`, `webapp/uploads.py`.

**Expect:**

1. Show `attention_bias` and explain each block. (B8)
2. Why freeze Video Swin? What would change if you trained it? (memory/time; better action features, higher CIDEr expected)
3. Why batch 8? (trial at 12 used 11.8/12.3 GB; Windows silently spills into system RAM and slows down)
4. Explain fp16 and GradScaler. (B15)
5. Explain the stochastic-depth bug and how you found it. (B19)
6. Why epoch 3 and not the last? (best validation CIDEr; checkpoint selection, not last epoch)
7. Write the beam search score; why divide by length? (otherwise short sentences win)
8. Change beam size live and predict the effect. (Part 13 table)
9. Why does the uploaded video use the same JPEG round trip? (B34)
10. Where did the 784 and 256 come from? (B10)

## Zain Ul Abdeen (2023773): data, language analysis and caption evaluation

**60-second answer.** "I built the data layer: the official UCA splits, cleaning, and aligning the released SwinBERT snippet captions to each event window by time, plus the synthetic camera, time and score fields the FYP needs. I ran the language analysis with spaCy: UCA has 448,358 tokens and is strongly templated; 63% of sentences name a colour, the noun-to-verb ratio is 2.22, and event words are rare. With weighted log-odds I found each class's words, like *gun* for Robbery and *hit* for RoadAccidents. I evaluated the released captions with the COCO toolkit and built blind baselines: a constant sentence beats SwinBERT on BLEU and METEOR, which shows the metrics reward templates. I also measured diversity: our model uses 264 sentences for 4,331 events."

**Files to know:** `data.py`, `text.py`, `analysis.py`, `captioning/metrics.py`, `captioning/eval_generated.py`.

**Expect:**

1. How are snippet captions aligned to an event? (`captions_in_window`: snippet length = duration/n; take snippets overlapping [start, end]; fall back to the nearest one for very short windows)
2. Why use the mode caption? (one representative per event; ties go to the earliest; compared with middle and first)
3. Explain log-odds with a Dirichlet prior; why not raw frequency? (corrects for words common everywhere and for small counts; z-score)
4. Why is a constant sentence so strong on BLEU? (A19, D2)
5. What is CIDEr's IDF computed over? (all reference sentences)
6. Explain the kNN rewrite baseline and why best k was the largest (converges on consensus sentences)
7. What does the oracle show? (D3)
8. Why spaCy for analysis but WordPiece for the model? (A15)
9. What gender and ethnicity findings matter for the FYP? (2.85 ratio, 48 ethnicity mentions; SRS REQ-CAP-10 filter)
10. How did you prevent leakage between splits? (B1)

## Muhammad Umar (2023535): evidence retrieval, web application and API

**60-second answer.** "I built the retrieval layer: our own BM25, TF-IDF, LSA and two SIF sentence encoders, all fitted on training text and tuned on validation. Because operators and the captioner write differently, I designed an aligned dual encoder trained with a symmetric InfoNCE loss; it is the best single method on generated captions. I ran four experiments: E2 indexes the same windows with human and generated captions, giving MRR 51.1 against 9.1, which isolates the cost of caption errors; E1, E3 and E4 test the full archive, operator-style queries and camera and time filters, which raise MRR 11 to 17 times. I used bootstrap intervals and randomisation tests. I built the search engine, the query parser, and the Flask web app with the versioned API mapped to our SRS."

**Files to know:** `bm25.py`, `encoders.py`, `align.py`, `fusion.py`, `benchmark.py`, `engine.py`, `query_parser.py`, `webapp/app.py`.

**Expect:**

1. Write BM25 and explain k1 and b. (Part 7, B24)
2. How did you verify your BM25? (against `rank_bm25` and a hand-computed score in tests)
3. Explain InfoNCE and in-batch negatives; what does temperature do? (A22)
4. Why is BM25 best on human captions but weak on generated ones? (shared exact words with human sentences; generated captions lack the query's event words)
5. Why RRF and not score averaging? (no calibration; convex combination's tuned BM25 weight was 0)
6. How do you know the difference is significant? (paired randomisation, 5,000 permutations; bootstrap CIs)
7. What does E2 isolate and why is it fair? (D7)
8. Show how "at night on camera 3" becomes filters. (B26)
9. Map one API endpoint to an SRS requirement and show its error format. (`/api/v1/search`; SRS error object with code, message, request_id, retryable; 422 when not processable)
10. Why did your own trained captions retrieve worse? (D6)

## Questions any of you may get about a teammate

* Omer: what is the shape of the joint sequence? (306 x 768) What is trigram blocking?
* Zain: what does CIDEr reward? Why is the mode caption used?
* Umar: what is MRR? What did the camera filter do?

---

# Part 15. Answering well

* Start with a one-line answer, then the evidence. "Beam 3. On validation it gave the highest CIDEr, 15.2, and we fixed that before decoding test."
* Use the right words: tokens, embeddings, attention mask, logits, masked language modelling, checkpoint, validation, held-out test, significance.
* Do not overclaim. Ours is a **constrained reproduction** (frozen encoder, six epochs, one seed), not the paper's model.
* Unknown question: "I'm not sure. My reasoning is ... I would test it by ..." Then stop.
* If the demo breaks: say what you are checking and why. Then use the backup: the terminal output saved in the report's appendix, or the Evaluation page.

**Night-before checklist.** `python uca.py check` all PASS; `python uca.py test` 43 passed; phone clips in `D:\demo\`; web app starts; every command in Part 12 run once; each member has said their 60-second answer aloud twice; each member can find their three most important functions without searching.
