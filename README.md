# Surveillance video-and-language understanding on UCA

NLP course project (GIKI) implementing **"Towards Surveillance Video-and-Language Understanding: New Dataset, Baselines, and Challenges"** (Yuan et al., CVPR 2024), with a caption-based evidence retrieval layer for the RTSAD final-year project (Tier 3).

Team: Omer Khan (2023578), Muhammad Umar (2023535), Zain Ul Abdeen (2023773).

## What is in here

| Proposal step | Implementation | Output |
|---|---|---|
| 1. Language analysis of UCA | `src/survnlp/analysis.py` (spaCy POS/lemmas, log-odds with Dirichlet prior, Zipf, gender and ethnicity terms, anomaly vocabulary, embedding probe, t-SNE) | `results/tables/corpus_stats.csv` and 8 more tables, 6 figures |
| 2. Captioning | `captioning/eval_generated.py`: official COCO metrics on the SwinBERT captions released with UCA, blind baselines, kNN rewriting, oracle bound. `captioning/swinbert/`: SwinBERT re-implementation (Video Swin-B + BERT, learnable sparse attention, MLM), **trained on all 23,542 events on an RTX 4070 Super**, with beam search and trigram blocking | `results/tables/captioning_*.csv`, `results/tables/swinbert_*.csv`, `results/own_captions/` |
| 3. Retrieval layer | `retrieval/`: own BM25, TF-IDF, LSA, SIF-GloVe, SIF-Word2Vec, **aligned dual encoder (InfoNCE, ours)**, RRF and convex fusion; tuned on val, tested once; bootstrap CIs and randomization tests | `results/tables/retrieval_*.csv` |
| 4. Link to the FYP | `retrieval/engine.py`, `webapp/`: search UI + `/api/v1` matching SRS v1.2 (filters from language, fallback mode, 422s, cursor paging); search over released, human or **our own** captions; 32-frame event player | web app |
| 5. Error analysis and report | `retrieval/error_analysis.py`, `docs/report/` (PDF and LaTeX source) | report |

## Quick start

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -m spacy download en_core_web_lg      # 560 MB; GloVe-style vectors for SIF-GloVe
bash scripts/get_data.sh                      # UCA annotations from the official GitHub repo (already included in the zip)
python scripts/run_all.py                     # every table and figure, about 25 minutes on 2 CPU cores
python webapp/app.py                          # http://127.0.0.1:5000
python uca.py test                            # 43 tests, grouped by component
```

Java 8+ must be on PATH for METEOR and the PTB tokenizer (pycocoevalcap).

The web app needs only `data/processed/retrieval_models.pkl` (created by the retrieval step) and the UCA annotations. It still serves filter search if the## One command for every demo step (Windows, in the `uca` environment)

```powershell
cd D:\uca-nlp
python uca.py check   --frames D:\uca_frames          # environment, GPU, data, checkpoint, frames
python uca.py test                                   # 43 tests in a table, grouped by member
python uca.py results                                # training, decoding and test results
python uca.py pipeline --event Fighting043_x264__01  # one event: frames, tokens, masking, shapes, loss, caption
python uca.py caption  --video D:\demo\clip1.mp4 --compare
python uca.py serve    --frames D:\uca_frames --open  # web app at http://127.0.0.1:5000
python uca.py demo     --video D:\demo\clip1.mp4 --frames D:\uca_frames   # all of the above, in order
```

`uca.py` sets up the paths itself (no `PYTHONPATH` needed) and prints every step as a numbered stage with timings, tables and progress bars (`pip install rich`).

## The web app

Pages: **Search evidence** (description + camera/time/score filters; search the released SwinBERT captions, our trained SwinBERT, your uploaded videos, or the human captions), **Caption a video** (upload any video; it is captioned window by window with our trained model, played back with the captions over the picture, and becomes searchable), **Evaluation**, **Language analysis**, **API** and **Team** (individual contributions).

Uploads are stored in `runs\uploads` and captioned one at a time on the GPU. The model loads in the background when the app starts. `--frames` is optional: with the frame folder made by `prepare_frames`, evidence records get a frame player and search results show thumbnails.

The older entry points still work: `python webapp/app.py --frames D:\uca_frames`, `python scripts/demo_pipeline.py`, `python scripts/caption_video.py --video ...` (set `$env:PYTHONPATH = "src"` first).

ification exercises.

## Training SwinBERT with little disk space

The full UCF-Crime zip is ~96 GB. Download it in parts (official Dropbox link on the UCF-Crime page). For each downloaded part run

```bash
python -m survnlp.captioning.swinbert.prepare_frames --zip D:/Anomaly-Videos-Part-1.zip --out D:/uca_frames --delete_after
```

It reads the videos straight from the zip (no extraction), saves 32 frames per UCA event as one 4 x 8 JPEG grid (about 10 GB for all events), and deletes the zip once every UCA video in it is prepared (a zip with unreadable videos is kept). `--video_root <folder>` works the same for extracted videos, deleting each processed video. `--status` reports how many videos are still missing. Train with `--frames_dir D:/uca_frames` instead of `--video_root`:

```bash
python -u -m survnlp.captioning.swinbert.train --frames_dir D:/uca_frames --out runs/swinbert_frozenB \
    --backbone swin3d_b --freeze_video --video_token_pool 2 --num_frames 32 --epochs 6 --batch_size 8 \
    --fp16 --num_workers 4 --max_eval 600
# decoding study on a saved checkpoint
python -u -m survnlp.captioning.swinbert.train ... --eval_only runs/swinbert_frozenB/best.pt \
    --eval_split val --max_eval 600 --beams 3 --no_repeat_ngram 3 --tag b3_nr3
```

Our run (RTX 4070 Super, 22 min per epoch) is documented in the report, Section 5.4 and Appendix A; its logs and predictions are in `results/own_captions/`, and `scripts/retrieval_own_captions.py` re-runs retrieval with them.

## Headline results (UCA test split)

* Released SwinBERT captions, aggregated per event: CIDEr 20.3 (paper, clip protocol: 25.29). A blind per-class caption that never sees the video scores CIDEr 23.0, and a single constant sentence beats SwinBERT on BLEU-1, BLEU-4 and METEOR.
* Generated captions use 248 word types against 1,699 in human sentences and repeat an anomaly word from the reference (hit, fire, gun...) in 3.9% of the cases where the reference has one.
* Same queries over the same time windows: BM25 MRR 51.1 with a human-caption index, 9.1 with the SwinBERT-caption index. Captioning, not ranking, is the bottleneck.
* Our aligned dual encoder lifts the generated index: event-level MRR 2.05 vs 1.15 for BM25 (p < 0.001), video-level MRR 12.3 vs 9.1; RRF(BM25 + aligned) is best at 12.8.
* Our own SwinBERT (frozen Video Swin-B, 2 h 15 min on an RTX 4070 Super): test BLEU-1 28.7 (paper 25.0), CIDEr 15.8 with beam 3 and trigram blocking (13.9 greedy). Its captions collapse onto 264-322 templates, so they retrieve worse than the released ones (E2 MRR about 6 vs 9).

Exact numbers are in `results/`; the report explains the protocol and limits.

## Layout

```
src/survnlp/            data.py, text.py, analysis.py, viz.py
  captioning/           metrics.py, eval_generated.py, swinbert/{model,dataset,train,prepare_frames}.py
  retrieval/            bm25.py, encoders.py, align.py, fusion.py, metrics.py,
                        query_parser.py, engine.py, uca100.py, benchmark.py
webapp/                 app.py, templates/, static/, openapi.json
scripts/                run_all.py, get_data.sh, retrieval_own_captions.py, caption_video.py, demo_pipeline.py
notebooks/              swinbert_uca_gpu.ipynb (Kaggle / Colab)
data/raw/uca/           official UCA annotations + released SwinBERT snippet captions
data/queries/           UCA-100 query set (provisional, see docs/QUERY_GUIDELINES.md)
results/                tables/, figures/, json/, own_captions/ (our model's logs and predictions)
docs/                   VIVA_GUIDE.md, SWINBERT_REIMPLEMENTATION.md, QUERY_GUIDELINES.md, FYP_INTEGRATION.md, report/
tests/                  test_retrieval.py, test_webapp.py, test_swinbert.py, test_prepare_frames.py, test_demo_scripts.py
```

## Honest limits

* Our SwinBERT was trained once (one seed) with the video encoder frozen; the published model fine-tunes it end to end.
* The released captions are per 16-frame snippet; event-level scores aggregate them and are not the paper's clip protocol.
* The UCA-100 queries were written from reference sentences, not footage; rewrite them before the final report.
* Camera, time and anomaly-score fields are synthetic. Sentence-BERT was not available offline; `SBERTEncoder` is wired in for machines with Hugging Face access.

## Sources

UCA dataset and released captions: https://github.com/Xuange923/Surveillance-Video-Understanding. UCF-Crime: Sultani et al., CVPR 2018. Public Sans font: SIL Open Font License (`webapp/static/fonts`).
