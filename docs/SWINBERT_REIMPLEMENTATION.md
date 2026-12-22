# SwinBERT re-implementation

Code: `src/survnlp/captioning/swinbert/` (model, dataset, train). Notebook: `notebooks/swinbert_uca_gpu.ipynb`.

## What follows the paper (Lin et al., CVPR 2022)

| Component | SwinBERT paper | This implementation |
|---|---|---|
| Video encoder | Video Swin Transformer, raw frames in | torchvision `swin3d_b` (default), `swin3d_s` or `swin3d_t`, Kinetics weights |
| Input | 32 frames at 224 x 224 | same (`--num_frames 32 --img_size 224`) |
| Video tokens | T/2 x H/32 x W/32 = 16 x 7 x 7 = 784 | same; checked in code (784 x 1024 for Swin-B) |
| Multimodal transformer | BERT-base, [text ; video] sequence | `BertForMaskedLM` (bert-base-uncased); video tokens projected to 768 + learned position and type embeddings |
| Attention | text: causal over text, full over video; video: video only | same, built as an additive (B, 1, L, L) mask |
| Learnable sparse attention | sigmoid(V x V parameter) on video-video attention, L1 sparsity loss | same; `--sparse_lambda` (default 0.5); `--no_sparse_mask` for the ablation |
| Objective | masked language modelling on caption tokens | same; 80/10/10 masking, `mask_prob` 0.5, at most 25 masked tokens |
| Decoding | autoregressive with an appended [MASK] | same, greedy |
| Optimiser | AdamW, linear warm-up and decay, smaller backbone LR | same; backbone LR x 0.05 |

## Differences, stated plainly

* Modern stack (PyTorch 2, torchvision Swin3D, transformers 5) instead of the original Docker / DeepSpeed / apex setup. Kinetics checkpoints differ from the paper's (torchvision ships Kinetics-400 weights).
* Greedy decoding only (no beam search).
* A constrained mode for one 16 GB GPU: `--freeze_video` keeps the backbone fixed (and in eval mode) and `--video_token_pool 2` average-pools 7 x 7 to 4 x 4 tokens per time step (256 tokens). Results from this mode must be reported as a constrained reproduction.
* Frames are decoded with OpenCV inside each event window; the official code uses pre-extracted frames in TSV files.

## Verification done without a GPU

`tests/test_swinbert.py`, run on CPU with a tiny configuration:

1. The attention mask has the required structure: no text-to-future-text, text sees all video, video never sees text, video-video entries are soft.
2. A frozen backbone gives identical features on repeated passes (it stays in eval mode). This test exists because an early version left stochastic depth active in the frozen backbone, which made the video signal too noisy to learn from.
3. Overfit test: on four clips with distinct videos and distinct captions, the model learns to generate at least three of the four captions exactly from the video. This shows that the masked-LM objective, the mask and the [MASK]-append decoder work together and that captions are conditioned on the video, not memorised from text alone.

No UCA training run was possible in the build environment (no GPU, and the UCF-Crime videos are not reachable from it). The released SwinBERT captions from the UCA authors were evaluated instead (`results/tables/captioning_test.csv`).
