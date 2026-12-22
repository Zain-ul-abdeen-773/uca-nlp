"""Walk ONE UCA event through the whole pipeline and print every stage
(live demo: data and preprocessing, tensor shapes, loss, prediction).

  python scripts/demo_pipeline.py                         # a test event with prepared frames
  python scripts/demo_pipeline.py --event Fighting043_x264__01
  python scripts/demo_pipeline.py --event Fighting043_x264__01 --seed 7   # different masking
  python scripts/demo_pipeline.py --mask_prob 0.15                         # BERT's original masking rate

Stages: 1 annotation -> 2 frames -> 3 WordPiece tokens -> 4 masked-LM training input
-> 5 forward pass with the shape of every tensor -> 6 loss and masked-word predictions
-> 7 generated caption against the human sentence.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from survnlp.data import load_events  # noqa: E402
from survnlp.captioning.swinbert.dataset import MEAN, STD  # noqa: E402
from survnlp.captioning.swinbert.model import mask_tokens  # noqa: E402
from survnlp.captioning.swinbert.prepare_frames import event_file, from_grid  # noqa: E402
from survnlp.console import banner, out, spinner, stage  # noqa: E402


def rule(title):
    n, _, rest = title.partition(". ")
    stage(n, 7, rest) if n.isdigit() else stage("", None, title)


def shape(t):
    return "x".join(str(s) for s in t.shape)


def load_frames(frames_dir: Path, event, n, size):
    import cv2
    f = event_file(frames_dir, event.event_id)
    grid = cv2.imread(str(f), cv2.IMREAD_COLOR)
    fr = from_grid(cv2.cvtColor(grid, cv2.COLOR_BGR2RGB), n, size)            # T, H, W, 3 uint8
    v = torch.from_numpy(fr).permute(3, 0, 1, 2).float() / 255.0                # 3, T, H, W in [0, 1]
    return f, grid, fr, (v - MEAN) / STD


def run(model, tok, event, video, max_len=50, seed=0, out_dir: Path | None = None, grid=None, grid_file=None):
    device = next(model.parameters()).device
    cfg = model.cfg

    rule("1. Annotation (UCA, test split: never used for training)")
    out(f"event id   : {event.event_id}")
    out(f"video      : {event.video}.mp4   class: {event.crime_class}")
    out(f"window     : {event.start:.1f} s to {event.end:.1f} s ({event.end - event.start:.1f} s)")
    out(f"sentence   : {event.text}")
    if event.gen_window:
        out(f"released SwinBERT snippet captions in this window: {len(event.gen_window)}, e.g.")
        for c in event.gen_window[:3]:
            out(f"             - {c}")

    rule("2. Frames: 32 frames spread evenly over the window")
    if grid_file:
        out(f"frame grid : {grid_file}  ({grid.shape[1]}x{grid.shape[0]} px = 8 columns x 4 rows of 224x224)")
    if out_dir is not None and grid is not None:
        import cv2
        out_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_dir / f"{event.event_id}_frames.jpg"), grid)
        out(f"saved copy : {out_dir / (event.event_id + '_frames.jpg')}")
    out(f"tensor     : {shape(video)}  (channels x frames x height x width), "
          f"normalised with Kinetics mean {[round(x, 3) for x in MEAN.flatten().tolist()]} "
          f"and std {[round(x, 3) for x in STD.flatten().tolist()]}")
    out(f"value range: {video.min():.2f} to {video.max():.2f}")

    rule(f"3. Tokenization (BERT WordPiece, uncased, padded to {max_len})")
    enc = tok(event.text, max_length=max_len, truncation=True, padding="max_length", return_tensors="pt")
    ids, valid = enc["input_ids"], enc["attention_mask"]
    n = int(valid.sum())
    toks = tok.convert_ids_to_tokens(ids[0, :n].tolist())
    out(f"tokens ({n}, incl. [CLS] and [SEP]): {toks}")
    out(f"input ids  : {ids[0, :n].tolist()}")
    out(f"padding    : {max_len - n} x [PAD] (id {tok.pad_token_id}); attention mask = {n} ones then {max_len - n} zeros")
    out(f"tensors    : input_ids {shape(ids)}, attention_mask {shape(valid)}")

    rule("4. Masked-language-model training input (what the model learns from)")
    g = torch.Generator().manual_seed(seed)
    m_ids, labels = mask_tokens(ids, valid, tok, cfg.mask_prob, cfg.max_masked, g)
    shown = tok.convert_ids_to_tokens(m_ids[0, :n].tolist())
    out(f"masking    : {cfg.mask_prob:.0%} of caption tokens (at most {cfg.max_masked}); "
          f"80% -> [MASK], 10% -> random word, 10% unchanged")
    out(f"model sees : {' '.join(shown)}")
    tgt = (labels[0] != -100).nonzero().flatten().tolist()
    out(f"must predict at positions {tgt}: {tok.convert_ids_to_tokens(labels[0, tgt].tolist())}")

    rule("5. Forward pass: shape of every tensor")
    shapes = {}
    hooks = [model.video.register_forward_hook(lambda m, i, o: shapes.__setitem__("video_tokens", o.shape)),
             model.v_proj.register_forward_hook(lambda m, i, o: shapes.__setitem__("v_proj", o.shape))]
    model.eval()
    with torch.no_grad(), torch.autocast(device.type, enabled=device.type == "cuda"):
        vb = video[None].to(device)
        x = model.video.pos_drop(model.video.patch_embed(vb))
        swin = model.video.norm(model.video.features(x))
        vid = model.encode_video(vb)
        emb = model.bert.bert.embeddings(input_ids=m_ids.to(device))
        bias = model.attention_bias(valid.float().to(device))
        h = model.forward_hidden(m_ids.to(device), valid.to(device), vid)
        logits = model.bert.cls(h)
        losses = model(m_ids.to(device), valid.to(device), labels.to(device), video=vb)
    for hk in hooks:
        hk.remove()
    Lt, Nv = ids.shape[1], vid.shape[1]
    out(f"video input                      {shape(vb)}")
    out(f"Video Swin features              {shape(swin)}  (batch, time {vb.shape[2]}/2, "
          f"{swin.shape[2]}x{swin.shape[3]} grid, {swin.shape[4]} channels)")
    out(f"pooled + flattened video tokens  {'x'.join(map(str, shapes['video_tokens']))}  "
          f"({cfg.video_token_pool}x{cfg.video_token_pool} average pooling)")
    out(f"projected to BERT width (+pos)   {shape(vid)}")
    out(f"caption token embeddings         {shape(emb)}")
    out(f"joint sequence                   1x{Lt + Nv}x{emb.shape[-1]}  ({Lt} text + {Nv} video tokens)")
    out(f"attention mask (additive bias)   {shape(bias)}  text->text causal, text->video full, "
          f"video->video learned sparse")
    out(f"BERT output (text positions)     {shape(h)}")
    out(f"vocabulary logits                {shape(logits)}  (one score per WordPiece for each position)")
    if model.sparse_logits is not None:
        keep = torch.sigmoid(model.sparse_logits)
        out(f"sparse video mask                {shape(keep)}, mean keep weight {keep.mean():.3f}, "
              f"share above 0.5: {(keep > 0.5).float().mean():.1%}")

    rule("6. Loss and masked-word predictions")
    out(f"MLM cross-entropy {float(losses['mlm']):.3f}   sparsity {float(losses['sparsity']):.3f}   "
          f"total = MLM + {cfg.sparse_lambda} x sparsity = {float(losses['loss']):.3f}")
    probs = logits[0].float().softmax(-1)
    for p in tgt:
        top = probs[p].topk(3)
        cand = ", ".join(f"{t} {v:.2f}" for t, v in zip(tok.convert_ids_to_tokens(top.indices.tolist()), top.values.tolist()))
        out(f"  position {p:>2}: true '{tok.convert_ids_to_tokens([int(labels[0, p])])[0]}'  -> top 3: {cand}")

    rule("7. Generated caption (autoregressive, [MASK] appended and predicted word by word)")
    for name, gen in (("greedy", dict(beams=1, no_repeat_ngram=0)),
                      ("beam 3, no repeated trigrams", dict(beams=3, no_repeat_ngram=3))):
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            (text, lp), = model.generate(tok, video=vb, return_scores=True, **gen)
        out(f"  {name:<30} {text}   (mean log-prob per word {lp:.2f})")
    out(f"  {'human reference':<30} {event.text}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--event", default="", help="UCA event id, e.g. Fighting043_x264__01 (default: first test event with frames)")
    ap.add_argument("--frames", default="D:/uca_frames")
    ap.add_argument("--ckpt", default=str(ROOT / "runs" / "swinbert_frozenB" / "best.pt"))
    ap.add_argument("--seed", type=int, default=0, help="seed for the masking example")
    ap.add_argument("--mask_prob", type=float, default=None, help="override the masking rate (training used 0.5)")
    ap.add_argument("--out", default=str(ROOT / "runs" / "demo"))
    a = ap.parse_args(argv)

    sys.path.insert(0, str(ROOT / "scripts"))
    from caption_video import load_model
    frames = Path(a.frames)
    ev = {e.event_id: e for e in load_events("test")}
    if a.event:
        if a.event not in ev:
            raise SystemExit(f"{a.event} is not a UCA test event")
        event = ev[a.event]
    else:
        event = next((e for e in ev.values() if event_file(frames, e.event_id).exists()), None)
        if event is None:
            raise SystemExit(f"No prepared frames found under {frames}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    banner("SwinBERT pipeline walk-through", f"Event {event.event_id}  |  checkpoint {Path(a.ckpt).name}  |  device {device}")
    with spinner("Loading the trained model"):
        model, tok = load_model(a.ckpt, device)
    if a.mask_prob is not None:
        model.cfg.mask_prob = a.mask_prob
    gf, grid, _, video = load_frames(frames, event, model.cfg.num_frames, model.cfg.img_size)
    run(model, tok, event, video, model.cfg.max_text_len, a.seed, Path(a.out), grid, gf)


if __name__ == "__main__":
    main()
