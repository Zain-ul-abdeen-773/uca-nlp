"""Train / evaluate the SwinBERT re-implementation on UCA event clips.

GPU usage (constrained reproduction on one 16 GB GPU, e.g. Kaggle T4/P100):
    python -m survnlp.captioning.swinbert.train --video_root /data/UCF_Crimes/Videos \
        --out runs/swinbert_uca --epochs 10 --batch_size 6 --num_frames 32 --fp16 \
        --freeze_video --video_token_pool 2

From prepared frames (recommended when disk space is short; see prepare_frames.py):
    python -m survnlp.captioning.swinbert.train --frames_dir D:/uca_frames --out runs/swinbert_uca \
        --freeze_video --video_token_pool 2 --fp16

Full end-to-end (as the paper; needs >= 32 GB GPU memory):
    python -m survnlp.captioning.swinbert.train --video_root ... --epochs 40 --batch_size 8 --fp16

CPU smoke test (random clips, tiny model, no downloads):
    python -m survnlp.captioning.swinbert.train --smoke_test
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ...data import load_events
from ..metrics import coco_scores
from .dataset import FrameCacheDataset, SyntheticClipDataset, UCAClipDataset, build_local_tokenizer, collate
from .model import SwinBERT, SwinBertConfig, mask_tokens


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--video_root", type=str, default="", help="folder with UCF-Crime mp4 files (searched recursively)")
    p.add_argument("--frames_dir", type=str, default="", help="frames prepared by prepare_frames.py (used instead of videos)")
    p.add_argument("--out", type=str, default="runs/swinbert_uca")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=6)
    p.add_argument("--grad_accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--backbone_lr_mult", type=float, default=0.05)
    p.add_argument("--weight_decay", type=float, default=0.05)
    p.add_argument("--warmup_frac", type=float, default=0.1)
    p.add_argument("--backbone", default="swin3d_b", choices=["swin3d_t", "swin3d_s", "swin3d_b"])
    p.add_argument("--num_frames", type=int, default=32)
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--max_text_len", type=int, default=50)
    p.add_argument("--sparse_lambda", type=float, default=0.5)
    p.add_argument("--no_sparse_mask", action="store_true")
    p.add_argument("--freeze_video", action="store_true")
    p.add_argument("--video_token_pool", type=int, default=1)
    p.add_argument("--train_fraction", type=float, default=1.0, help="use a subset of training events")
    p.add_argument("--max_eval", type=int, default=0, help="cap number of val events per evaluation (0 = all)")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--fp16", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval_only", type=str, default="", help="path to checkpoint; run inference only")
    p.add_argument("--eval_split", default="test", choices=["val", "test"], help="split for --eval_only")
    p.add_argument("--beams", type=int, default=1, help="beam size for --eval_only (1 = greedy)")
    p.add_argument("--no_repeat_ngram", type=int, default=0, help="forbid repeated n-grams (0 = off)")
    p.add_argument("--length_penalty", type=float, default=1.0)
    p.add_argument("--tag", default="", help="suffix for the --eval_only output file")
    p.add_argument("--smoke_test", action="store_true")
    return p.parse_args(argv)


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def evaluate(model, loader, tok, device, fp16=False, limit=0, **gen):
    model.eval()
    hyps, refs, n = {}, {}, 0
    for batch in loader:
        with torch.autocast(device.type, enabled=fp16 and device.type == "cuda"):
            out = model.generate(tok, video=batch["video"].to(device), **gen)
        for eid, h, r in zip(batch["event_id"], out, batch["ref"]):
            hyps[eid], refs[eid] = h, [r]
        n += len(out)
        if limit and n >= limit:
            break
    model.train()
    return coco_scores(refs, hyps, meteor=True), hyps


def main(argv=None):
    a = parse_args(argv)
    seed_all(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr, va, te = load_events("train"), load_events("val"), load_events("test")

    if a.smoke_test:
        tok = build_local_tokenizer([e.text for e in tr])
        cfg = SwinBertConfig(tiny=True, num_frames=8, img_size=64, max_text_len=24, max_masked=8)
        tr, va, te = tr[:16], va[:4], te[:4]
        mk = lambda ev: SyntheticClipDataset(ev, tok, 8, 64, 24)
        a.epochs, a.batch_size, a.num_workers = 1, 4, 0
    else:
        from transformers import BertTokenizerFast
        tok = BertTokenizerFast.from_pretrained("bert-base-uncased")
        cfg = SwinBertConfig(backbone=a.backbone, num_frames=a.num_frames, img_size=a.img_size, max_text_len=a.max_text_len,
                             sparse_mask=not a.no_sparse_mask, sparse_lambda=a.sparse_lambda,
                             freeze_video=a.freeze_video, video_token_pool=a.video_token_pool)
        if a.train_fraction < 1.0:
            rng = random.Random(a.seed)
            tr = rng.sample(list(tr), int(len(tr) * a.train_fraction))
        if a.frames_dir:
            mk = lambda ev: FrameCacheDataset(ev, a.frames_dir, tok, a.num_frames, a.img_size, a.max_text_len)
        elif a.video_root:
            mk = lambda ev: UCAClipDataset(ev, a.video_root, tok, a.num_frames, a.img_size, a.max_text_len)
        else:
            raise SystemExit("Give --frames_dir (prepared frames) or --video_root (UCF-Crime videos).")

    model = SwinBERT(cfg, tok).to(device)
    print(f"video tokens: {model.n_vid}; params: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")
    dl = lambda ds, sh: DataLoader(ds, batch_size=a.batch_size, shuffle=sh, num_workers=a.num_workers,
                                   collate_fn=collate, drop_last=sh, pin_memory=device.type == "cuda")

    if a.eval_only:
        model.load_state_dict(torch.load(a.eval_only, map_location=device))
        gen = {"beams": a.beams, "no_repeat_ngram": a.no_repeat_ngram, "length_penalty": a.length_penalty}
        events = te if a.eval_split == "test" else va
        limit = a.max_eval if a.eval_split == "val" else 0
        t0 = time.time()
        sc, hyps = evaluate(model, dl(mk(events), False), tok, device, a.fp16, limit, **gen)
        name = f"{a.eval_split}_predictions{('_' + a.tag) if a.tag else ''}.json"
        json.dump({a.eval_split: sc, "decoding": gen, "minutes": round((time.time() - t0) / 60, 1),
                   "predictions": hyps}, open(out / name, "w"), indent=1)
        print(a.eval_split.upper(), gen, sc)
        return sc

    train_loader, val_loader = dl(mk(tr), True), dl(mk(va), False)
    bb = [p for n, p in model.named_parameters() if n.startswith("video.") and p.requires_grad]
    rest = [p for n, p in model.named_parameters() if not n.startswith("video.") and p.requires_grad]
    groups = [{"params": rest, "lr": a.lr}] + ([{"params": bb, "lr": a.lr * a.backbone_lr_mult}] if bb else [])
    opt = torch.optim.AdamW(groups, weight_decay=a.weight_decay)
    steps = max(1, a.epochs * len(train_loader) // a.grad_accum)
    warm = int(a.warmup_frac * steps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / max(1, warm) if s < warm else
                                              max(0.0, (steps - s) / max(1, steps - warm)))
    scaler = torch.amp.GradScaler(enabled=a.fp16 and device.type == "cuda")
    log, best, step = [], -1.0, 0
    for ep in range(a.epochs):
        t0 = time.time()
        for i, batch in enumerate(train_loader):
            ids, labels = mask_tokens(batch["input_ids"], batch["text_valid"], tok, cfg.mask_prob, cfg.max_masked)
            with torch.autocast(device.type, enabled=a.fp16 and device.type == "cuda"):
                losses = model(ids.to(device), batch["text_valid"].to(device), labels.to(device),
                               video=batch["video"].to(device))
            scaler.scale(losses["loss"] / a.grad_accum).backward()
            if (i + 1) % a.grad_accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
                step += 1
            if i % 50 == 0:
                print(f"ep {ep} it {i}/{len(train_loader)} loss {losses['loss'].item():.3f} "
                      f"mlm {losses['mlm'].item():.3f} sparse {losses['sparsity'].item():.3f}")
        sc, _ = evaluate(model, val_loader, tok, device, a.fp16, a.max_eval)
        log.append({"epoch": ep, "val": sc, "minutes": round((time.time() - t0) / 60, 1)})
        print("VAL", log[-1])
        if sc["CIDEr"] > best or math.isnan(best):
            best = sc["CIDEr"]
            torch.save(model.state_dict(), out / "best.pt")
        json.dump({"args": vars(a), "log": log}, open(out / "train_log.json", "w"), indent=1)

    model.load_state_dict(torch.load(out / "best.pt", map_location=device))
    sc, hyps = evaluate(model, dl(mk(te), False), tok, device, a.fp16)
    json.dump({"test": sc, "predictions": hyps, "args": vars(a)}, open(out / "test_predictions.json", "w"), indent=1)
    print("TEST", sc)
    return sc


if __name__ == "__main__":
    main()
