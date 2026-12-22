"""Caption a NEW video with our trained SwinBERT (live demo: inference on unseen input).

Examples (Windows, from D:\\uca-nlp, with $env:PYTHONPATH = "src"):

  # one caption for a whole short clip
  python scripts/caption_video.py --video D:\\demo\\clip1.mp4

  # one window of a longer video, all three decoding settings side by side
  python scripts/caption_video.py --video D:\\demo\\street.mp4 --start 5 --end 20 --compare

  # a caption every 8 seconds along the whole video (a searchable timeline)
  python scripts/caption_video.py --video D:\\demo\\street.mp4 --every 8 --out runs\\demo_timeline.json

The frames go through exactly the training preprocessing: 32 frames spread evenly
over the window, short side resized to 224 and centre-cropped, stored as the same
4 x 8 JPEG grid as in training, then normalised with the Kinetics mean and std.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from survnlp.captioning.swinbert.dataset import MEAN, STD  # noqa: E402
from survnlp.captioning.swinbert.prepare_frames import from_grid, sample_rgb, to_grid  # noqa: E402

SETTINGS = {"greedy": dict(beams=1, no_repeat_ngram=0),
            "greedy, no repeated trigrams": dict(beams=1, no_repeat_ngram=3),
            "beam 3, no repeated trigrams": dict(beams=3, no_repeat_ngram=3)}


def load_model(ckpt: str, device, backbone="swin3d_b", pool=2, num_frames=32, img_size=224, max_len=50):
    from transformers import BertTokenizerFast
    from survnlp.captioning.swinbert.model import SwinBERT, SwinBertConfig
    tok = BertTokenizerFast.from_pretrained("bert-base-uncased")
    cfg = SwinBertConfig(backbone=backbone, num_frames=num_frames, img_size=img_size, max_text_len=max_len,
                         freeze_video=True, video_token_pool=pool)
    model = SwinBERT(cfg, tok)
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    return model.to(device).eval(), tok


def clip_tensor(cap, fps, total, start, end, n=32, size=224, quality=90):
    """Frames of [start, end] seconds as a normalised (3, T, H, W) tensor, plus the grid image (BGR)."""
    import cv2
    grid = to_grid(sample_rgb(cap, fps, total, start, end, n, size))
    ok, buf = cv2.imencode(".jpg", grid, [cv2.IMWRITE_JPEG_QUALITY, quality])   # same JPEG step as training
    grid = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    fr = from_grid(cv2.cvtColor(grid, cv2.COLOR_BGR2RGB), n, size)
    v = torch.from_numpy(fr).permute(3, 0, 1, 2).float() / 255.0
    return (v - MEAN) / STD, grid


def caption(model, tok, video, device, **gen):
    with torch.autocast(device.type, enabled=device.type == "cuda"):
        (text, lp), = model.generate(tok, video=video[None].to(device), return_scores=True, **gen)
    return text, lp


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True, help="any video file OpenCV can read (mp4, avi, mov, ...)")
    ap.add_argument("--ckpt", default=str(ROOT / "runs" / "swinbert_frozenB" / "best.pt"))
    ap.add_argument("--start", type=float, default=0.0, help="window start in seconds")
    ap.add_argument("--end", type=float, default=None, help="window end in seconds (default: end of video)")
    ap.add_argument("--every", type=float, default=0, help="caption consecutive windows of this many seconds")
    ap.add_argument("--beams", type=int, default=3)
    ap.add_argument("--no_repeat_ngram", type=int, default=3)
    ap.add_argument("--compare", action="store_true", help="show greedy, greedy+blocking and beam 3 side by side")
    ap.add_argument("--save_grid", default="", help="save the 32 input frames as one image (e.g. runs\\demo_grid.jpg)")
    ap.add_argument("--out", default="", help="save all captions to this JSON file")
    a = ap.parse_args(argv)

    import cv2
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not Path(a.ckpt).exists():
        raise SystemExit(f"Checkpoint not found: {a.ckpt}")
    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {a.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    dur = total / fps
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    from survnlp.console import banner, kv, progress, spinner, status, table
    banner("Caption an unseen video with our trained SwinBERT", Path(a.video).name)
    kv([("video", f"{w}x{h}, {fps:.1f} fps, {dur:.1f} s ({total} frames)"),
        ("device", f"{device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else "")),
        ("checkpoint", a.ckpt)])
    with spinner("Loading the trained model"):
        model, tok = load_model(a.ckpt, device)
    kv([("parameters", f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f} M")])

    end = min(a.end, dur) if a.end else dur
    if a.every:
        windows = [(s, min(s + a.every, end)) for s in np.arange(a.start, end, a.every) if min(s + a.every, end) - s >= 1.0]
    else:
        windows = [(a.start, end)]
    settings = SETTINGS if a.compare else {f"beam {a.beams}, no-repeat {a.no_repeat_ngram}" if a.beams > 1 else
                                           f"greedy, no-repeat {a.no_repeat_ngram}":
                                           dict(beams=a.beams, no_repeat_ngram=a.no_repeat_ngram)}
    results, rows = [], []
    with progress(len(windows) * len(settings), "Captioning windows") as advance:
        for s, e in windows:
            video, grid = clip_tensor(cap, fps, total, s, e, n=model.cfg.num_frames, size=model.cfg.img_size)
            if a.save_grid and len(windows) == 1:
                cv2.imwrite(a.save_grid, grid)
            row = {"start_s": round(float(s), 1), "end_s": round(float(e), 1), "captions": {}}
            for name, gen in settings.items():
                t1 = time.time()
                text, lp = caption(model, tok, video, device, **gen)
                sec = time.time() - t1
                row["captions"][name] = {"text": text, "mean_log_prob": round(lp, 3), "seconds": round(sec, 2)}
                rows.append([f"{s:.1f}-{e:.1f} s"] + ([name] if len(settings) > 1 else []) +
                            [text, f"{np.exp(lp):.2f}", f"{sec:.2f}"])
                advance()
            results.append(row)
    cap.release()
    cols = [("Window", "right")] + (["Decoding"] if len(settings) > 1 else []) + ["Caption", ("Avg. word prob.", "right"), ("Seconds", "right")]
    table(cols, rows, title=f"{len(windows)} window(s), " + ", ".join(settings))
    if a.save_grid and len(windows) == 1:
        status("info", f"Saved the 32 input frames to {a.save_grid}")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump({"video": a.video, "fps": fps, "duration_s": dur, "windows": results}, open(a.out, "w"), indent=1)
        status("done", f"Saved {len(results)} window(s) to {a.out}")


if __name__ == "__main__":
    main()
