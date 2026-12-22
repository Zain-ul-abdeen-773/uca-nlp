"""The two viva demo scripts run end to end (tiny model, CPU, no downloads)."""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from test_swinbert import _setup  # noqa: E402
from survnlp.captioning.swinbert.model import SwinBERT  # noqa: E402


def _tiny():
    tok, events, cfg = _setup()
    torch.manual_seed(0)
    return SwinBERT(cfg, tok).eval(), tok, events, cfg


def test_caption_new_video(tmp_path):
    import cv2
    import caption_video as cv
    model, tok, _, cfg = _tiny()
    path = tmp_path / "unseen.avi"
    wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (96, 72))
    for i in range(40):
        wr.write(np.full((72, 96, 3), (i * 6) % 255, np.uint8))
    wr.release()
    cap = cv2.VideoCapture(str(path))
    video, grid = cv.clip_tensor(cap, 10.0, 40, 0.0, 4.0, n=cfg.num_frames, size=cfg.img_size)
    assert tuple(video.shape) == (3, cfg.num_frames, cfg.img_size, cfg.img_size)
    assert grid.shape[1] == 8 * cfg.img_size
    text, lp = cv.caption(model, tok, video, torch.device("cpu"), beams=2, no_repeat_ngram=3)
    assert isinstance(text, str) and lp <= 0


def test_demo_pipeline_runs(capsys):
    import demo_pipeline as dp
    model, tok, events, cfg = _tiny()
    from survnlp.data import load_events
    ev = load_events("test")[0]
    video = torch.randn(3, cfg.num_frames, cfg.img_size, cfg.img_size)
    dp.run(model, tok, ev, video, cfg.max_text_len, seed=1)
    out = capsys.readouterr().out
    for stage in ("Step 1 of 7  Annotation", "Step 3 of 7  Tokenization", "Step 4 of 7  Masked-language-model",
                  "Step 5 of 7  Forward pass", "Step 6 of 7  Loss", "Step 7 of 7  Generated caption"):
        assert stage in out
    assert "joint sequence" in out and "vocabulary logits" in out
