"""Datasets for SwinBERT training on UCA event clips.

UCAClipDataset reads UCF-Crime mp4 files (not redistributed with UCA; download
them separately) and samples `num_frames` frames uniformly inside each event's
[start, end] window, resized/centre-cropped to img_size and normalised with the
Kinetics statistics used by torchvision's Swin3D weights.
SyntheticClipDataset produces random clips for CPU smoke tests.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

MEAN = torch.tensor([0.43216, 0.394666, 0.37645]).view(3, 1, 1, 1)
STD = torch.tensor([0.22803, 0.22145, 0.216989]).view(3, 1, 1, 1)


def find_video(root: Path, video: str) -> Path | None:
    for cand in (root / f"{video}.mp4", *root.rglob(f"{video}.mp4")):
        if cand.exists():
            return cand
    return None


def sample_frames(path: Path, start: float, end: float, n: int, size: int) -> torch.Tensor:
    import cv2
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    f0, f1 = int(start * fps), max(int(end * fps), int(start * fps) + 1)
    f1 = min(f1, total - 1)
    idx = np.linspace(f0, max(f0, f1), n).round().astype(int)
    frames, last = [], None
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, fr = cap.read()
        if not ok:
            fr = last if last is not None else np.zeros((size, size, 3), np.uint8)
        last = fr
        h, w = fr.shape[:2]
        s = size / min(h, w)
        fr = cv2.resize(fr, (max(size, round(w * s)), max(size, round(h * s))), interpolation=cv2.INTER_AREA)
        h, w = fr.shape[:2]
        y, x = (h - size) // 2, (w - size) // 2
        frames.append(cv2.cvtColor(fr[y:y + size, x:x + size], cv2.COLOR_BGR2RGB))
    cap.release()
    v = torch.from_numpy(np.stack(frames)).permute(3, 0, 1, 2).float() / 255.0  # 3,T,H,W
    return (v - MEAN) / STD


class UCAClipDataset(Dataset):
    def __init__(self, events, video_root: str | Path, tokenizer, num_frames=32, img_size=224, max_len=50):
        self.root = Path(video_root)
        self.tok, self.n, self.size, self.max_len = tokenizer, num_frames, img_size, max_len
        self.paths = {}
        self.events = []
        for e in events:
            if e.video not in self.paths:
                self.paths[e.video] = find_video(self.root, e.video)
            if self.paths[e.video] is not None:
                self.events.append(e)
        missing = len({e.video for e in events}) - len({e.video for e in self.events})
        if missing:
            print(f"[UCAClipDataset] {missing} videos not found under {self.root}; their events are skipped")

    def __len__(self):
        return len(self.events)

    def __getitem__(self, i):
        e = self.events[i]
        video = sample_frames(self.paths[e.video], e.start, e.end, self.n, self.size)
        enc = self.tok(e.text, max_length=self.max_len, truncation=True, padding="max_length", return_tensors="pt")
        return {"video": video, "input_ids": enc["input_ids"][0], "text_valid": enc["attention_mask"][0],
                "event_id": e.event_id, "ref": e.text}


class FrameCacheDataset(UCAClipDataset):
    """Reads the 4 x 8 frame grids written by prepare_frames.py (no videos needed)."""

    def __init__(self, events, frames_dir: str | Path, tokenizer, num_frames=32, img_size=224, max_len=50):
        from .prepare_frames import event_file
        self.dir, self.tok, self.n, self.size, self.max_len = Path(frames_dir), tokenizer, num_frames, img_size, max_len
        self._file = event_file
        self.events = [e for e in events if event_file(self.dir, e.event_id).exists()]
        missing = len(events) - len(self.events)
        if missing:
            print(f"[FrameCacheDataset] {missing} of {len(events)} events have no prepared frames; they are skipped")

    def __getitem__(self, i):
        import cv2
        from .prepare_frames import from_grid
        e = self.events[i]
        grid = cv2.imread(str(self._file(self.dir, e.event_id)), cv2.IMREAD_COLOR)
        fr = from_grid(cv2.cvtColor(grid, cv2.COLOR_BGR2RGB), self.n, self.size)
        video = torch.from_numpy(fr).permute(3, 0, 1, 2).float() / 255.0
        video = (video - MEAN) / STD
        enc = self.tok(e.text, max_length=self.max_len, truncation=True, padding="max_length", return_tensors="pt")
        return {"video": video, "input_ids": enc["input_ids"][0], "text_valid": enc["attention_mask"][0],
                "event_id": e.event_id, "ref": e.text}


class SyntheticClipDataset(UCAClipDataset):
    """Random clips paired with real UCA captions (smoke tests only)."""

    def __init__(self, events, tokenizer, num_frames=8, img_size=64, max_len=24):
        self.events, self.tok, self.n, self.size, self.max_len = list(events), tokenizer, num_frames, img_size, max_len

    def __getitem__(self, i):
        e = self.events[i]
        g = torch.Generator().manual_seed(i)
        video = torch.randn(3, self.n, self.size, self.size, generator=g)
        enc = self.tok(e.text, max_length=self.max_len, truncation=True, padding="max_length", return_tensors="pt")
        return {"video": video, "input_ids": enc["input_ids"][0], "text_valid": enc["attention_mask"][0],
                "event_id": e.event_id, "ref": e.text}


def collate(batch):
    out = {k: torch.stack([b[k] for b in batch]) for k in ("video", "input_ids", "text_valid")}
    out["event_id"] = [b["event_id"] for b in batch]
    out["ref"] = [b["ref"] for b in batch]
    return out


def build_local_tokenizer(texts, min_freq: int = 2):
    """Word-level BERT-style tokenizer built from UCA text (offline fallback)."""
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors, trainers
    from transformers import PreTrainedTokenizerFast
    tk = Tokenizer(models.WordLevel(unk_token="[UNK]"))
    tk.normalizer = normalizers.Sequence([normalizers.NFD(), normalizers.Lowercase(), normalizers.StripAccents()])
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    tk.train_from_iterator(texts, trainers.WordLevelTrainer(min_frequency=min_freq,
                           special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]))
    tk.post_processor = processors.TemplateProcessing(single="[CLS] $A [SEP]",
                                                      special_tokens=[("[CLS]", tk.token_to_id("[CLS]")), ("[SEP]", tk.token_to_id("[SEP]"))])
    return PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="[UNK]", pad_token="[PAD]", cls_token="[CLS]",
                                   sep_token="[SEP]", mask_token="[MASK]")
