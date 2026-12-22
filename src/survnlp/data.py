"""UCA (UCF-Crime Annotation) data layer.

* Loads the official UCA JSON annotations (one entry per video with event
  timestamps and sentences) and the gender-neutral ("mask") text variant.
* Loads the snippet-level captions released by the UCA authors
  (`Experimental Files/MAD/ucf_captions_swin.txt`). These were produced by their
  UCA-trained SwinBERT model for every 16-frame snippet of every UCF-Crime video
  (about 1.875 captions per second at 30 fps) and were used in the paper's
  multimodal anomaly-detection experiment.
* Aligns those snippet captions to every annotated event window, which gives a
  *generated* caption for each event record. The human UCA sentence for the same
  window is an independent description written from the footage, so it can be
  used as a query against the generated-caption index without leakage.
* Attaches deterministic, clearly synthetic FYP-style metadata (camera_id,
  recorded_at, anomaly_score) so that metadata filtering can be exercised. UCA
  itself has no camera, wall-clock time or anomaly score.
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
from collections import Counter, OrderedDict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from typing import Iterable

from . import paths

SPLITS = ("train", "val", "test")
_SPLIT_FILE = {"train": "Train", "val": "Val", "test": "Test"}

CRIME_CLASSES = (
    "Abuse", "Arrest", "Arson", "Assault", "Burglary", "Explosion", "Fighting",
    "Normal", "RoadAccidents", "Robbery", "Shooting", "Shoplifting", "Stealing",
    "Vandalism",
)


def crime_class(video: str) -> str:
    """UCF-Crime class from the file stem, e.g. 'RoadAccidents012_x264' ->
    'RoadAccidents', 'Normal_Videos_015_x264' -> 'Normal'."""
    if video.lower().startswith("normal"):
        return "Normal"
    m = re.match(r"([A-Za-z]+?)\d", video)
    return m.group(1) if m else "Unknown"


def clean_text(s: str) -> str:
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    s = re.sub(r"\s+", " ", s).strip()
    return s


@lru_cache(maxsize=None)
def load_split(split: str) -> dict:
    """Raw UCA json for a split: {video: {duration, timestamps, sentences}}."""
    fn = paths.ANNOT_JSON / f"UCFCrime_{_SPLIT_FILE[split]}.json"
    with open(fn, encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=None)
def load_masked(split: str) -> dict[str, list[str]]:
    """Gender-neutral sentences, aligned 1:1 with the json sentences per video."""
    fn = paths.ANNOT_MASK / f"mask_UCFCrime_{_SPLIT_FILE[split]}.txt"
    out: "OrderedDict[str, list[str]]" = OrderedDict()
    with open(fn, encoding="utf-8") as f:
        for line in f:
            m = re.match(r"(\S+) (\S+) (\S+) ##(.*)", line.rstrip("\n"))
            if m:
                out.setdefault(m.group(1), []).append(clean_text(m.group(4)))
    return dict(out)


@lru_cache(maxsize=None)
def load_swin_captions() -> dict[str, list[str]]:
    """Snippet-level SwinBERT captions released with UCA, keyed by video stem.

    The file is JSON-lines; ~8% of lines use Python list syntax, so we fall back
    to ast.literal_eval for those."""
    out: dict[str, list[str]] = {}
    with open(paths.SWIN_CAPTIONS, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                obj = ast.literal_eval(line)
            for k, v in obj.items():
                out[k.split("/")[-1].replace(".mp4", "")] = [clean_text(c) for c in v]
    return out


def snippet_window(n_snippets: int, duration: float, i: int) -> tuple[float, float]:
    """Time span of snippet i when n snippets tile the video evenly (16 frames
    each, so duration / n is 16 / fps)."""
    step = duration / max(n_snippets, 1)
    return i * step, (i + 1) * step


def captions_in_window(caps: list[str], duration: float, start: float, end: float) -> list[str]:
    """Snippet captions overlapping [start, end], in temporal order. Falls back
    to the nearest snippet for windows shorter than one snippet."""
    n = len(caps)
    if n == 0:
        return []
    step = duration / n
    lo = max(0, int(start // step))
    hi = min(n - 1, int(max(end - 1e-6, start) // step))
    if hi < lo:
        lo = hi = min(n - 1, max(0, int(((start + end) / 2) // step)))
    return caps[lo:hi + 1]


def mode_caption(window_caps: list[str]) -> str:
    """Majority vote over snippet captions; ties go to the earliest."""
    if not window_caps:
        return ""
    counts = Counter(window_caps)
    best = max(counts.values())
    for c in window_caps:
        if counts[c] == best:
            return c
    return window_caps[0]


def unique_in_order(items: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(i for i in items if i))


# --------------------------------------------------------------------------
# Synthetic FYP metadata
# --------------------------------------------------------------------------
N_CAMERAS = 12
_BASE_TIME = datetime(2026, 11, 1, tzinfo=timezone.utc)


def _h(s: str) -> int:
    return int(hashlib.sha256(s.encode()).hexdigest(), 16)


def synthetic_metadata(video: str, start: float, cls: str) -> dict:
    """Deterministic stand-in for the FYP evidence fields (SRS OR-02/OR-03).

    camera_id   : CAM-01..CAM-12, fixed per video
    recorded_at : 2026-11-01 + (hash) days/hours + event start, UTC ISO 8601
    anomaly_score: normalised score per the SRS score contract (~1.0 = top of
                   normal); anomalous classes are drawn higher than Normal.
    These values are synthetic and are only used to exercise filtering."""
    h = _h(video)
    cam = f"CAM-{(h % N_CAMERAS) + 1:02d}"
    day = (h >> 8) % 30
    hour = (h >> 16) % 24
    minute = (h >> 24) % 60
    t0 = _BASE_TIME + timedelta(days=int(day), hours=int(hour), minutes=int(minute))
    ts = t0 + timedelta(seconds=float(start))
    u = ((_h(f"{video}@{start}") % 10_000) / 10_000.0)
    score = (0.55 + 0.55 * u) if cls == "Normal" else (1.0 + 2.2 * u)
    return {
        "camera_id": cam,
        "recorded_at": ts.strftime("%Y-%m-%dT%H:%M:%S.") + f"{ts.microsecond // 1000:03d}Z",
        "anomaly_score": round(score, 3),
        "metadata_synthetic": True,
    }


@dataclass
class Event:
    event_id: str
    video: str
    split: str
    crime_class: str
    idx: int
    start: float
    end: float
    video_duration: float
    text: str                     # human UCA sentence (reference / query)
    text_masked: str              # gender-neutral variant released with UCA
    gen_window: list[str] = field(default_factory=list)  # snippet captions in window
    gen_mode: str = ""            # majority snippet caption (single generated caption)
    gen_doc: str = ""             # unique snippet captions joined (generated index document)
    camera_id: str = ""
    recorded_at: str = ""
    anomaly_score: float = 0.0
    metadata_synthetic: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


@lru_cache(maxsize=None)
def load_events(split: str) -> tuple[Event, ...]:
    """All event records of a split, in annotation order."""
    raw = load_split(split)
    masked = load_masked(split)
    swin = load_swin_captions()
    events: list[Event] = []
    for video, v in raw.items():
        cls = crime_class(video)
        caps = swin.get(video, [])
        dur = float(v["duration"])
        mtexts = masked.get(video, [])
        for j, ((s, e), sent) in enumerate(zip(v["timestamps"], v["sentences"])):
            s, e = float(s), float(e)
            if e < s:
                s, e = e, s
            win = captions_in_window(caps, dur, s, e)
            meta = synthetic_metadata(video, s, cls)
            events.append(Event(
                event_id=f"{video}__{j:02d}", video=video, split=split, crime_class=cls,
                idx=j, start=s, end=e, video_duration=dur, text=clean_text(sent),
                text_masked=mtexts[j] if j < len(mtexts) else clean_text(sent),
                gen_window=win, gen_mode=mode_caption(win),
                gen_doc=" . ".join(unique_in_order(win)), **meta,
            ))
    return tuple(events)


def all_events() -> list[Event]:
    return [e for s in SPLITS for e in load_events(s)]


def events_by_id(split: str) -> dict[str, Event]:
    return {e.event_id: e for e in load_events(split)}


def export_processed() -> None:
    """Write processed event tables (jsonl) for every split."""
    for s in SPLITS:
        fn = paths.PROCESSED / f"events_{s}.jsonl"
        with open(fn, "w", encoding="utf-8") as f:
            for e in load_events(s):
                d = e.to_dict()
                d.pop("gen_window")
                f.write(json.dumps(d, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    export_processed()
    for s in SPLITS:
        ev = load_events(s)
        print(s, len(ev), "events;", len({e.video for e in ev}), "videos")
