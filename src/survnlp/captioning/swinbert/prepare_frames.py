"""Cut the frames SwinBERT needs out of UCF-Crime videos and store them compactly.

Why: the full UCF-Crime zip is ~96 GB, but training only needs 32 frames per
UCA event. This script samples those frames once (uniformly inside each event
window, resized and centre-cropped to 224 x 224) and saves them as ONE JPEG
per event: a 4 x 8 grid of frames (~0.3-0.5 MB). All 23,542 events take about
10 GB, and training reads these instead of the videos (faster, and the videos
can be deleted).

It works part by part. It can read videos straight out of a downloaded zip
(no extraction needed) or from a folder. Events already saved are skipped, and
it reports how many UCA videos are still missing. With --delete_after it
deletes what it has finished with: in zip mode the zip itself (only if every
UCA video in it was prepared), in folder mode each processed video file. Files
it did not process are never deleted.

    python -m survnlp.captioning.swinbert.prepare_frames --zip D:/Anomaly-Videos-Part-1.zip --out D:/uca_frames --delete_after
    python -m survnlp.captioning.swinbert.prepare_frames --video_root D:/part1 --out D:/uca_frames --delete_after
    python -m survnlp.captioning.swinbert.prepare_frames --out D:/uca_frames --status
"""
from __future__ import annotations

import argparse
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from ...data import SPLITS, load_events

GRID_COLS = 8


def event_file(out: Path, event_id: str) -> Path:
    return out / event_id.split("__")[0] / f"{event_id}.jpg"


def sample_rgb(cap, fps: float, total: int, start: float, end: float, n: int, size: int) -> np.ndarray:
    import cv2
    f0 = int(start * fps)
    f1 = min(max(int(end * fps), f0 + 1), max(total - 1, 0))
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
        frames.append(fr[y:y + size, x:x + size])  # BGR, uint8
    return np.stack(frames)


def to_grid(frames: np.ndarray, cols: int = GRID_COLS) -> np.ndarray:
    n, h, w, c = frames.shape
    rows = int(np.ceil(n / cols))
    grid = np.zeros((rows * h, cols * w, c), np.uint8)
    for k, f in enumerate(frames):
        r, q = divmod(k, cols)
        grid[r * h:(r + 1) * h, q * w:(q + 1) * w] = f
    return grid


def from_grid(grid: np.ndarray, n: int, size: int, cols: int = GRID_COLS) -> np.ndarray:
    return np.stack([grid[(k // cols) * size:(k // cols + 1) * size, (k % cols) * size:(k % cols + 1) * size]
                     for k in range(n)])


def status(out: Path, splits=SPLITS) -> dict:
    rep = {}
    for s in splits:
        ev = load_events(s)
        done = sum(event_file(out, e.event_id).exists() for e in ev)
        vids = defaultdict(int)
        for e in ev:
            if not event_file(out, e.event_id).exists():
                vids[e.video] += 1
        rep[s] = {"events": len(ev), "done": done, "videos_missing": len(vids)}
    return rep


def prepare_video(path: Path, evs, out: Path, a) -> int:
    """Save the frame grid of every event of one video. Returns events saved
    (0 if the video could not be read)."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        print(f"  could not open {path.name}; skipped")
        return 0
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    n = 0
    for e in evs:
        fn = event_file(out, e.event_id)
        fn.parent.mkdir(parents=True, exist_ok=True)
        grid = to_grid(sample_rgb(cap, fps, total, e.start, e.end, a.num_frames, a.img_size))
        tmp = fn.with_suffix(".tmp.jpg")
        if not cv2.imwrite(str(tmp), grid, [cv2.IMWRITE_JPEG_QUALITY, a.quality]):
            raise OSError(f"could not write {tmp} (disk full?)")
        tmp.replace(fn)  # never leave a half-written file behind
        n += 1
    cap.release()
    return n


def pending_events(out: Path, splits) -> dict:
    by_video = defaultdict(list)
    for s in splits:
        for e in load_events(s):
            if not event_file(out, e.event_id).exists():
                by_video[e.video].append(e)
    return by_video


def run_folder(root: Path, out: Path, a) -> None:
    files = {f.stem: f for f in root.rglob("*.mp4")}
    todo = pending_events(out, a.splits)
    todo = {v: evs for v, evs in todo.items() if v in files}
    n_ev = sum(len(v) for v in todo.values())
    print(f"{len(files)} mp4 files in {root}; {len(todo)} UCA videos with {n_ev} events to prepare")
    t0, done = time.time(), 0
    for vi, (video, evs) in enumerate(sorted(todo.items())):
        got = prepare_video(files[video], evs, out, a)
        done += got
        if got == len(evs) and a.delete_after:
            files[video].unlink()          # frames saved: the video is no longer needed
        if (vi + 1) % 10 == 0 or vi + 1 == len(todo):
            print(f"  {vi + 1}/{len(todo)} videos, {done}/{n_ev} events, {done / max(time.time() - t0, 1e-6):.1f} events/s")
    if a.delete_after:
        # also remove videos whose frames were already saved in an earlier run, then empty folders
        all_ev = {e.video for s in a.splits for e in load_events(s)}
        left = pending_events(out, a.splits)
        for stem, f in files.items():
            if f.exists() and stem in all_ev and stem not in left:
                f.unlink()
        for d in sorted((d for d in root.rglob("*") if d.is_dir()), key=lambda d: -len(d.parts)):
            if not any(d.iterdir()):
                d.rmdir()
        kept = [f for f in files.values() if f.exists()]
        print(f"  deleted processed videos; {len(kept)} mp4 files kept (not in UCA, or not readable)")


def run_zip(zpath: Path, out: Path, a) -> None:
    """Read videos straight out of a downloaded zip: each needed mp4 is
    extracted to a temporary file, its frames saved, and the temporary file
    removed. With --delete_after the zip is deleted once every UCA video in it
    has been prepared."""
    import shutil
    import zipfile
    todo = pending_events(out, a.splits)
    tmpdir = out / "_tmp"
    tmpdir.mkdir(exist_ok=True)
    failed = 0
    with zipfile.ZipFile(zpath) as z:
        members = [m for m in z.infolist() if m.filename.lower().endswith(".mp4")]
        need = [m for m in members if Path(m.filename).stem in todo]
        n_ev = sum(len(todo[Path(m.filename).stem]) for m in need)
        print(f"{zpath.name}: {len(members)} videos inside; {len(need)} UCA videos with {n_ev} events to prepare")
        t0, done = time.time(), 0
        for vi, m in enumerate(need):
            stem = Path(m.filename).stem
            tmp = tmpdir / f"{stem}.mp4"
            with z.open(m) as src, open(tmp, "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
            got = prepare_video(tmp, todo[stem], out, a)
            tmp.unlink()
            done += got
            failed += got != len(todo[stem])
            if (vi + 1) % 10 == 0 or vi + 1 == len(need):
                print(f"  {vi + 1}/{len(need)} videos, {done}/{n_ev} events, {done / max(time.time() - t0, 1e-6):.1f} events/s")
    try:
        tmpdir.rmdir()
    except OSError:
        pass
    if a.delete_after:
        if failed:
            print(f"  {failed} videos could not be read; keeping {zpath.name} so you can check it")
        else:
            zpath.unlink()
            print(f"  all UCA videos in {zpath.name} are prepared; deleted {zpath.name}")


def main(argv=None):
    import glob
    p = argparse.ArgumentParser()
    p.add_argument("--video_root", type=str, default="", help="folder of extracted mp4 files (searched recursively)")
    p.add_argument("--zip", nargs="*", default=[], help="downloaded UCF-Crime zip(s); read without extracting (wildcards allowed)")
    p.add_argument("--delete_after", action="store_true",
                   help="delete each video (folder mode) or the whole zip (zip mode) once its frames are saved")
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--num_frames", type=int, default=32)
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--quality", type=int, default=90)
    p.add_argument("--splits", nargs="*", default=list(SPLITS))
    p.add_argument("--status", action="store_true", help="only report progress")
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if not a.status:
        zips = [Path(f) for pat in a.zip for f in (glob.glob(pat) or [pat])]
        if not a.video_root and not zips:
            p.error("give --zip or --video_root (or --status)")
        for zp in zips:
            if not zp.exists():
                print(f"{zp} not found; skipped")
                continue
            run_zip(zp, out, a)
        if a.video_root:
            run_folder(Path(a.video_root), out, a)
    rep = status(out, a.splits)
    for s, r in rep.items():
        print(f"{s:5s}: {r['done']}/{r['events']} events ready; {r['videos_missing']} videos still missing")
    return rep


if __name__ == "__main__":
    main()
