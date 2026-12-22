"""prepare_frames.py: frames are sampled in time order inside the event window,
stored as a grid, read back by FrameCacheDataset, and reruns skip finished events."""
import numpy as np

from survnlp.captioning.swinbert import prepare_frames as pf
from survnlp.captioning.swinbert.dataset import FrameCacheDataset, build_local_tokenizer
from survnlp.data import load_events


def _fake_video(path, seconds, fps=10, size=(96, 72)):
    import cv2
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for i in range(int(seconds * fps)):
        f = np.full((size[1], size[0], 3), 0, np.uint8)
        f[:, :, 1] = min(255, i)            # green channel encodes the frame index
        w.write(f)
    w.release()


def test_grid_roundtrip():
    fr = np.random.default_rng(0).integers(0, 255, (32, 16, 16, 3), dtype=np.uint8)
    assert np.array_equal(pf.from_grid(pf.to_grid(fr), 32, 16), fr)


def test_prepare_and_read(tmp_path):
    ev = load_events("test")
    video = ev[0].video
    evs = [e for e in ev if e.video == video]
    dur = max(e.end for e in evs) + 1
    vids = tmp_path / "part1" / "Abuse"
    vids.mkdir(parents=True)
    _fake_video(vids / f"{video}.mp4", min(dur, 25.0))
    out = tmp_path / "frames"
    pf.main(["--video_root", str(tmp_path / "part1"), "--out", str(out), "--splits", "test",
             "--num_frames", "8", "--img_size", "32"])
    first = evs[0]
    fn = pf.event_file(out, first.event_id)
    assert fn.exists()
    import cv2
    frames = pf.from_grid(cv2.imread(str(fn)), 8, 32)
    g = frames[:, 16, 16, 1].astype(int)           # green = source frame index
    assert all(b >= a - 3 for a, b in zip(g, g[1:]))  # time order (JPEG tolerance)
    assert abs(g[0] - first.start * 10) <= 4          # starts at the window start
    mtime = fn.stat().st_mtime
    pf.main(["--video_root", str(tmp_path / "part1"), "--out", str(out), "--splits", "test",
             "--num_frames", "8", "--img_size", "32"])
    assert fn.stat().st_mtime == mtime              # rerun skips finished events
    tok = build_local_tokenizer([e.text for e in load_events("train")])
    ds = FrameCacheDataset(list(ev), out, tok, num_frames=8, img_size=32, max_len=16)
    assert 1 <= len(ds) <= len(evs)
    item = ds[0]
    assert tuple(item["video"].shape) == (3, 8, 32, 32)


def _setup_video(tmp_path):
    ev = load_events("test")
    video = ev[0].video
    dur = max(e.end for e in ev if e.video == video) + 1
    src = tmp_path / "src"
    src.mkdir()
    _fake_video(src / f"{video}.mp4", min(dur, 25.0))
    _fake_video(src / "holiday_clip.mp4", 2.0)      # not a UCA video: must never be deleted
    return video, src


def test_zip_mode_deletes_zip_only_when_complete(tmp_path):
    import zipfile
    video, src = _setup_video(tmp_path)
    zp = tmp_path / "Anomaly-Videos-Part-1.zip"
    with zipfile.ZipFile(zp, "w") as z:
        z.write(src / f"{video}.mp4", f"Anomaly-Videos-Part-1/Abuse/{video}.mp4")
        z.write(src / "holiday_clip.mp4", "Anomaly-Videos-Part-1/holiday_clip.mp4")
    out = tmp_path / "frames"
    args = ["--out", str(out), "--splits", "test", "--num_frames", "8", "--img_size", "32", "--delete_after"]
    pf.main(["--zip", str(zp)] + args)
    assert pf.event_file(out, f"{video}__00").exists()
    assert not zp.exists()                            # everything prepared -> zip deleted
    assert not (out / "_tmp").exists()
    # a zip whose UCA video is unreadable is kept
    bad_id = load_events("test")[-1].video
    zb = tmp_path / "bad.zip"
    with zipfile.ZipFile(zb, "w") as z:
        z.writestr(f"x/{bad_id}.mp4", b"not a video")
    pf.main(["--zip", str(zb)] + args)
    assert zb.exists()


def test_folder_mode_deletes_only_processed_videos(tmp_path):
    video, src = _setup_video(tmp_path)
    out = tmp_path / "frames"
    pf.main(["--video_root", str(src), "--out", str(out), "--splits", "test", "--num_frames", "8",
             "--img_size", "32", "--delete_after"])
    assert pf.event_file(out, f"{video}__00").exists()
    assert not (src / f"{video}.mp4").exists()
    assert (src / "holiday_clip.mp4").exists()
