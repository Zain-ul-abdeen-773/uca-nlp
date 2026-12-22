"""One entry point for the whole UCA project, from checks to the live web app.

  python uca.py check                         environment, data, model and results check
  python uca.py test                          run the automated tests, summarised per component
  python uca.py results                       headline results from results/ (training, decoding, test)
  python uca.py pipeline [--event ID]         walk one UCA event through preprocessing, model and decoding
  python uca.py caption --video FILE          caption an unseen video window by window
  python uca.py serve [--frames D:\\uca_frames]  start the web application
  python uca.py demo --video FILE [--frames D:\\uca_frames]
                                              all of the above in order, ending in the web app

Every step prints what it does and how long it took, so the terminal output can
be used directly as evidence in the report.
"""
from __future__ import annotations

import argparse
import importlib
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from survnlp.console import RICH, banner, badge, con, kv, out, spinner, stage, status, table  # noqa: E402

CKPT = ROOT / "runs" / "swinbert_frozenB" / "best.pt"
DEFAULT_FRAMES = "D:/uca_frames"


# ---------------------------------------------------------------- check
def cmd_check(a) -> int:
    rows, worst = [], "ok"

    def add(item, level, detail, fix=""):
        nonlocal worst
        rows.append([item, badge(level), detail, fix])
        if level == "fail" or (level == "warn" and worst == "ok"):
            worst = level

    add("Python", "ok" if sys.version_info >= (3, 10) else "fail", platform.python_version(),
        "" if sys.version_info >= (3, 10) else "Use Python 3.10 or newer")
    try:
        import torch
        cuda = torch.cuda.is_available()
        add("PyTorch", "ok", torch.__version__)
        if cuda:
            p = torch.cuda.get_device_properties(0)
            add("GPU", "ok", f"{p.name}, {p.total_memory / 2**30:.1f} GB, CUDA {torch.version.cuda}")
        else:
            add("GPU", "warn", "not available; captioning runs on the CPU (slow)", "Install the CUDA build of PyTorch")
    except ImportError:
        add("PyTorch", "fail", "not installed", "pip install torch")
    for mod, need in (("flask", "web app"), ("cv2", "video reading"), ("transformers", "BERT tokenizer"),
                      ("torchvision", "Video Swin-B"), ("spacy", "language analysis"), ("rich", "terminal output")):
        try:
            m = importlib.import_module(mod)
            dist = {"cv2": "opencv-python"}.get(mod, mod)
            try:
                from importlib.metadata import version
                ver = version(dist)
            except Exception:  # noqa: BLE001
                ver = getattr(m, "__version__", "installed")
            add(mod if mod != "cv2" else "opencv", "ok", ver)
        except ImportError:
            add(mod if mod != "cv2" else "opencv", "fail" if mod in ("flask", "cv2") else "warn", f"missing ({need})",
                f"pip install {'opencv-python' if mod == 'cv2' else mod}")
    java = shutil.which("java")
    add("Java", "ok" if java else "warn", "found" if java else "not on PATH (METEOR needs it)",
        "" if java else "Install Java 8+ for METEOR")
    ann = ROOT / "data" / "raw"
    add("UCA annotations", "ok" if any(ann.rglob("*.json")) else "fail",
        str(ann.relative_to(ROOT)) if ann.exists() else "missing")
    if CKPT.exists():
        add("Trained checkpoint", "ok", f"{CKPT.relative_to(ROOT)} ({CKPT.stat().st_size / 2**20:.0f} MB)")
    else:
        add("Trained checkpoint", "warn", "not found; upload captioning is disabled",
            "Copy runs\\swinbert_frozenB back into the project")
    frames = Path(a.frames)
    if frames.exists():
        n = sum(1 for _ in frames.rglob("*.jpg"))
        add("Frame cache", "ok" if n else "warn", f"{frames} ({n:,} events)")
    else:
        add("Frame cache", "warn", f"{frames} not found; event frames are hidden", "Pass --frames <folder>")
    res = ROOT / "results" / "tables"
    n = len(list(res.glob("*.csv")))
    add("Result tables", "ok" if n >= 20 else "warn", f"{n} tables in results/tables")
    free = shutil.disk_usage(ROOT).free / 2**30
    add("Free disk", "ok" if free > 5 else "warn", f"{free:.1f} GB on {ROOT.anchor or '/'}")

    table(["Item", "Status", "Detail", "Fix"], rows, title="Environment check")
    status(worst if worst != "ok" else "ok",
           {"ok": "Everything needed for the demo is in place.",
            "warn": "Usable, with the warnings above.",
            "fail": "Fix the failed items before the demo."}[worst])
    return 1 if worst == "fail" else 0


# ---------------------------------------------------------------- test
COMPONENT = {"test_swinbert": "SwinBERT model and decoding (Omer)", "test_prepare_frames": "Frame preparation (Omer)",
             "test_demo_scripts": "Demo scripts (Omer)", "test_uploads": "Video upload and captioning (Omer)",
             "test_data_and_metrics": "Data, metrics and language analysis (Zain)",
             "test_retrieval": "Retrieval methods and query parser (Umar)", "test_webapp": "Web app and API (Umar)"}


def cmd_test(a) -> int:
    import xml.etree.ElementTree as ET
    xml = ROOT / "runs" / "pytest_report.xml"
    xml.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    t0 = time.time()
    with spinner("Running the automated tests (about 1-2 minutes)"):
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--junitxml={xml}"]
                           + (a.extra or []), cwd=ROOT, env=env, capture_output=True, text=True)
    files: dict[str, list] = {}
    fails = []
    for tc in ET.parse(xml).getroot().iter("testcase"):
        mod = tc.get("classname", "").split(".")[-1]
        f = files.setdefault(mod, [0, 0, 0.0])
        bad = tc.find("failure") is not None or tc.find("error") is not None
        f[0 if not bad else 1] += 1
        f[2] += float(tc.get("time", 0))
        if bad:
            fails.append(f"{mod}::{tc.get('name')}")
    rows = [[COMPONENT.get(m, m), f"{m}.py", v[0], v[1], f"{v[2]:.1f} s", badge("ok" if not v[1] else "fail")]
            for m, v in sorted(files.items())]
    table(["Component", "File", ("Passed", "right"), ("Failed", "right"), ("Time", "right"), "Result"], rows,
          title="Automated tests")
    tot_p = sum(v[0] for v in files.values())
    tot_f = sum(v[1] for v in files.values())
    if tot_f:
        for f in fails:
            status("fail", f)
        out(r.stdout[-3000:])
    status("ok" if not tot_f else "fail", f"{tot_p} passed, {tot_f} failed in {time.time() - t0:.0f} s")
    return 1 if tot_f else 0


# ---------------------------------------------------------------- results
def cmd_results(a) -> int:
    import pandas as pd
    t = ROOT / "results" / "tables"

    def show(name, title, cols=None):
        df = pd.read_csv(t / f"{name}.csv")
        if cols:
            df = df[cols]
        table([(c, "right" if pd.api.types.is_numeric_dtype(df[c]) else "left") for c in df.columns],
              df.astype(str).values.tolist(), title=title)

    show("swinbert_training_validation", "Training: validation after each epoch (600 events, greedy)")
    show("swinbert_decoding_validation", "Decoding chosen on validation (epoch 3 checkpoint)")
    show("swinbert_test", "Test split, 4,331 events: ours against the paper and the released captions")
    show("swinbert_caption_diversity", "Caption diversity on the test split")
    return 0


# ---------------------------------------------------------------- pipeline / caption / serve
def cmd_pipeline(a) -> int:
    import demo_pipeline
    argv = ["--frames", a.frames, "--ckpt", a.ckpt] + (["--event", a.event] if a.event else []) + ["--seed", str(a.seed)]
    if getattr(a, "mask_prob", None) is not None:
        argv += ["--mask_prob", str(a.mask_prob)]
    demo_pipeline.main(argv)
    return 0


def cmd_caption(a) -> int:
    import caption_video
    argv = ["--video", a.video, "--ckpt", a.ckpt, "--every", str(a.every), "--beams", str(a.beams),
            "--no_repeat_ngram", str(a.no_repeat_ngram), "--out", a.out or str(ROOT / "runs" / "demo" / (Path(a.video).stem + "_captions.json"))]
    if a.compare:
        argv.append("--compare")
    caption_video.main(argv)
    return 0


def cmd_serve(a) -> int:
    sys.path.insert(0, str(ROOT / "webapp"))
    os.environ["UCA_FRAMES_DIR"] = a.frames if Path(a.frames).exists() else ""
    os.environ["UCA_CKPT"] = a.ckpt
    import app as webapp
    flask_app = webapp.app
    flask_app.config["FRAMES_DIR"] = os.environ["UCA_FRAMES_DIR"]
    cap = flask_app.extensions["uploads"].captioner
    cap.ckpt = Path(a.ckpt)
    url = f"http://{a.host}:{a.port}"
    kv([("Search", url + "/"), ("Caption a video", url + "/upload"), ("Evaluation", url + "/evaluation"),
        ("API", url + "/api"), ("Team", url + "/team"),
        ("Frames", flask_app.config["FRAMES_DIR"] or "not shown (folder not found)"),
        ("Captioning model", str(cap.ckpt) if cap.available() else "not found; uploads disabled")])
    if cap.available():
        import threading
        threading.Thread(target=cap.load, daemon=True).start()
        status("info", "Loading the captioning model onto the GPU in the background.")
    with spinner("Loading the search index"):
        with flask_app.app_context():
            flask_app.test_client().get("/api/v1/health")
    status("done", f"Web app running. Open {url} in the browser. Press Ctrl+C to stop.")
    import logging
    logging.getLogger("werkzeug").setLevel(logging.WARNING)
    if a.open:
        import webbrowser
        webbrowser.open(url)
    flask_app.run(host=a.host, port=a.port, debug=False)
    return 0


def cmd_demo(a) -> int:
    steps = ["Environment check", "Automated tests", "Results", "One event through the pipeline",
             "Caption an unseen video", "Web application"]
    if not a.video:
        steps.remove("Caption an unseen video")
    n = len(steps)
    t0 = time.time()
    for i, name in enumerate(steps, 1):
        stage(i, n, name)
        if name == "Environment check":
            if cmd_check(a):
                status("fail", "Stopping: fix the failed checks first.")
                return 1
        elif name == "Automated tests":
            if a.skip_tests:
                status("info", "Skipped (--skip_tests).")
            else:
                a.extra = []
                cmd_test(a)
        elif name == "Results":
            cmd_results(a)
        elif name == "One event through the pipeline":
            if Path(a.frames).exists() and Path(a.ckpt).exists():
                cmd_pipeline(a)
            else:
                status("warn", "Skipped: needs the frame cache and the trained checkpoint.")
        elif name == "Caption an unseen video":
            cmd_caption(a)
        elif name == "Web application":
            status("info", f"Demo steps finished in {time.time() - t0:.0f} s. Starting the web app.")
            cmd_serve(a)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="uca.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, video=False):
        p.add_argument("--frames", default=os.environ.get("UCA_FRAMES_DIR", DEFAULT_FRAMES), help="frame cache folder")
        p.add_argument("--ckpt", default=str(CKPT), help="trained checkpoint")
        if video:
            p.add_argument("--video", required=False, default="", help="any video file (mp4, avi, mov, ...)")
            p.add_argument("--every", type=float, default=8, help="caption every N seconds")
            p.add_argument("--beams", type=int, default=3)
            p.add_argument("--no_repeat_ngram", type=int, default=3, help="block repeated n-grams (0 = off)")
            p.add_argument("--compare", action="store_true", help="show three decoding settings side by side")
            p.add_argument("--out", default="")
        return p

    common(sub.add_parser("check", help="environment, data, model and results check"))
    t = sub.add_parser("test", help="run the automated tests")
    t.add_argument("extra", nargs="*", help="extra pytest arguments, e.g. -k webapp")
    sub.add_parser("results", help="headline results tables")
    p = common(sub.add_parser("pipeline", help="walk one UCA event through the model"))
    p.add_argument("--event", default="")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mask_prob", type=float, default=None, help="masking rate for the example (training used 0.5)")
    c = common(sub.add_parser("caption", help="caption an unseen video"), video=True)
    for name in ("serve", "demo"):
        s = common(sub.add_parser(name, help="start the web app" if name == "serve" else "full end-to-end demo"),
                   video=(name == "demo"))
        s.add_argument("--host", default="127.0.0.1")
        s.add_argument("--port", type=int, default=5000)
        s.add_argument("--open", action="store_true", help="open the browser")
        if name == "demo":
            s.add_argument("--event", default="")
            s.add_argument("--seed", type=int, default=0)
            s.add_argument("--skip_tests", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "caption" and not a.video:
        c.error("--video is required")

    banner("UCA surveillance video captioning and evidence search",
           "NLP course project, GIKI.  Omer Khan 2023578, Zain Ul Abdeen 2023773, Muhammad Umar 2023535")
    return {"check": cmd_check, "test": cmd_test, "results": cmd_results, "pipeline": cmd_pipeline,
            "caption": cmd_caption, "serve": cmd_serve, "demo": cmd_demo}[a.cmd](a) or 0


if __name__ == "__main__":
    if os.name == "nt":
        os.system("")  # enable ANSI colours in older Windows consoles
    sys.exit(main())
