#!/usr/bin/env python3
"""Does this video look like a copy of what the account already posted?

Instagram writes on some trial reels: «Your trial reel won't get much reach because it looks like something you shared
before», and such a reel gets 0-20 views. This script measures the same thing with Meta's public copy-detection model
SSCD (sscd_disc_mixup): one frame a second, a 512-number descriptor per frame, cosine similarity between descriptors.

For every frame of the new video it takes the closest frame among the account's earlier posts and reports:
  mean        average of those best matches
  copy_share  share of frames at 0.75 or more (the «copy» threshold from the SSCD paper)
  share90     share of frames at 0.90 or more
  twin        the earlier post most of the matching frames point to

Verdicts (calibrated on our own trial reels, see references/findings.md):
  HOLD  share90 >= 0.80   videos like this were flagged and not shown; do not publish as is
  WARN  copy_share >= 0.50  a copy by the public threshold; on Instagram it has passed so far
  OK    everything else

Commands:
  dupcheck.py add   <video or folder> --account NAME [--name TEXT] [--at 2026-12-01T10:00:00]
  dupcheck.py check <video> --account NAME [--json]            exit code 0 ok or warn, 3 hold
  dupcheck.py pair  <video A> <video B> [--json]               two files against each other, nothing is stored
  dupcheck.py audit --account NAME [--last 40] [--json]        every stored post against the posts before it
  dupcheck.py list  --account NAME

History lives in ~/.reels-uniqueness/<account>/ (change with --store or REELS_UNIQ_STORE).
Needs ffmpeg, numpy and either torch (model *.torchscript.pt) or onnxruntime (model *.onnx). See scripts/setup.sh.
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EDGE = 288          # small edge of a frame, as in the SSCD README
COPY, HOT = 0.75, 0.90
HOLD_SHARE, WARN_SHARE, MIN_HISTORY = 0.80, 0.50, 5
VIDEO_EXT = (".mp4", ".mov", ".m4v", ".webm", ".mkv")
_model = None


def die(msg, code=2):
    print(msg, file=sys.stderr)
    sys.exit(code)


def find_model(path=None):
    path = path or os.environ.get("REELS_UNIQ_MODEL")
    if path:
        return os.path.expanduser(path)
    for pat in ("*.onnx", "*.torchscript.pt"):
        hit = sorted(glob.glob(os.path.join(HERE, "models", pat)))
        if hit:
            return hit[0]
    die("No model found in models/. Run scripts/setup.sh first (it downloads sscd_disc_mixup.torchscript.pt).")


def load_model(path=None):
    """Returns a function: float32 batch [n, 3, h, w] -> float32 [n, 512]."""
    global _model
    if _model is not None:
        return _model
    path = find_model(path)
    if not os.path.exists(path):
        die(f"Model file not found: {path}")
    if path.endswith(".onnx"):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        sess = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
        name = sess.get_inputs()[0].name
        _model = lambda x: sess.run(None, {name: x})[0]
    else:
        import warnings
        import torch
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")   # newer torch warns that torch.jit is in maintenance mode; loading still works
            net = torch.jit.load(path, map_location="cpu").eval()

        def run(x):
            with torch.no_grad():
                return net(torch.from_numpy(x)).numpy()
        _model = run
    return _model


def frame_size(src):
    """Output size with the small edge at EDGE, both edges even, display rotation applied."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=width,height:stream_side_data=rotation:stream_tags=rotate", "-of", "json", src],
            capture_output=True, text=True, timeout=60).stdout
        st = json.loads(out)["streams"][0]
        w, h = int(st["width"]), int(st["height"])
        rot = 0
        for sd in st.get("side_data_list") or []:
            rot = int(float(sd.get("rotation", rot) or 0))
        rot = int(float((st.get("tags") or {}).get("rotate", rot) or rot))
        if abs(rot) in (90, 270):
            w, h = h, w
    except Exception:
        return None
    if w <= h:
        return EDGE, max(EDGE, int(round(h * EDGE / w / 2)) * 2)
    return max(EDGE, int(round(w * EDGE / h / 2)) * 2), EDGE


def embed(src, model_path=None, timeout=900):
    """[n, 512] float32, L2-normalised, one row per second of video; None when the video cannot be read."""
    size = frame_size(src)
    if not size:
        return None
    w, h = size
    try:
        p = subprocess.run(["ffmpeg", "-v", "error", "-i", src, "-vf", f"fps=1,scale={w}:{h}",
                            "-pix_fmt", "rgb24", "-f", "rawvideo", "-"], capture_output=True, timeout=timeout)
    except Exception:
        return None
    n = len(p.stdout) // (w * h * 3)
    if n < 3:
        return None
    frames = np.frombuffer(p.stdout[:n * w * h * 3], dtype=np.uint8).reshape(n, h, w, 3)
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)
    run = load_model(model_path)
    out = []
    for i in range(0, n, 16):
        x = (frames[i:i + 16].transpose(0, 3, 1, 2).astype(np.float32) / 255.0 - mean) / std
        e = run(np.ascontiguousarray(x))
        out.append(e / np.linalg.norm(e, axis=1, keepdims=True))
    return np.concatenate(out).astype(np.float32)


# ---------------------------------------------------------------- history store

def store_dir(args):
    root = os.path.expanduser(args.store or os.environ.get("REELS_UNIQ_STORE") or "~/.reels-uniqueness")
    d = os.path.join(root, args.account)
    os.makedirs(d, exist_ok=True)
    return d


def index(d):
    try:
        return json.load(open(os.path.join(d, "index.json")))
    except Exception:
        return {}


def save(d, key, e, name, at):
    np.save(os.path.join(d, f"{key}.npy"), e.astype(np.float16))
    ix = index(d)
    ix[key] = {"name": name, "at": at}
    tmp = os.path.join(d, "index.json.tmp")
    json.dump(ix, open(tmp, "w"), ensure_ascii=False, indent=0)
    os.replace(tmp, os.path.join(d, "index.json"))


def history(d, before=None, skip=()):
    """(all frames of the stored posts, owner key of every row), optionally only posts dated before a time."""
    ix = index(d)
    mats, own = [], []
    for k, v in ix.items():
        if k in skip or (before and (v.get("at") or "") >= before):
            continue
        f = os.path.join(d, f"{k}.npy")
        if not os.path.exists(f):
            continue
        m = np.load(f).astype(np.float32)
        mats.append(m)
        own += [k] * len(m)
    if not mats:
        return np.zeros((0, 512), np.float32), []
    return np.concatenate(mats), own


def score(e, C, own, ix):
    if not len(C):
        return {"frames": len(e), "mean": 0.0, "copy_share": 0.0, "share90": 0.0, "twin": None, "twin_frames": 0, "history": 0}
    s = e @ C.T
    best, arg = s.max(1), s.argmax(1)
    hot = [own[a] for a, m in zip(arg, best) if m >= COPY]
    twin = max(set(hot), key=hot.count) if hot else None
    return {"frames": len(e), "mean": round(float(best.mean()), 3),
            "copy_share": round(float((best >= COPY).mean()), 3), "share90": round(float((best >= HOT).mean()), 3),
            "twin": (ix.get(twin, {}).get("name") or twin) if twin else None,
            "twin_frames": hot.count(twin) if twin else 0, "history": len(set(own))}


def verdict(r):
    if r["history"] < MIN_HISTORY:
        return "few"
    if r["share90"] >= HOLD_SHARE:
        return "hold"
    if r["copy_share"] >= WARN_SHARE:
        return "warn"
    return "ok"


VERDICT_TEXT = {
    "few": f"history has fewer than {MIN_HISTORY} posts, the result means little yet: add more of the account's posts",
    "hold": "HOLD: almost every frame repeats an earlier post. Reels like this were flagged and not shown. Change the frame (set, framing, camera side) and measure again",
    "warn": "WARN: a copy by the public 0.75 threshold. On Instagram such reels have passed so far, but the margin is thin",
    "ok": "OK: does not look like a repeat of the account's earlier posts",
}


# ---------------------------------------------------------------- commands

def cmd_add(args):
    d = store_dir(args)
    src = os.path.expanduser(args.video)
    files = sorted(f for f in glob.glob(os.path.join(src, "*")) if f.lower().endswith(VIDEO_EXT)) if os.path.isdir(src) else [src]
    if not files:
        die(f"No videos in {src}")
    ix = index(d)
    done = 0
    for f in files:
        key = os.path.splitext(os.path.basename(f))[0]
        if key in ix and not args.force:
            print(f"  already stored: {key}")
            continue
        e = embed(f, args.model)
        if e is None:
            print(f"  cannot read: {f}")
            continue
        at = args.at if (args.at and len(files) == 1) else time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(os.path.getmtime(f)))
        save(d, key, e, args.name if (args.name and len(files) == 1) else key, at)
        done += 1
        print(f"  stored {key}: {len(e)} frames, dated {at}")
    print(f"{args.account}: stored {done} of {len(files)}, history now {len(index(d))} posts")


def cmd_check(args):
    d = store_dir(args)
    e = embed(os.path.expanduser(args.video), args.model)
    if e is None:
        die("cannot read video")
    C, own = history(d)
    r = score(e, C, own, index(d))
    r["verdict"] = verdict(r)
    if args.json:
        print(json.dumps(r, ensure_ascii=False))
    else:
        print(f"frames {r['frames']} · history {r['history']} posts")
        print(f"mean best match {r['mean']:.2f} · frames at 0.75+ {r['copy_share']:.0%} · frames at 0.90+ {r['share90']:.0%}")
        if r["twin"]:
            print(f"closest earlier post: {r['twin']} ({r['twin_frames']} frames)")
        print(VERDICT_TEXT[r["verdict"]])
    sys.exit(3 if r["verdict"] == "hold" else 0)


def cmd_pair(args):
    a, b = embed(os.path.expanduser(args.video), args.model), embed(os.path.expanduser(args.other), args.model)
    if a is None or b is None:
        die("cannot read one of the videos")
    s = a @ b.T
    best = s.max(1)
    n = min(len(a), len(b))
    r = {"frames_a": len(a), "frames_b": len(b), "mean": round(float(best.mean()), 3),
         "copy_share": round(float((best >= COPY).mean()), 3), "share90": round(float((best >= HOT).mean()), 3),
         "same_second_mean": round(float(np.mean([a[i] @ b[i] for i in range(n)])), 3)}
    if args.json:
        print(json.dumps(r))
    else:
        print(f"A {r['frames_a']} frames, B {r['frames_b']} frames")
        print(f"mean best match {r['mean']:.2f} · frames of A at 0.75+ {r['copy_share']:.0%} · at 0.90+ {r['share90']:.0%}")
        print(f"same second in both files: {r['same_second_mean']:.2f} (useful for two versions of one cut)")


def cmd_audit(args):
    d = store_dir(args)
    ix = index(d)
    keys = sorted(ix, key=lambda k: ix[k].get("at") or "")
    rows = []
    for k in keys[-args.last:]:
        f = os.path.join(d, f"{k}.npy")
        if not os.path.exists(f):
            continue
        C, own = history(d, before=ix[k].get("at"))
        if len(set(own)) < MIN_HISTORY:
            continue
        r = score(np.load(f).astype(np.float32), C, own, ix)
        r.update(key=k, name=ix[k].get("name"), at=ix[k].get("at"), verdict=verdict(r))
        rows.append(r)
    if args.json:
        print(json.dumps(rows, ensure_ascii=False))
        return
    if not rows:
        print(f"nothing to audit: needs more than {MIN_HISTORY} dated posts in the history")
        return
    print(f"{'date':<17}{'post':<28}{'mean':>6}{'0.75+':>7}{'0.90+':>7}  verdict  closest earlier post")
    for r in rows:
        print(f"{(r['at'] or '')[:16]:<17}{(r['name'] or r['key'])[:26]:<28}{r['mean']:>6.2f}{r['copy_share']:>7.0%}{r['share90']:>7.0%}  {r['verdict']:<7}  {r['twin'] or ''}")
    hold = sum(r["verdict"] == "hold" for r in rows)
    print(f"{len(rows)} posts · hold {hold} · warn {sum(r['verdict'] == 'warn' for r in rows)} · ok {sum(r['verdict'] == 'ok' for r in rows)}")


def cmd_list(args):
    d = store_dir(args)
    ix = index(d)
    for k in sorted(ix, key=lambda k: ix[k].get("at") or ""):
        print(f"{(ix[k].get('at') or '')[:16]}  {ix[k].get('name') or k}")
    print(f"{len(ix)} posts in {d}")


def main():
    ap = argparse.ArgumentParser(description="Copy check for reels with Meta's public SSCD model")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, account=True):
        if account:
            p.add_argument("--account", required=True, help="any name for the account whose history this is")
            p.add_argument("--store", help="history folder, default ~/.reels-uniqueness")
        p.add_argument("--model", help="path to sscd_disc_mixup.torchscript.pt or an .onnx export of it")
        p.add_argument("--json", action="store_true")

    p = sub.add_parser("add"); p.add_argument("video"); common(p)
    p.add_argument("--name"); p.add_argument("--at", help="publish time, ISO; default is the file's modification time")
    p.add_argument("--force", action="store_true", help="measure again even if this file name is already stored")
    p.set_defaults(fn=cmd_add)
    p = sub.add_parser("check"); p.add_argument("video"); common(p); p.set_defaults(fn=cmd_check)
    p = sub.add_parser("pair"); p.add_argument("video"); p.add_argument("other"); common(p, account=False); p.set_defaults(fn=cmd_pair)
    p = sub.add_parser("audit"); common(p); p.add_argument("--last", type=int, default=40); p.set_defaults(fn=cmd_audit)
    p = sub.add_parser("list"); common(p); p.set_defaults(fn=cmd_list)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
