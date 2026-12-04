"""Soccer ball-follow virtual camera: one command from a fixed-camera match video to a zoomed follow-cam video.

  python3 run.py VIDEO --snapshot 60            # grid still for the pitch check (writes VIDEO_grid.jpg)
  python3 run.py VIDEO --start 105 --duration 10 --debug   # 10-second demo (+ tracking overlay)
  python3 run.py VIDEO                          # whole video -> VIDEO_ball_follow.mp4 next to it

Pitch options (read off the grid still):
  --field-y0 Y        row (1080p pixels) of the far touchline; candidates above it are ignored (default 405)
  --halfline x1,y1,x2,y2 --play-side right|left
                      the halfway line and which side of it is the filmed half; ball tracks in the other half count less
  --lost-floor W      crop width (1080p pixels) the camera eases out to when the ball is lost (default 1650; far pitch: 1400)
"""
import argparse, glob, json, os, platform, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def sh(cmd):
    return subprocess.run(cmd, capture_output=True, text=True)


def probe(path):
    r = sh(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,width,height,r_frame_rate:format=duration", "-of", "json", path])
    j = json.loads(r.stdout)
    v = [s for s in j["streams"] if s["codec_type"] == "video"][0]
    has_audio = any(s["codec_type"] == "audio" for s in j["streams"])
    return int(v["width"]), int(v["height"]), v["r_frame_rate"], float(j["format"]["duration"]), has_audio


def pick_encoder():
    encs = sh(["ffmpeg", "-hide_banner", "-encoders"]).stdout
    if platform.system() == "Darwin" and "h264_videotoolbox" in encs:
        return "h264_videotoolbox", "videotoolbox"
    return "libx264", ""


def snapshot(video, t):
    import cv2
    out = os.path.splitext(video)[0] + "_grid.jpg"
    tmp = out + ".tmp.jpg"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(t), "-i", video, "-frames:v", "1", "-vf", "scale=1920:1080", tmp], check=True)
    im = cv2.imread(tmp); os.remove(tmp)
    for x in range(0, 1920, 160):
        cv2.line(im, (x, 0), (x, 1080), (0, 255, 255), 1); cv2.putText(im, str(x), (x + 3, 1070), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    for y in range(0, 1080, 60):
        cv2.line(im, (0, y), (1920, y), (0, 255, 255), 1 if y % 120 else 2)
        if y % 120 == 0: cv2.putText(im, str(y), (3, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    cv2.imwrite(out, im)
    print("grid still:", out)


def run_parallel(cmds, label):
    procs = [subprocess.Popen(c, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for c in cmds]
    bad = 0
    for p in procs:
        o, e = p.communicate()
        if p.returncode: bad += 1; print(f"[{label}] worker failed:", e.strip()[-800:])
    if bad: sys.exit(f"{label}: {bad} worker(s) failed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--out", default="")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--duration", type=float, default=0.0)
    ap.add_argument("--debug", action="store_true", help="also write a tracking-overlay video")
    ap.add_argument("--snapshot", type=float, default=None, help="write a grid still at this second and exit")
    ap.add_argument("--field-y0", type=float, default=405)
    ap.add_argument("--halfline", default="")
    ap.add_argument("--play-side", default="right", choices=["right", "left"])
    ap.add_argument("--lost-floor", type=float, default=1650)
    ap.add_argument("--det-every", type=int, default=30, help="player detection interval in frames (30 = once a second)")
    ap.add_argument("--ball-every", type=int, default=2, help="extra YOLO ball pass every N frames (0 = off; uses the close-up ball detector)")
    ap.add_argument("--lost-mode", default="hold", choices=["hold", "wide"],
                    help="ball lost: hold = wait at the last ball spot with the same zoom; wide = ease out to a wide view of the play")
    ap.add_argument("--follow-w", type=float, default=0, help="crop width (1080p px) while the ball is seen, e.g. 1250; 0 = framing from player size")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--work", default="")
    a = ap.parse_args()

    video = os.path.abspath(a.video)
    if a.snapshot is not None:
        snapshot(video, a.snapshot); return

    from campath import compute_path
    import cv2  # noqa: F401  (fail early if OpenCV is missing)

    W, H, fps_s, dur, has_audio = probe(video)
    fps = eval(fps_s)
    if abs(W / H - 16 / 9) > 0.02:
        sys.exit(f"only 16:9 landscape video is supported (got {W}x{H})")
    t0 = a.start
    span = (a.duration if a.duration > 0 else dur - t0)
    N = int(span * fps) - 2
    cpu = os.cpu_count() or 4
    workers = a.workers or max(1, min(8, cpu // 2))
    threads = max(1, cpu // workers)
    enc, hw = pick_encoder()
    stem = os.path.splitext(video)[0]
    out = a.out or (stem + (f"_demo_{int(t0)}s" if a.duration else "") + "_ball_follow.mp4")
    work = a.work or (stem + f"_work_{int(t0)}_{int(span)}")
    os.makedirs(work, exist_ok=True)
    print(f"{os.path.basename(video)}: {W}x{H} {fps:.3f}fps, frames {N}, workers {workers} x {threads} threads, encoder {enc}")
    T = time.time()

    # 1) analysis, split into parallel chunks (resumable)
    edges = np.linspace(0, N, workers + 1).astype(int)
    cmds = []
    for s, e in zip(edges[:-1], edges[1:]):
        f = f"{work}/chunk_{s:07d}.npz"
        if os.path.exists(f):
            m = np.load(f)["meta"]                       # reuse only if finished with the same ball-pass setting
            if int(m[1]) >= e and (int(m[3]) if len(m) > 3 else 0) == a.ball_every: continue
        cmds.append([sys.executable, f"{HERE}/analyze.py", video, f, "--fps", fps_s, "--start", str(s), "--max-frames", str(e - s),
                     "--model", f"{HERE}/yolo11n.onnx", "--threads", str(threads), "--det-every", str(a.det_every), "--ball-every", str(a.ball_every), "--t0", str(t0)] +
                    (["--hwaccel", hw] if hw else []))
    if cmds: run_parallel(cmds, "analyse")
    t1 = time.time(); print(f"analysis {t1 - T:.0f}s")

    # 2) camera path
    Ps, Cs, Ys = [], [], []
    for f in sorted(glob.glob(f"{work}/chunk_*.npz")):
        d = np.load(f); Ps.append(d["P"]); Cs.append(d["C"]); Ys.append(d["YB"])
    P, C, YB = np.concatenate(Ps), np.concatenate(Cs), np.concatenate(Ys)
    other = None
    if a.halfline:
        x1, y1, x2, y2 = map(float, a.halfline.split(","))
        xh = lambda y: x1 + (np.asarray(y) - y1) * (x2 - x1) / (y2 - y1)
        other = (lambda x, y: np.asarray(x) < xh(y) - 30) if a.play_side == "right" else (lambda x, y: np.asarray(x) > xh(y) + 30)
    min_w = max(640.0, 1152.0 * 1080 / H)                    # 1080p: 1.67x max zoom; 4K can go deeper
    info = {}
    path = compute_path(P, C, 0, N, fps, field_y0=a.field_y0, info=info, other_fn=other, lost_floor=a.lost_floor,
                        det_step=a.det_every, min_w=min_w, YB=YB, follow_w=a.follow_w * H / 1080 if a.follow_w else None, hold=a.lost_mode == "hold")
    np.savez(f"{work}/path.npz", **{k: path[k] for k in ("cx", "cy", "w", "h", "bx", "by")})
    t2 = time.time()
    print(f"path {t2 - t1:.0f}s  ball seen {np.mean(~np.isnan(path['bx'])):.0%} of frames  mean zoom {1920 / path['w'].mean():.2f}x")

    # 3) render parts in parallel, then join with the original sound
    rw = 1 if a.debug else workers
    edges = np.linspace(0, N, rw + 1).astype(int)
    cmds, parts = [], []
    for k, (s, e) in enumerate(zip(edges[:-1], edges[1:])):
        part = f"{work}/part_{k:03d}.mp4"; parts.append(part)
        cmd = [sys.executable, f"{HERE}/render_part.py", video, f"{work}/path.npz", str(s), str(e), part, "--fps", fps_s, "--t0", str(t0),
               "--enc", enc, "--src-w", str(W), "--src-h", str(H)] + (["--hwaccel", hw] if hw else [])
        if a.debug: cmd += ["--debug", stem + f"_demo_{int(t0)}s_tracking.mp4"]
        cmds.append(cmd)
    run_parallel(cmds, "render")
    with open(f"{work}/list.txt", "w") as fl:
        for p in parts: fl.write(f"file '{os.path.abspath(p)}'\n")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", f"{work}/list.txt", "-c", "copy", f"{work}/video.mp4"], check=True)
    mux = ["ffmpeg", "-v", "error", "-y", "-i", f"{work}/video.mp4"]
    if has_audio:
        mux += ["-ss", f"{t0:.3f}", "-t", f"{N / fps:.3f}", "-i", video, "-map", "0:v", "-map", "1:a:0", "-c:a", "aac", "-b:a", "192k"]
    mux += ["-c:v", "copy", "-movflags", "+faststart", out]
    subprocess.run(mux, check=True)
    t3 = time.time()
    print(f"render {t3 - t2:.0f}s  total {t3 - T:.0f}s ({(t3 - T) / 60:.1f} min for {span / 60:.1f} min of video)")
    print("written:", out)
    if a.debug: print("tracking overlay:", stem + f"_demo_{int(t0)}s_tracking.mp4")


if __name__ == "__main__":
    main()
