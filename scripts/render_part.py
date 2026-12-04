"""Render frames [a, b) of the virtual-camera path to one video part (no audio).
python3 render_part.py SRC PATH.npz A B OUT.mp4 --fps F --t0 S --enc libx264|h264_videotoolbox [--hwaccel videotoolbox] [--debug DEBUG.mp4]"""
import argparse, subprocess, numpy as np, cv2
ap = argparse.ArgumentParser()
ap.add_argument("src"); ap.add_argument("path"); ap.add_argument("a", type=int); ap.add_argument("b", type=int); ap.add_argument("out")
ap.add_argument("--fps", required=True); ap.add_argument("--t0", type=float, default=0.0)
ap.add_argument("--enc", default="libx264"); ap.add_argument("--hwaccel", default="")
ap.add_argument("--src-w", type=int, default=1920); ap.add_argument("--src-h", type=int, default=1080)
ap.add_argument("--debug", default="")
a = ap.parse_args()
fps = eval(a.fps)
W, H = 1920, 1080                                   # output size; path coordinates are in 1920x1080 space
SW, SH = a.src_w, a.src_h                           # decode at source size (4K keeps its detail when zooming)
k = SW / 1920.0
p = np.load(a.path); n = a.b - a.a
dec = subprocess.Popen(["ffmpeg", "-v", "error"] + (["-hwaccel", a.hwaccel] if a.hwaccel else []) +
                       ["-ss", f"{a.t0 + a.a / fps:.6f}", "-i", a.src, "-an", "-vf", f"fps={a.fps}",
                        "-frames:v", str(n), "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE, bufsize=SW * SH * 3 * 2)
if a.enc == "h264_videotoolbox":
    venc = ["-c:v", "h264_videotoolbox", "-b:v", "14M", "-maxrate", "20M", "-bufsize", "28M", "-g", "60"]
else:
    venc = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-g", "60"]
enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", a.fps, "-i", "-"] +
                       venc + ["-pix_fmt", "yuv420p", a.out], stdin=subprocess.PIPE)
dbg = None
if a.debug:
    dbg = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1280x720", "-r", a.fps, "-i", "-",
                            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", a.debug], stdin=subprocess.PIPE)
FS = SW * SH * 3; last = None
for i in range(n):
    buf = dec.stdout.read(FS)
    if len(buf) < FS:
        if last is None: break
        fr = last
    else:
        fr = np.frombuffer(buf, np.uint8).reshape(SH, SW, 3)
    last = fr
    j = a.a + i
    cx, cy, w, h = p['cx'][j] * k, p['cy'][j] * k, p['w'][j] * k, p['h'][j] * k
    s = W / w
    M = np.array([[s, 0, -(cx - w / 2) * s], [0, s, -(cy - h / 2) * s]], np.float32)
    enc.stdin.write(cv2.warpAffine(fr, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).tobytes())
    if dbg:
        d = cv2.resize(fr, (1920, 1080)) if k != 1 else fr.copy()
        x0, y0 = p['cx'][j] - p['w'][j] / 2, p['cy'][j] - p['h'][j] / 2
        cv2.rectangle(d, (int(x0), int(y0)), (int(x0 + p['w'][j]), int(y0 + p['h'][j])), (0, 230, 255), 4)
        if not np.isnan(p['bx'][j]): cv2.circle(d, (int(p['bx'][j]), int(p['by'][j])), 22, (0, 0, 255), 4)
        dbg.stdin.write(cv2.resize(d, (1280, 720), interpolation=cv2.INTER_AREA).tobytes())
enc.stdin.close(); enc.wait(); dec.kill()
if dbg: dbg.stdin.close(); dbg.wait()
