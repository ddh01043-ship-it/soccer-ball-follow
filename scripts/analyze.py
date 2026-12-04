"""Pass 1: person/ball detection (YOLO, every --det-every frames) + white moving-blob ball candidates (every 2nd frame).
Each YOLO ball box also gets a cheap colour description (the path stage learns the ball's colour from it).
Usage: python3 analyze.py SRC OUT.npz --fps 29.97 --start 0 --max-frames 6000 --time-limit 160 --model yolo11n.onnx
All coordinates are saved in 1920x1080 pixels; frame numbers are global (fps-resampled) indices."""
import argparse, subprocess, time, numpy as np, cv2, onnxruntime as ort

ap = argparse.ArgumentParser()
ap.add_argument("src"); ap.add_argument("out")
ap.add_argument("--fps", required=True)  # e.g. 30000/1001
ap.add_argument("--start", type=int, default=0)
ap.add_argument("--max-frames", type=int, default=10**9)
ap.add_argument("--time-limit", type=float, default=1e9)
ap.add_argument("--model", default="yolo11n.onnx")
ap.add_argument("--threads", type=int, default=3)
ap.add_argument("--det-every", type=int, default=30)
ap.add_argument("--ball-every", type=int, default=0, help="extra YOLO pass for the ball every N frames (0 = off)")
ap.add_argument("--t0", type=float, default=0.0)
ap.add_argument("--hwaccel", default="")
a = ap.parse_args()
FPS_S = a.fps; a.fps = eval(a.fps)

ANALYSIS_VERSION = 4       # bump when the saved data changes (run.py re-analyses older chunks)
W, H = 1280, 720            # analysis resolution (2/3 of 1080p)
S = 1.5                     # 720p -> 1080p
BAND0 = 144                 # rows 144..720 of 720p == model input 1280x576

so = ort.SessionOptions(); so.intra_op_num_threads = a.threads
sess = ort.InferenceSession(a.model, so, providers=["CPUExecutionProvider"])
iname = sess.get_inputs()[0].name

def yolo(fr):
    band = fr[BAND0:H]
    x = band[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    out = sess.run(None, {iname: np.ascontiguousarray(x)})[0][0]
    bx = out[:4].T
    res = []
    for cls, thr in ((0, 0.25), (32, 0.10)):
        sc = out[4 + cls]; k = sc > thr
        if not k.any(): res.append(np.zeros((0, 5), np.float32)); continue
        b = bx[k]; s = sc[k]
        x1 = b[:, 0] - b[:, 2] / 2; y1 = b[:, 1] - b[:, 3] / 2
        idx = np.array(cv2.dnn.NMSBoxes(np.stack([x1, y1, b[:, 2], b[:, 3]], 1).tolist(), s.tolist(), thr, 0.5)).reshape(-1)
        r = np.stack([x1[idx], y1[idx] + BAND0, x1[idx] + b[idx, 2], y1[idx] + BAND0 + b[idx, 3], s[idx]], 1)
        r[:, :4] *= S
        res.append(r.astype(np.float32))
    return res

def ball_rows(g, ba, fr):
    """Rows (frame, x1, y1, x2, y2, conf, zoom_conf, white, sat, val). zoom_conf is filled later, only for risky boxes
    (verify.py); white/sat/val describe the colour of the box centre so the path stage can learn this video's ball."""
    rows = np.c_[np.full(len(ba), g, np.float32), ba, np.full((len(ba), 4), np.nan, np.float32)]
    for k in range(len(ba)):
        x, y = (ba[k, 0] + ba[k, 2]) / 2 / S, (ba[k, 1] + ba[k, 3]) / 2 / S          # 1080p -> 720p
        r = max(2, int(0.3 * max(ba[k, 2] - ba[k, 0], ba[k, 3] - ba[k, 1]) / S))
        p = fr[max(0, int(y) - r):int(y) + r, max(0, int(x) - r):int(x) + r]
        if p.size:
            hsv = cv2.cvtColor(p, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
            rows[k, 7] = np.mean((hsv[:, 2] > 150) & (hsv[:, 1] < 70)); rows[k, 8] = hsv[:, 1].mean(); rows[k, 9] = hsv[:, 2].mean()
    return rows

t_start = time.time()
cmd = ["ffmpeg", "-v", "error"] + (["-hwaccel", a.hwaccel] if a.hwaccel else []) + ["-ss", f"{a.t0 + a.start / a.fps:.6f}", "-i", a.src, "-an",
       "-vf", f"fps={FPS_S},scale={W}:{H}:flags=bilinear", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=W * H * 3 * 4)
FS = W * H * 3
P, YB, C = [], [], []
prev = None; i = 0
kernel = np.ones((3, 3), np.uint8)
while i < a.max_frames and time.time() - t_start < a.time_limit:
    buf = p.stdout.read(FS)
    if len(buf) < FS: break
    g = a.start + i
    fr = np.frombuffer(buf, np.uint8).reshape(H, W, 3)
    gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
    if g % a.det_every == 0:
        pe, ba = yolo(fr)
        if len(pe): P.append(np.c_[np.full(len(pe), g, np.float32), pe])
        if len(ba): YB.append(ball_rows(g, ba, fr))
    elif a.ball_every and g % a.ball_every == 0:
        _, ba = yolo(fr)
        if len(ba): YB.append(ball_rows(g, ba, fr))
    if prev is not None and g % 2 == 0:
        d = cv2.absdiff(gray, prev)
        hsv = cv2.cvtColor(fr, cv2.COLOR_BGR2HSV)
        white = (hsv[:, :, 2] > 140) & (hsv[:, :, 1] < 90)
        m = ((d > 22) & white).astype(np.uint8)
        m[:BAND0 + 20] = 0                      # ignore sky / fence band
        m = cv2.dilate(m, kernel)
        n, lab, st, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
        if n > 1:
            area = st[1:, cv2.CC_STAT_AREA]; bw = st[1:, cv2.CC_STAT_WIDTH]; bh = st[1:, cv2.CC_STAT_HEIGHT]
            ok = (area >= 4) & (area <= 140) & (bw <= 26) & (bh <= 26)
            rows = []
            for j in np.nonzero(ok)[0] + 1:
                x0, y0, w0, h0 = st[j, 0], st[j, 1], st[j, 2], st[j, 3]
                mk = lab[y0:y0 + h0, x0:x0 + w0] == j
                vmax = float(gray[y0:y0 + h0, x0:x0 + w0][mk].max()); dm = float(d[y0:y0 + h0, x0:x0 + w0][mk].max())
                rows.append((g, cen[j][0] * S, cen[j][1] * S, float(st[j, cv2.CC_STAT_AREA]), vmax, dm))
            if len(rows) > 40:
                rows.sort(key=lambda r: -r[5]); rows = rows[:40]
            C.extend(rows)
    prev = gray
    i += 1
p.kill()
np.savez_compressed(a.out,
    P=np.concatenate(P) if P else np.zeros((0, 6), np.float32),
    YB=np.concatenate(YB) if YB else np.zeros((0, 10), np.float32),
    C=np.array(C, np.float32).reshape(-1, 6),
    meta=np.array([a.start, a.start + i, a.fps, a.ball_every, ANALYSIS_VERSION], np.float64))
el = time.time() - t_start
print(f"done start={a.start} frames={i} next={a.start + i} time={el:.1f}s fps={i / el:.1f} persons={sum(len(x) for x in P)} cands={len(C)}")
