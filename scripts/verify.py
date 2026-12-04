"""Targeted zoomed second look: after a first ball path is planned, only the risky ball boxes are re-checked.

For each box, the area around it in the 1080p frame (320x320 px) is enlarged 1.8x and run through YOLO again. A real
ball stays a ball; white or coloured shoes, hands and heads mostly drop to ~0. Only a few dozen boxes per minute are
checked (chain starts, boxes on a player, short pieces), so this costs seconds, not minutes."""
import os, subprocess
from concurrent.futures import ThreadPoolExecutor
import numpy as np, cv2

VZ, VN = 320, 576            # crop of the 1080p frame, enlarged to the model's 576 px height


def _frame(video, ts):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{max(ts, 0):.4f}", "-i", video, "-frames:v", "1",
                          "-vf", "scale=1920:1080", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True).stdout
    if len(raw) < 1920 * 1080 * 3: return None
    return np.frombuffer(raw, np.uint8).reshape(1080, 1920, 3)


def zoom_check(video, t0, fps, frames, xs, ys, model, threads=2, workers=6):
    """Second-look ball confidence for each (frame, x, y); NaN where the frame could not be read."""
    import onnxruntime as ort
    out = np.full(len(frames), np.nan)
    if len(frames) == 0: return out
    so = ort.SessionOptions(); so.intra_op_num_threads = threads
    sess = ort.InferenceSession(model, so, providers=["CPUExecutionProvider"]); iname = sess.get_inputs()[0].name
    uniq = sorted(set(int(f) for f in frames))
    with ThreadPoolExecutor(max_workers=workers) as ex:              # frame grabs in parallel (seek + decode)
        imgs = dict(zip(uniq, ex.map(lambda f: _frame(video, t0 + f / fps), uniq)))
    jobs = []
    for i, (f, x, y) in enumerate(zip(frames, xs, ys)):
        img = imgs.get(int(f))
        if img is None: continue
        x0 = int(np.clip(x - VZ / 2, 0, 1920 - VZ)); y0 = int(np.clip(y - VZ / 2, 0, 1080 - VZ))
        crop = cv2.resize(img[y0:y0 + VZ, x0:x0 + VZ], (VN, VN), interpolation=cv2.INTER_LINEAR)
        jobs.append((i, crop, (x - x0) * VN / VZ, (y - y0) * VN / VZ))
    for s in range(0, len(jobs), 2):                                   # two crops side by side per model run
        pair = jobs[s:s + 2]
        canvas = np.full((576, 1280, 3), 114, np.uint8)
        for k, (_, crop, _, _) in enumerate(pair):
            canvas[:, k * VN:(k + 1) * VN] = crop
        t = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        res = sess.run(None, {iname: np.ascontiguousarray(t)})[0][0]
        b = res[:4].T; sb = res[4 + 32]
        for k, (i, _, cx, cy) in enumerate(pair):
            near = np.hypot(b[:, 0] - (k * VN + cx), b[:, 1] - cy) < 30 * VN / VZ
            out[i] = float(sb[near].max()) if near.any() else 0.0
    return out


def cached_zoom_check(cache_path, video, t0, fps, YB, rows, model):
    """zoom_check for YB rows, remembering results in the work folder so a re-run does not seek again."""
    done = {}
    if os.path.exists(cache_path):
        d = np.load(cache_path)
        done = {(int(f), round(float(x)), round(float(y))): float(z) for f, x, y, z in d["v"]}
    key = lambda r: (int(YB[r, 0]), round(float((YB[r, 1] + YB[r, 3]) / 2)), round(float((YB[r, 2] + YB[r, 4]) / 2)))
    todo = [r for r in rows if key(r) not in done]
    if todo:
        f = YB[todo, 0]; x = (YB[todo, 1] + YB[todo, 3]) / 2; y = (YB[todo, 2] + YB[todo, 4]) / 2
        z = zoom_check(video, t0, fps, f, x, y, model)
        for r, zz in zip(todo, z):
            if not np.isnan(zz): done[key(r)] = float(zz)
        np.savez(cache_path, v=np.array([[k[0], k[1], k[2], v] for k, v in done.items()], float).reshape(-1, 4))
    return np.array([done.get(key(r), np.nan) for r in rows]), len(todo)
