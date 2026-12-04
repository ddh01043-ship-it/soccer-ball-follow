"""Pass 2 (offline): person tracks, ball tracklets, action target and smooth virtual-camera path."""
import numpy as np

def person_tracks(P, step=15):
    """Greedy link person boxes between consecutive detection frames. Returns dict frame->(boxes, track_ids) and velocity per box."""
    if len(P) == 0: return np.zeros(0, int), {}, {}
    frames = np.unique(P[:, 0]).astype(int)
    byf = {f: P[P[:, 0] == f, 1:6] for f in frames}
    tid = {}; nxt = 0; prev_f = None
    for f in frames:
        b = byf[f]; ids = -np.ones(len(b), int)
        if prev_f is not None and f - prev_f <= step * 2 and len(byf[prev_f]):
            pb = byf[prev_f]; pids = tid[prev_f]
            cx, cy = (b[:, 0] + b[:, 2]) / 2, b[:, 3]
            pcx, pcy = (pb[:, 0] + pb[:, 2]) / 2, pb[:, 3]
            ph = pb[:, 3] - pb[:, 1]
            D = np.hypot(cx[:, None] - pcx[None], cy[:, None] - pcy[None]) / np.maximum(ph[None], 20)
            hr = (b[:, 3] - b[:, 1])[:, None] / np.maximum(ph[None], 1)
            D = np.where((hr > 0.6) & (hr < 1.65), D, 99.0)
            used = set()
            for k in np.argsort(D, axis=None):
                i, j = np.unravel_index(k, D.shape)
                if D[i, j] > 2.5 * step / 15: break
                if ids[i] >= 0 or j in used: continue
                ids[i] = pids[j]; used.add(j)
        for i in range(len(b)):
            if ids[i] < 0: ids[i] = nxt; nxt += 1
        tid[f] = ids; prev_f = f
    fill_gaps(frames, byf, tid, step)
    return frames, byf, tid

def fill_gaps(frames, byf, tid, step=15):
    """YOLO sometimes misses a fast or blurred player for one detection frame. Join a track that ends at f with a new
    track that starts at f+2*step when the positions line up, and insert the interpolated box at f+step."""
    fset = set(int(f) for f in frames)
    for f in frames:
        f = int(f); fm, f2 = f + step, f + 2 * step
        if fm not in fset or f2 not in fset: continue
        ids_m = set(tid[fm].tolist()); ids_2 = set(tid[f2].tolist())
        ended = [k for k, t in enumerate(tid[f]) if t not in ids_m]
        started = [k for k, t in enumerate(tid[f2]) if t not in ids_m and t not in set(tid[f].tolist())]
        if not ended or not started: continue
        b0 = byf[f][ended]; b2 = byf[f2][started]
        h0 = np.maximum(b0[:, 3] - b0[:, 1], 20)
        D = np.hypot(((b0[:, 0] + b0[:, 2]) / 2)[:, None] - ((b2[:, 0] + b2[:, 2]) / 2)[None],
                     b0[:, 3][:, None] - b2[:, 3][None]) / h0[:, None]
        hr = (b2[:, 3] - b2[:, 1])[None] / h0[:, None]
        D = np.where((hr > 0.6) & (hr < 1.65), D, 99.0)
        used0, used2 = set(), set()
        for k in np.argsort(D, axis=None):
            i, j = np.unravel_index(k, D.shape)
            if D[i, j] > 4.5 * step / 15: break
            if i in used0 or j in used2: continue
            used0.add(i); used2.add(j)
            t_old = tid[f][ended[i]]; t_new = tid[f2][started[j]]
            tid[f2][started[j]] = t_old                      # same player
            mid = (byf[f][ended[i]] + byf[f2][started[j]]) / 2
            byf[fm] = np.vstack([byf[fm], mid[None]])
            tid[fm] = np.append(tid[fm], t_old)

def boxes_at(f, frames, byf, tid, step=15):
    """Linearly interpolated person boxes at frame f (x1,y1,x2,y2,vx,vy per box, velocities in px/frame)."""
    if len(frames) == 0: return np.zeros((0, 6), np.float32)
    i = np.searchsorted(frames, f, side="right") - 1
    if i < 0: i = 0
    f0 = frames[i]; f1 = frames[min(i + 1, len(frames) - 1)]
    b0, b1 = byf[f0], byf[f1]; id0, id1 = tid[f0], tid[f1]
    out = []
    a = 0.0 if f1 == f0 else (f - f0) / (f1 - f0)
    m1 = {t: k for k, t in enumerate(id1)}
    for k, t in enumerate(id0):
        if t in m1 and f1 != f0:
            bb = b1[m1[t]]; v = (bb[:4] - b0[k, :4]) / (f1 - f0)
            box = b0[k, :4] * (1 - a) + bb[:4] * a
            out.append([*box, (v[0] + v[2]) / 2, (v[1] + v[3]) / 2])
        else:
            out.append([*b0[k, :4], 0.0, 0.0])
    return np.array(out, np.float32).reshape(-1, 6)

def static_mask_yolo_balls(YB, min_frac=0.15):
    """Drop YOLO 'balls' that sit at the same spot in many detection frames (lights, spare balls)."""
    if len(YB) == 0: return YB
    c = np.c_[(YB[:, 1] + YB[:, 3]) / 2, (YB[:, 2] + YB[:, 4]) / 2]
    nf = len(np.unique(YB[:, 0]))
    keep = np.ones(len(YB), bool)
    for i in range(len(YB)):
        near = np.hypot(c[:, 0] - c[i, 0], c[:, 1] - c[i, 1]) < 12
        if len(np.unique(YB[near, 0])) > max(4, min_frac * nf): keep[i] = False
    return YB[keep]

def filter_candidates(C, frames, byf, tid, field_y0=380):
    """Remove white moving blobs that belong to players (inside interpolated person boxes) or lie off the pitch."""
    keep = np.zeros(len(C), bool)
    cache = {}
    for i, (f, x, y, area, vmax, dm) in enumerate(C):
        f = int(f)
        if y < field_y0: continue
        if f not in cache: cache[f] = boxes_at(f, frames, byf, tid)
        B = cache[f]
        if len(B):
            w = B[:, 2] - B[:, 0]; h = B[:, 3] - B[:, 1]
            inside = (x > B[:, 0] - 0.15 * w - 4) & (x < B[:, 2] + 0.15 * w + 4) & (y > B[:, 1] - 0.05 * h) & (y < B[:, 3] + 0.02 * h + 2)
            if inside.any(): continue
        keep[i] = True
    return C[keep]

def link_tracklets(C, step=2, max_gap=3):
    """Constant-velocity nearest-neighbour linking of candidates (frame,x,y,...) into tracklets."""
    frames = np.unique(C[:, 0]).astype(int)
    active, done = [], []
    for f in frames:
        cs = C[C[:, 0] == f]
        pts = cs[:, 1:3]
        used = np.zeros(len(cs), bool)
        # predict and assign, longest tracklets first
        active.sort(key=lambda t: -len(t))
        still = []
        for t in active:
            last = t[-1]; dtf = f - last[0]
            if dtf > max_gap * step: done.append(t); continue
            if len(t) >= 2:
                v = (np.array(t[-1][1:3]) - np.array(t[-2][1:3])) / max(t[-1][0] - t[-2][0], 1)
            else:
                v = np.zeros(2)
            pred = np.array(last[1:3]) + v * dtf
            sp = np.hypot(*v) * dtf
            gate = 28 + 0.7 * sp if len(t) >= 2 else 70
            if len(pts):
                d = np.hypot(pts[:, 0] - pred[0], pts[:, 1] - pred[1]); d[used] = 1e9
                j = int(np.argmin(d))
                if d[j] < gate:
                    used[j] = True; t.append(cs[j].tolist()); still.append(t); continue
            still.append(t)
        for j in np.nonzero(~used)[0]:
            still.append([cs[j].tolist()])
        active = still
    done.extend(active)
    out = []
    for t in done:
        a = np.array(t)
        if len(a) < 4: continue
        disp = np.hypot(*(a[-1, 1:3] - a[0, 1:3]))
        steps = np.hypot(np.diff(a[:, 1]), np.diff(a[:, 2]))
        path = steps.sum()
        dur = a[-1, 0] - a[0, 0]
        if disp < 25 or dur <= 0: continue
        straight = disp / max(path, 1e-6)
        speed = path / dur
        out.append(dict(pts=a, n=len(a), disp=disp, straight=straight, speed=speed, f0=a[0, 0], f1=a[-1, 0],
                        score=len(a) * straight * min(speed / 4, 2) * (a[:, 4].mean() / 200)))
    return out
