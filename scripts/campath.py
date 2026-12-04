"""Virtual camera path: follow the ball when a confident ball track exists, otherwise the players' action point."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from track import person_tracks, boxes_at, filter_candidates, link_tracklets
from ballpath import perspective_fit, score_tracklets, assemble, ball_series
from balltrack import yolo_candidates, link as link_yolo, score as score_yolo, in_zones, risky_rows

OUT_W, OUT_H = 1920, 1080
MAX_W = 1920                       # all coordinates live in a 1920x1080 space

def confident_ball(tracklets):
    return [t for t in tracklets if t['n'] >= 8 and t['straight'] >= 0.8 and t['speed'] >= 6]

def ball_track(good, f0, f1):
    """Per-frame ball position (NaN where unknown) from confident tracklets."""
    n = f1 - f0
    bx = np.full(n, np.nan); by = np.full(n, np.nan); bs = np.zeros(n)
    for t in good:
        p = t['pts']; fr = p[:, 0]
        a = int(max(fr[0], f0)); b = int(min(fr[-1], f1 - 1))
        if b < a: continue
        ff = np.arange(a, b + 1)
        xs = np.interp(ff, fr, p[:, 1]); ys = np.interp(ff, fr, p[:, 2])
        sc = t['score']
        for k, f in enumerate(ff):
            i = f - f0
            if sc > bs[i]: bx[i], by[i], bs[i] = xs[k], ys[k], sc
    return bx, by

def fill_from_blobs(bx, by, bc, bchains, f0, f1, fps, hfun):
    """White-blob chains (made for small, far balls) fill time the YOLO track leaves empty. With a working YOLO track
    a blob chain must meet it plausibly on both sides (otherwise it is usually a sock, a line or a shadow); when YOLO
    tracks almost nothing (far camera, tiny ball) the blob chains are used as they are. Edits bx/by/bc in place;
    returns frames filled."""
    known = ~np.isnan(bx); idx = np.flatnonzero(known); filled = 0
    far = known.mean() < 0.05
    for c in bchains:
        sx, sy, sc = ball_series([c], f0, f1)
        m = ~np.isnan(sx) & ~known
        if not m.any(): continue
        fr = np.flatnonzero(m); ok = far; sides = 0
        if not far:
            ok = True
            for e, k in ((fr[0], idx[(idx < fr[0]) & (idx >= fr[0] - 1.5 * fps)][-1:]),
                         (fr[-1], idx[(idx > fr[-1]) & (idx <= fr[-1] + 1.5 * fps)][:1])):
                if not len(k): ok = False; continue
                k = int(k[0]); gap = abs(e - k) / fps
                h = float(hfun(max(by[k], sy[e]) + 6))
                if np.hypot(bx[k] - sx[e], by[k] - sy[e]) > (2.5 + 6.0 * gap) * h + 25: ok = False
        if ok:
            bx[m], by[m], bc[m] = sx[m], sy[m], sc[m]; filled += int(m.sum())
    return filled

def compute_path(P, C, f0, f1, fps, field_y0=405, info=None, other_fn=None, lost_floor=1650, det_step=15, min_w=1152, YB=None, follow_w=None, hold=False, zones=None):
    MIN_W = min_w
    if len(C):
        C = C[(C[:, 1] > 25) & (C[:, 1] < 1895)]            # blobs cut by the frame edge: half people, flags
    if zones and len(C):
        C = C[~in_zones(C[:, 1], C[:, 2], zones)]           # areas the user marked as 'never the ball'
    frames, byf, tid = person_tracks(P, step=det_step)
    hfun = perspective_fit(P)
    Cf = filter_candidates(C, frames, byf, tid, field_y0=field_y0)
    def near_fn(f, x, y):
        B = boxes_at(f, frames, byf, tid)
        if len(B) == 0: return 99.0
        h = np.maximum(B[:, 3] - B[:, 1], 20)
        return float(np.min(np.hypot((B[:, 0] + B[:, 2]) / 2 - x, B[:, 3] - y) / h))
    def attach_fn(p):
        """True when the tracklet stays within ~1.3 body heights of one player and moves at that player's speed."""
        idx = np.linspace(0, len(p) - 1, min(len(p), 5)).astype(int)
        close = 0; same_v = 0
        for k in idx:
            f, x, y = int(p[k, 0]), p[k, 1], p[k, 2]
            B = boxes_at(f, frames, byf, tid)
            if len(B) == 0: return False
            h = np.maximum(B[:, 3] - B[:, 1], 20)
            dn = np.hypot((B[:, 0] + B[:, 2]) / 2 - x, B[:, 3] - y) / h
            j = int(np.argmin(dn))
            if dn[j] < 1.3: close += 1
            k2 = min(k + 1, len(p) - 1); k1 = max(k2 - 1, 0)
            vt = (p[k2, 1:3] - p[k1, 1:3]) / max(p[k2, 0] - p[k1, 0], 1)
            vp = B[j, 4:6]
            if np.hypot(*(vt - vp)) < 0.6 * max(np.hypot(*vt), 1.0): same_v += 1
        return close >= len(idx) - 1 and same_v >= len(idx) // 2 + 1
    good = score_tracklets(link_tracklets(Cf), hfun, fps, near_fn=near_fn, attach_fn=attach_fn, other_fn=other_fn)
    for t in good:
        t.setdefault('strong', True); t.setdefault('src', 'blob')
    # YOLO ball boxes -> tracklets (several at once) -> scored -> chains that hold a clear ball; the white-blob chains
    # (made for small, far balls) only fill time the YOLO track leaves empty
    Q = yolo_candidates(YB, f0, f1, fps, field_y0, hfun, frames, byf, tid, zones=zones)
    ygood = score_yolo(link_yolo(Q, fps), attach_fn=attach_fn)
    ychains = assemble(ygood, fps, valid=lambda parts: any(p['strong'] for p in parts), extend=True, trim=True)
    bchains = assemble(good, fps)
    bx, by, bc = ball_series(ychains, f0, f1)
    nfill = fill_from_blobs(bx, by, bc, bchains, f0, f1, fps, hfun)
    if info is not None:
        info.update(n_good=len(good), n_yolo=len(ygood), yolo_chains=len(ychains), blob_chains=len(bchains), blob_fill=nfill,
                    verify_rows=risky_rows(ychains, ygood))
    n = f1 - f0
    ax = np.zeros(n); ay = np.zeros(n); hm = np.zeros(n); sx = np.zeros(n)
    seed = None
    for i in range(n):
        if not np.isnan(bx[i]):
            seed = np.array([bx[i], by[i]])          # last known ball position anchors the search
        B = boxes_at(f0 + i, frames, byf, tid, step=det_step)
        if len(B):
            h = B[:, 3] - B[:, 1]
            on = (B[:, 3] < 1065) & (h < 330)          # drop people cut off at the bottom edge (spectators by the camera)
            B, h = B[on], h[on]
        if len(B) == 0:
            ax[i], ay[i], hm[i], sx[i] = (ax[i - 1], ay[i - 1], hm[i - 1], sx[i - 1]) if i else (960, 540, 60, 300); continue
        cx = (B[:, 0] + B[:, 2]) / 2; cy = B[:, 3] - 0.35 * h
        sp = np.hypot(B[:, 4], B[:, 5]) * fps / np.maximum(h, 10)      # body heights per second
        ws = 0.4 + np.clip(sp, 0, 3) / 3 * 1.6
        if seed is None:
            seed = np.array([(ws * cx).sum() / ws.sum(), (ws * cy).sum() / ws.sum()])
        c = seed.copy()
        for _ in range(4):                               # mean-shift towards the local cluster of active players
            dn = np.hypot(cx - c[0], cy - c[1]) / np.maximum(h, 25)   # distance in body heights
            w = ws * np.exp(-0.5 * (dn / 7.0) ** 2)
            if w.sum() < 1e-3: w = ws
            c = np.array([(w * cx).sum() / w.sum(), (w * cy).sum() / w.sum()])
        ax[i], ay[i] = c
        seed = 0.97 * seed + 0.03 * c if not np.isnan(bx[i]) else c
        near = np.hypot(cx - c[0], cy - c[1]) / np.maximum(h, 25) < 8
        hm[i] = np.median(h[near]) if near.any() else np.median(h)
        sx[i] = np.sqrt((w * (cx - c[0]) ** 2).sum() / w.sum())
    # target: ball where tracked, else the local action point (anchored on the last ball position)
    has_b = ~np.isnan(bx)
    tx = np.where(has_b, bx, ax); ty = np.where(has_b, by, ay)
    # when the ball is lost: keep looking where it was heading (decaying hold), then hand over to the players
    last = None; vel = np.zeros(2); tau = 0
    for i in range(n):
        if has_b[i]:
            if i > 0 and has_b[i - 1]:
                vel = 0.8 * vel + 0.2 * np.array([bx[i] - bx[i - 1], by[i] - by[i - 1]])
            last = np.array([bx[i], by[i]]); tau = 0
        elif last is not None:
            tau += 1
            pred = last + vel * min(tau, 0.5 * fps)
            w = np.exp(-tau / (1.5 * fps))
            tx[i] = w * pred[0] + (1 - w) * ax[i]; ty[i] = w * pred[1] + (1 - w) * ay[i]
    # confidence: 1 while the ball is seen, decays ~1.5 s after it is lost
    conf = np.zeros(n); c = 0.0
    for i in range(n):
        c = max(bc[i], c * np.exp(-1.0 / (1.5 * fps)))
        conf[i] = c
    conf = gaussian_filter1d(conf, 0.3 * fps, mode='nearest')
    # calm camera when unsure: blend a lightly smoothed target (ball seen) with a heavily smoothed one (ball lost)
    txf = gaussian_filter1d(tx, 0.4 * fps, mode='nearest'); tyf = gaussian_filter1d(ty, 0.6 * fps, mode='nearest')
    txs = gaussian_filter1d(tx, 1.2 * fps, mode='nearest'); tys = gaussian_filter1d(ty, 1.4 * fps, mode='nearest')
    tx = conf * txf + (1 - conf) * txs; ty = conf * tyf + (1 - conf) * tys
    # zoom slowly out while the ball is not confirmed, back in when it is found again
    base = np.clip(np.maximum(17 * hm, 1.6 * sx + 500), MIN_W, MAX_W)
    if follow_w: base = np.minimum(base, max(follow_w, MIN_W))     # cap the framing while the ball is seen (close-up cameras)
    if hold:
        # ball lost -> wait right where it was last seen, same zoom, until it shows up again (no drifting, no zoom-out)
        seen = np.nonzero(has_b)[0]
        if len(seen) == 0:                               # no ball at all: one calm, still shot of the play
            tx = np.full(n, np.median(ax)); ty = np.full(n, np.median(ay))
            wz = np.full(n, float(np.clip(lost_floor, MIN_W, MAX_W)))
        else:
            k = np.maximum.accumulate(np.where(has_b, np.arange(n), -1))
            k[k < 0] = seen[0]                           # before the first sighting: wait where it first shows up
            tx = gaussian_filter1d(bx[k], 0.4 * fps, mode='nearest'); ty = gaussian_filter1d(by[k], 0.6 * fps, mode='nearest')
            wz = gaussian_filter1d(base[k], 1.0 * fps, mode='nearest')
    else:
        lost_w = np.clip(np.maximum(2.4 * sx + 700, lost_floor), base, MAX_W)   # when lost: ease out to a wide view that holds the play
        wz = conf * base + (1 - conf) * lost_w
        wz = gaussian_filter1d(wz, 1.0 * fps, mode='nearest')
    hz = wz * 9 / 16
    cx = np.clip(tx, wz / 2, OUT_W - wz / 2)
    cy = np.clip(ty + 0.12 * hz, hz / 2, OUT_H - hz / 2)
    return dict(cx=cx, cy=cy, w=wz, h=hz, bx=bx, by=by, ax=ax, ay=ay, conf=conf)
