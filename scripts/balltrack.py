"""Ball tracklets from YOLO 'sports ball' boxes, scored so that one consistent ball path can be chosen.

YOLO also calls white shoes, heads and far-line marks 'balls'. So no single detection is trusted: detections are linked
into tracklets (several may run at once), each tracklet is scored on how ball-like it is - confident, in the open, the
right size for its distance, moving freely instead of riding on one player's foot - and campath.assemble() keeps only
chains that contain at least one clearly ball-like ('strong') tracklet."""
import numpy as np
from track import boxes_at, static_mask_yolo_balls

BALL_K = 0.12            # reference ball size = BALL_K * player height at the same image row (real balls: 1.2-1.9x this)
ZOOM_YES, ZOOM_NO = 0.3, 0.1   # zoomed second look: >= YES is a ball, < NO is a shoe / hand / head


def parse_zones(specs):
    """['x1,y1,x2,y2', ...] (1080p pixels) -> list of 4-tuples."""
    out = []
    for s in specs or ():
        v = [float(t) for t in str(s).split(",")]
        if len(v) != 4: raise ValueError(f"--exclude needs x1,y1,x2,y2, got {s!r}")
        out.append((min(v[0], v[2]), min(v[1], v[3]), max(v[0], v[2]), max(v[1], v[3])))
    return out


def in_zones(x, y, zones):
    x = np.asarray(x, float); y = np.asarray(y, float); m = np.zeros(x.shape, bool)
    for x1, y1, x2, y2 in zones or ():
        m |= (x >= x1) & (x <= x2) & (y >= y1) & (y <= y2)
    return m


def yolo_candidates(YB, f0, f1, fps, field_y0, hfun, frames, byf, tid, zones=(), min_conf=0.12):
    """Rows: frame, x, y, size, conf, on_player, above_line, scale, size_ok, zoom_conf, yb_row.
    zoom_conf = ball confidence of the zoomed second look (verify.py), NaN when not taken; yb_row = row in YB.
    scale = expected player height (px) at the ball's ground row; above_line = higher than the far touchline (a lofted
    ball, or the fence/lights - such candidates may only extend a tracklet, never start one)."""
    if YB is None or len(YB) == 0: return np.zeros((0, 11))
    ncol = YB.shape[1]
    YB = np.c_[YB, np.arange(len(YB))]                   # remember the source row (for targeted second looks)
    blk = int(60 * fps)                                  # static check per minute, so long runs still drop spare balls
    parts = [static_mask_yolo_balls(YB[(YB[:, 0] >= b) & (YB[:, 0] < b + blk)])
             for b in range(int(YB[:, 0].min()), int(YB[:, 0].max()) + 1, blk)]
    parts = [q for q in parts if len(q)]
    if not parts: return np.zeros((0, 11))
    Y = np.concatenate(parts)
    x = (Y[:, 1] + Y[:, 3]) / 2; y = (Y[:, 2] + Y[:, 4]) / 2
    sz = np.maximum(Y[:, 3] - Y[:, 1], Y[:, 4] - Y[:, 2]); c = Y[:, 5]
    k = (Y[:, 0] >= f0) & (Y[:, 0] < f1) & (c >= min_conf) & (y > 20) & ~in_zones(x, y, zones)
    Y, x, y, sz, c = Y[k], x[k], y[k], sz[k], c[k]
    zc = Y[:, 6] if ncol > 6 else np.full(len(Y), np.nan)
    sat = Y[:, 8] if ncol > 9 else np.full(len(Y), np.nan)              # colour saturation of the box centre
    src = Y[:, ncol]
    above = y < field_y0
    scale = hfun(np.maximum(y, field_y0) + 6)
    ratio = sz / np.maximum(BALL_K * scale, 8.0)       # YOLO boxes never get much smaller than ~8 px
    size_ok = (ratio >= 0.5) & (ratio <= np.where(above, 4.0, 2.2))
    on = np.zeros(len(Y), bool); cache = {}
    for i, f in enumerate(Y[:, 0].astype(int)):
        if f not in cache: cache[f] = boxes_at(f, frames, byf, tid)
        B = cache[f]
        if len(B):
            on[i] = bool(np.any((x[i] >= B[:, 0] - 5) & (x[i] <= B[:, 2] + 5) & (y[i] >= B[:, 1]) & (y[i] <= B[:, 3] + 8)))
    # this video's ball colour, learnt from confident boxes in the open (any ball colour works); a box sitting on a
    # player must match it - coloured shoes can fool even the zoomed second look
    has = ~np.isnan(sat)
    anchor = has & ~on & ~above & (c >= 0.5) & (np.isnan(zc) | (zc >= ZOOM_YES))
    if anchor.sum() >= 8:
        med = float(np.median(sat[anchor])); tol = max(2.5 * 1.4826 * float(np.median(np.abs(sat[anchor] - med))), 25.0)
    else:
        med, tol = 45.0, 35.0                              # too few to learn from: assume a mostly white ball
    colour_off = has & on & (np.abs(sat - med) > tol)
    # the zoomed second look says 'not a ball': drop it when it sits on a player (shoe, hand, head) or is a weak box in
    # the open (line, shadow) - otherwise one tracklet drifts from the ball onto a shoe next to it
    no = ~np.isnan(zc) & (zc < ZOOM_NO)
    drop = (no & (on | (c < 0.5))) | colour_off
    Y, x, y, sz, c, on, above, scale, size_ok, zc, src = (v[~drop] for v in (Y, x, y, sz, c, on, above, scale, size_ok, zc, src))
    Q = np.c_[Y[:, 0], x, y, sz, c, on, above, scale, size_ok, zc, src].astype(float)
    Q = Q[np.lexsort((-Q[:, 4], Q[:, 0]))]               # by frame, most confident first
    keep = np.ones(len(Q), bool)                         # one ball can come out as two overlapping boxes: keep one
    for i in range(1, len(Q)):
        j = i - 1
        while j >= 0 and Q[j, 0] == Q[i, 0]:
            if keep[j] and np.hypot(Q[i, 1] - Q[j, 1], Q[i, 2] - Q[j, 2]) < 0.6 * max(Q[i, 3], Q[j, 3]) + 4:
                keep[i] = False; break
            j -= 1
    return Q[keep]


def link(Q, fps, max_gap_s=0.4):
    """Several tracklets may run at once (ball, shoes, ...). Each candidate joins the tracklet whose constant-velocity
    prediction is nearest inside a perspective-scaled gate, otherwise it starts a new tracklet."""
    if len(Q) == 0: return []
    mg = max(2, int(round(max_gap_s * fps)))
    active, done = [], []
    for f in np.unique(Q[:, 0]).astype(int):
        R = Q[Q[:, 0] == f]
        keep = []
        for t in active:
            (done if f - t[-1][0] > mg else keep).append(t)
        active = keep
        pairs = []
        for ti, t in enumerate(active):
            last = np.asarray(t[-1]); dt = f - last[0]
            h = last[7]; s = max(last[3], BALL_K * h, 8.0)
            if len(t) >= 3:                                   # known motion: tight gate around the prediction
                v = (last[1:3] - np.asarray(t[-2][1:3])) / max(last[0] - t[-2][0], 1)
                gate = 2.5 * s + dt * (0.6 * np.hypot(*v) + 0.08 * h)
            else:                                             # just started: allow up to ~half a body height per frame
                v = (last[1:3] - np.asarray(t[-2][1:3])) / max(last[0] - t[-2][0], 1) if len(t) == 2 else np.zeros(2)
                gate = 2.5 * s + dt * 0.5 * h
            pred = last[1:3] + v * dt
            d = np.hypot(R[:, 1] - pred[0], R[:, 2] - pred[1])
            for ri in np.nonzero(d <= gate)[0]:
                pairs.append((d[ri] / gate, ti, int(ri)))
        used_t, used_r = set(), set()
        for _, ti, ri in sorted(pairs):
            if ti in used_t or ri in used_r: continue
            used_t.add(ti); used_r.add(ri); active[ti].append(R[ri].tolist())
        for ri in range(len(R)):
            if ri not in used_r and not R[ri, 6]:              # above the far line: may extend, never start
                active.append([R[ri].tolist()])
    done.extend(active)
    out = []
    for t in done:
        p = np.asarray(t, float)
        out.append(dict(pts=p, n=len(p), f0=p[0, 0], f1=p[-1, 0], hb=float(np.median(p[:, 7]))))
    return out


def risky_rows(chains, tracklets=(), per_piece=2):
    """YB rows worth a zoomed second look: pieces of the planned ball path that start a chain (the ball is found
    again), sit on a player (could be a shoe) or are short - plus longer pieces on a player that were left out (could be
    the ball being dribbled; a confirmed look makes them count). Already-checked pieces are skipped."""
    picks = []
    for ch in chains:
        for k, p in enumerate(ch["parts"]):
            if k == 0 or p["pts"][:, 5].mean() >= 0.5 or len(p["pts"]) <= 5: picks.append(p)
    used = {id(p) for ch in chains for p in ch["parts"]}
    picks += [t for t in tracklets if id(t) not in used and not t.get("strong") and len(t["pts"]) >= 6
              and t["pts"][:, 5].mean() >= 0.5]
    rows = set()
    for p in picks:
        q = p["pts"]
        if q.shape[1] < 11 or (~np.isnan(q[:, 9])).any(): continue
        for i in list({int(np.argmax(q[:, 4])), len(q) // 2})[:per_piece]:
            rows.add(int(q[i, 10]))
    return sorted(rows)


def score(tracklets, attach_fn=None):
    """q = evidence (scaled to the blob tracklets' range); strong = clearly a ball on its own.
    The zoomed second look, when present, overrides the guesswork: a confirmed ball counts even on a player's foot,
    a rejected box counts against the tracklet."""
    out = []
    for t in tracklets:
        p = t["pts"]; c = p[:, 4]; on = p[:, 5] > 0; up = p[:, 6] > 0; ok = p[:, 8] > 0; z = p[:, 9]
        seen = ~np.isnan(z)
        yes = seen & (z >= ZOOM_YES); no = seen & (z < ZOOM_NO)
        w = 3.0 * (c - 0.2) * np.where(on, 0.4, 1.0) * np.where(up, 0.6, 1.0) * np.where(ok, 1.0, 0.3)
        w = np.where(yes, 3.0 * (np.maximum(c, z) - 0.1), w)
        w = np.where(no, np.where(on, -1.0, -0.4), w)
        q = float(w.sum())
        free = int(np.sum(yes | (~on & ~up & ok & (c >= 0.4) & ~no)))   # clear evidence of a ball
        strong = free >= 3 or (free >= 2 and np.nanmax(np.r_[c, z]) >= 0.7)
        if seen.sum() >= 3 and no.sum() > yes.sum(): strong = False   # the second looks mostly disagree
        shoe = bool(on.mean() >= 0.8 and len(p) >= 3 and not yes.any() and
                    ((seen.sum() >= 2 and no.sum() >= 0.6 * seen.sum()) or (attach_fn is not None and attach_fn(p[:, :3]))))
        if shoe:
            q *= 0.3; strong = False                           # rides on one player's foot the whole time
        if q <= 0: continue
        if len(p) == 1 or (len(p) == 2 and not yes.any()): continue    # a lone box or two is not a track
        out.append(dict(t, q=q, strong=strong, free=free, shoe=shoe, src="yolo"))
    return out
