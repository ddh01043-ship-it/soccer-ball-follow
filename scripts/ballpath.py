"""Ball path assembly: perspective-aware tracklet scoring + DAG chaining so the track survives when the ball goes far."""
import numpy as np

def perspective_fit(P):
    """Expected player height (px) as a function of feet row y: h = a*y + b (robust fit)."""
    y = P[:, 4] if len(P) else np.zeros(0); h = P[:, 4] - P[:, 2] if len(P) else np.zeros(0)
    k = (y < 1060) & (h > 12)
    y, h = y[k], h[k]
    a, b = 0.5, -130.0                                   # typical side-on pitch camera; used when too few players
    if len(y) >= 8 and np.ptp(y) > 30:
        try:
            a, b = np.polyfit(y, h, 1)
            for _ in range(3):
                r = h - (a * y + b); s = np.median(np.abs(r)) * 1.5 + 1
                m = np.abs(r) < 2.5 * s
                if m.sum() < 4: break
                a, b = np.polyfit(y[m], h[m], 1)
        except (np.linalg.LinAlgError, ValueError):
            a, b = 0.5, -130.0
        if not np.isfinite(a) or a <= 0: a, b = 0.5, -130.0   # nonsense fit (e.g. all players at one depth)
    return lambda yy: np.maximum(a * np.asarray(yy) + b, 14.0)

def score_tracklets(tl, hfun, fps, near_fn=None, attach_fn=None, other_fn=None):
    out = []
    for t in tl:
        p = t['pts']
        hb = float(np.median(hfun(p[:, 2] + 6)))        # ball sits on/near the ground: use the row just below it
        nspeed = t['speed'] / hb * fps                   # body-heights per second
        ndisp = t['disp'] / hb
        t = dict(t, hb=hb, nspeed=nspeed, ndisp=ndisp)
        ok = (t['n'] >= 6 and t['straight'] >= 0.75 and nspeed >= 1.6 and ndisp >= 1.2)
        if ok:
            q = t['n'] * t['straight'] ** 2 * min(nspeed / 3, 2.0) * min(p[:, 4].mean() / 190, 1.2)
            if near_fn is not None:
                ds = near_fn(int(p[0, 0]), p[0, 1], p[0, 2]); de = near_fn(int(p[-1, 0]), p[-1, 1], p[-1, 2])
                if min(ds, de) < 2.5: q *= 1.4          # passes start/end at a player's feet
                elif min(ds, de) > 6: q *= 0.5          # far from everyone: likely noise or a stray ball
            if other_fn is not None and np.mean(other_fn(p[:, 1], p[:, 2])) > 0.5:
                q *= 0.4                                # in the other half while the play is in the filmed half
            if attach_fn is not None and attach_fn(p):
                q *= 0.25                               # moves along with one player (shoe/sock) -> weak evidence
            t['q'] = q
            out.append(t)
    return out

def _edge(A, B, fps, max_gap_s):
    """Cost of 'B continues A' (B starts after A ends, near where A was heading), or None if implausible.
    Joining a piece that is not clearly a ball on its own ('strong' False) needs it to be close in time and space."""
    gap = B['f0'] - A['f1']
    weak = not (A.get('strong', True) and B.get('strong', True))
    if gap < 1 or gap > (min(max_gap_s, 0.6) if weak else max_gap_s) * fps: return None
    pa = A['pts']
    v = (pa[-1, 1:3] - pa[max(0, len(pa) - 4), 1:3]) / max(pa[-1, 0] - pa[max(0, len(pa) - 4), 0], 1)
    pred = pa[-1, 1:3] + v * gap * 0.7
    d = np.hypot(*(B['pts'][0, 1:3] - pred))
    R = ((1.5 + 2.0 * gap / fps) * A['hb'] + 20) if weak else ((2.5 + 2.0 * gap / fps * 3) * A['hb'] + 25)
    if d > R: return None
    return 1.2 * d / A['hb'] + 4.0 * gap / fps

def _pos_at(t, f):
    p = t['pts']
    return np.array([np.interp(f, p[:, 0], p[:, 1]), np.interp(f, p[:, 0], p[:, 2])])

def _extend(chosen, g, used, fps, max_gap_s):
    """Attach unused tracklets that plausibly continue a chosen chain at either end: short dribble / receive pieces
    lose the longest-path contest to the chain on their own, and a split track of one ball may overlap a little
    (hand-over where both pieces see the ball at the same spot)."""
    f0s = np.array([t['f0'] for t in g], float); f1s = np.array([t['f1'] for t in g], float)
    def free(B, c):
        return not any(o is not c and not (B['f1'] < o['f0'] or B['f0'] > o['f1']) for o in chosen)
    changed = True
    while changed:
        changed = False
        for c in chosen:
            A = c['parts'][-1]; pick = None
            for j in np.nonzero(~used & (f1s > A['f1']) & (f0s > A['f0']) & (f0s <= A['f1'] + max_gap_s * fps))[0]:
                B = g[j]
                if B['f0'] > A['f1']:
                    cost = _edge(A, B, fps, max_gap_s)
                else:
                    d = np.hypot(*(_pos_at(A, B['f0']) - B['pts'][0, 1:3]))
                    cost = 1.2 * d / A['hb'] if d <= 0.5 * A['hb'] + 20 else None
                if cost is None or not free(B, c): continue
                if pick is None or (B['f0'], cost) < pick[0]: pick = ((B['f0'], cost), j)
            if pick:
                B = g[pick[1]]; used[pick[1]] = True
                if B['f0'] <= A['f1']:                       # hand-over: A stops where B takes the ball
                    pa = A['pts'][A['pts'][:, 0] < B['f0']]
                    c['parts'][-1] = dict(A, pts=pa, f1=pa[-1, 0])
                c['parts'].append(B); c['f1'] = B['f1']; changed = True
            H = c['parts'][0]; pick = None
            for j in np.nonzero(~used & (f1s <= H['f0'] - 1) & (f1s >= H['f0'] - max_gap_s * fps))[0]:
                W = g[j]
                cost = _edge(W, H, fps, max_gap_s)
                if cost is None or not free(W, c): continue
                if pick is None or (-W['f1'], cost) < pick[0]: pick = ((-W['f1'], cost), j)
            if pick:
                W = g[pick[1]]; used[pick[1]] = True
                c['parts'].insert(0, W); c['f0'] = W['f0']; changed = True

def _uncovered(parts, chosen, min_frames):
    """The pieces of a chain that do not overlap already chosen chains (split wherever a chosen chain lies between)."""
    cov = [(c['f0'], c['f1']) for c in chosen]
    pts = sorted((r[0], k, i) for k, p in enumerate(parts) for i, r in enumerate(p['pts']))
    pieces, cur, prev = [], [], None
    for f, k, i in pts:
        hit = any(a <= f <= b for a, b in cov)
        gap_hit = prev is not None and any(prev < b and a < f for a, b in cov)
        if hit or gap_hit:
            if cur: pieces.append(cur)
            cur = []
        if not hit: cur.append((k, i))
        prev = f
    if cur: pieces.append(cur)
    out = []
    for pc in pieces:
        frames = [parts[k]['pts'][i, 0] for k, i in pc]
        if len(pc) < 4 or frames[-1] - frames[0] < min_frames: continue
        new_parts = []
        for k in sorted({k for k, _ in pc}):
            rows = sorted(i for kk, i in pc if kk == k)
            q = parts[k]['pts'][rows]
            new_parts.append(dict(parts[k], pts=q, f0=q[0, 0], f1=q[-1, 0], n=len(q)))
        out.append(dict(f0=new_parts[0]['f0'], f1=new_parts[-1]['f1'], parts=new_parts, score=0.0))
    return out

def assemble(good, fps, max_gap_s=1.2, valid=None, extend=False, trim=False):
    """Longest-path over tracklets ordered in time; an edge A->B exists when B starts soon after A ends near
    where A's motion was heading. Returns the chosen tracklets in time order.
    valid(parts) -> bool: a chain that fails it is not used (e.g. it holds no clearly ball-like tracklet).
    extend: afterwards attach unused tracklets that plausibly continue a chosen chain (see _extend).
    trim: a chain that overlaps a chosen one keeps its non-overlapping pieces (>= 0.4 s) instead of being dropped -
          one ball is often split into overlapping tracklets."""
    if not good: return []
    g = sorted(good, key=lambda t: t['f0'])
    n = len(g)
    f1s = np.array([t['f1'] for t in g], float)
    best = np.array([t['q'] for t in g], float); prev = -np.ones(n, int)
    for j in range(n):
        B = g[j]
        for i in np.nonzero((f1s[:j] <= B['f0'] - 1) & (f1s[:j] >= B['f0'] - max_gap_s * fps))[0]:
            cost = _edge(g[i], B, fps, max_gap_s)
            if cost is None: continue
            val = best[i] + B['q'] - cost
            if val > best[j]: best[j] = val; prev[j] = i
    # pick chains greedily: highest-scoring chain end first, then fill remaining non-overlapping time
    chosen = []; used = np.zeros(n, bool)
    for j in np.argsort(-best):
        if used[j]: continue
        chain = []; k = j
        while k >= 0 and not used[k]:
            chain.append(k); k = prev[k]
        if valid is not None and not valid([g[k] for k in reversed(chain)]):
            continue                                     # leave its tracklets free for other chains
        f0, f1 = g[chain[-1]]['f0'], g[chain[0]]['f1']
        if any(not (f1 < c['f0'] or f0 > c['f1']) for c in chosen):
            for k in chain: used[k] = True
            if trim:
                for piece in _uncovered([g[k] for k in reversed(chain)], chosen, 0.4 * fps):
                    if valid is None or valid(piece['parts']): chosen.append(piece)
            continue
        for k in chain: used[k] = True
        chosen.append(dict(f0=f0, f1=f1, parts=[g[k] for k in reversed(chain)], score=best[j]))
    if extend and chosen:
        _extend(chosen, g, used, fps, max_gap_s)
    chosen.sort(key=lambda c: c['f0'])
    return chosen

def ball_series(chains, f0, f1):
    """Per-frame ball x, y and confidence (1 on observed points, 0.7 inside gaps of a chain, NaN outside)."""
    n = f1 - f0
    bx = np.full(n, np.nan); by = np.full(n, np.nan); bc = np.zeros(n)
    for c in chains:
        pts = np.concatenate([t['pts'][:, :3] for t in c['parts']])     # frame, x, y (blob and YOLO rows differ)
        pts = pts[np.argsort(pts[:, 0])]
        fr = pts[:, 0]
        a = int(max(fr[0], f0)); b = int(min(fr[-1], f1 - 1))
        if b < a: continue
        ff = np.arange(a, b + 1)
        bx[ff - f0] = np.interp(ff, fr, pts[:, 1]); by[ff - f0] = np.interp(ff, fr, pts[:, 2])
        obs = np.zeros(len(ff)); 
        for t in c['parts']:
            m = (ff >= t['f0']) & (ff <= t['f1']); obs[m] = 1.0
        bc[ff - f0] = np.where(obs > 0, 1.0, 0.7)
    return bx, by, bc
