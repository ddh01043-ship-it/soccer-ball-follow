"""Ball path assembly: perspective-aware tracklet scoring + DAG chaining so the track survives when the ball goes far."""
import numpy as np

def perspective_fit(P):
    """Expected player height (px) as a function of feet row y: h = a*y + b (robust fit)."""
    y = P[:, 4]; h = P[:, 4] - P[:, 2]
    k = (y < 1060) & (h > 12)
    y, h = y[k], h[k]
    a, b = np.polyfit(y, h, 1)
    for _ in range(3):
        r = h - (a * y + b); s = np.median(np.abs(r)) * 1.5 + 1
        m = np.abs(r) < 2.5 * s
        a, b = np.polyfit(y[m], h[m], 1)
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

def assemble(good, fps, max_gap_s=1.2):
    """Longest-path over tracklets ordered in time; an edge A->B exists when B starts soon after A ends near
    where A's motion was heading. Returns the chosen tracklets in time order."""
    if not good: return []
    g = sorted(good, key=lambda t: t['f0'])
    n = len(g)
    best = np.array([t['q'] for t in g], float); prev = -np.ones(n, int)
    for j in range(n):
        B = g[j]
        for i in range(j):
            A = g[i]
            gap = B['f0'] - A['f1']
            if gap < 1 or gap > max_gap_s * fps: continue
            pa = A['pts']
            v = (pa[-1, 1:3] - pa[max(0, len(pa) - 4), 1:3]) / max(pa[-1, 0] - pa[max(0, len(pa) - 4), 0], 1)
            pred = pa[-1, 1:3] + v * max(gap, 0) * 0.7
            d = np.hypot(*(B['pts'][0, 1:3] - pred))
            R = (2.5 + 2.0 * max(gap, 0) / fps * 3) * A['hb'] + 25
            if d > R: continue
            val = best[i] + B['q'] - 1.2 * d / A['hb'] - 4.0 * max(gap, 0) / fps
            if val > best[j]: best[j] = val; prev[j] = i
    # pick chains greedily: highest-scoring chain end first, then fill remaining non-overlapping time
    chosen = []; used = np.zeros(n, bool)
    for j in np.argsort(-best):
        if used[j]: continue
        chain = []; k = j
        while k >= 0 and not used[k]:
            chain.append(k); k = prev[k]
        f0, f1 = g[chain[-1]]['f0'], g[chain[0]]['f1']
        if any(not (f1 < c['f0'] or f0 > c['f1']) for c in chosen): 
            for k in chain: used[k] = True
            continue
        for k in chain: used[k] = True
        chosen.append(dict(f0=f0, f1=f1, parts=[g[k] for k in reversed(chain)], score=best[j]))
    chosen.sort(key=lambda c: c['f0'])
    return chosen

def ball_series(chains, f0, f1):
    """Per-frame ball x, y and confidence (1 on observed points, 0.7 inside gaps of a chain, NaN outside)."""
    n = f1 - f0
    bx = np.full(n, np.nan); by = np.full(n, np.nan); bc = np.zeros(n)
    for c in chains:
        pts = np.concatenate([t['pts'] for t in c['parts']])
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
