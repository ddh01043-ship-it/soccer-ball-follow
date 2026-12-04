"""Self-check after a run: find the risky moments of the ball track and put them on one contact sheet.

Risky moments:
  JUMP  the ball is found again far from where it was last seen (a wrong 'ball' would show up here)
  BLIP  a short ball sighting far from its neighbours (often a shoe, hand or head)
  HOLD  the ball is lost for a long time (the camera waits - is the ball really out of sight?)
  CHECK evenly spaced ordinary moments, so the sheet always shows how the tracking looks

Each tile is the source frame with the camera window (yellow) and the ball (red circle), plus a magnified inset of
the ball. Coordinates are 1920x1080."""
import os, subprocess
import numpy as np, cv2

TILE_W, TILE_H = 800, 450


def _runs(mask):
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))     # [start, end)


def risky_moments(bx, by, fps, max_events=8, jump_px=450):
    n = len(bx); seen = ~np.isnan(bx); runs = _runs(seen)
    jumps, blips, holds = [], [], []
    for k, (a, b) in enumerate(runs):
        if k > 0:
            pa = runs[k - 1][1] - 1
            d = float(np.hypot(bx[a] - bx[pa], by[a] - by[pa])); gap = (a - pa) / fps
            if d > jump_px: jumps.append((d, a, f"JUMP {d:.0f}px"))
            if gap >= 3: holds.append((gap, (pa + a) // 2, f"HOLD {gap:.1f}s"))
        if b - a < 0.5 * fps:
            near = []
            for kk in (k - 1, k + 1):
                if 0 <= kk < len(runs):
                    q = runs[kk][1] - 1 if kk < k else runs[kk][0]
                    near.append(np.hypot(bx[a] - bx[q], by[a] - by[q]))
            if not near or min(near) > jump_px: blips.append((b - a, (a + b) // 2, "BLIP"))
    lead = runs[0][0] / fps if runs else n / fps
    if lead >= 3: holds.append((lead, int(min(runs[0][0] if runs else n, n) // 2), f"NO BALL {lead:.1f}s"))
    if runs and (n - runs[-1][1]) / fps >= 3:
        tail = (n - runs[-1][1]) / fps; holds.append((tail, (runs[-1][1] + n) // 2, f"HOLD {tail:.1f}s"))
    ev = sorted(jumps, reverse=True)[:4] + sorted(blips, reverse=True)[:2] + sorted(holds, reverse=True)[:3]
    ev = ev[:max_events]
    taken = {e[1] for e in ev}
    if len(ev) < max_events and seen.any():                 # fill with ordinary moments spread over the clip
        idx = np.flatnonzero(seen)
        for j in idx[np.linspace(0, len(idx) - 1, max_events - len(ev) + 2).astype(int)[1:-1]]:
            if all(abs(j - t) > fps for t in taken): ev.append((0, int(j), "CHECK")); taken.add(int(j))
    ev.sort(key=lambda e: e[1])
    stats = dict(seen=float(seen.mean()), jumps=len(jumps), blips=len(blips), holds=len(holds),
                 longest_hold=float(max([h[0] for h in holds], default=0.0)))
    return ev, stats


def save_image(path, img, quality=85):
    """cv2.imwrite cannot write to non-ASCII paths on Windows (e.g. a Korean folder name); encode in memory and let
    numpy write the bytes instead - works everywhere."""
    ok, buf = cv2.imencode(os.path.splitext(path)[1] or ".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if ok: buf.tofile(path)
    return bool(ok)


def _frame(video, ts):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{max(ts, 0):.3f}", "-i", video, "-frames:v", "1",
                          "-vf", "scale=1920:1080", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True).stdout
    if len(raw) < 1920 * 1080 * 3: return None
    return np.frombuffer(raw, np.uint8).reshape(1080, 1920, 3).copy()


def write_sheet(video, t0, fps, path, events, out_jpg):
    tiles = []
    for _, j, label in events:
        ts = t0 + j / fps
        img = _frame(video, ts)
        if img is None: continue
        cx, cy, w, h = path["cx"][j], path["cy"][j], path["w"][j], path["h"][j]
        cv2.rectangle(img, (int(cx - w / 2), int(cy - h / 2)), (int(cx + w / 2), int(cy + h / 2)), (0, 230, 255), 5)
        bx, by = path["bx"][j], path["by"][j]
        inset = None
        if not np.isnan(bx):
            x0 = int(np.clip(bx - 100, 0, 1720)); y0 = int(np.clip(by - 100, 0, 880))
            inset = cv2.resize(img[y0:y0 + 200, x0:x0 + 200], (220, 220), interpolation=cv2.INTER_LINEAR)
            cv2.circle(img, (int(bx), int(by)), 30, (0, 0, 255), 5)
        t = cv2.resize(img, (TILE_W, TILE_H), interpolation=cv2.INTER_AREA)
        if inset is not None:
            cv2.circle(inset, (110, 110), 22, (0, 0, 255), 2)
            t[TILE_H - 226:TILE_H - 6, TILE_W - 226:TILE_W - 6] = inset
            cv2.rectangle(t, (TILE_W - 227, TILE_H - 227), (TILE_W - 5, TILE_H - 5), (255, 255, 255), 2)
        m, s = divmod(ts, 60)
        txt = f"{int(m)}:{s:04.1f}  {label}"
        cv2.rectangle(t, (0, 0), (16 + 15 * len(txt), 40), (0, 0, 0), -1)
        cv2.putText(t, txt, (8, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        tiles.append(t)
    if not tiles: return False
    while len(tiles) % 2: tiles.append(np.zeros((TILE_H, TILE_W, 3), np.uint8))
    rows = [np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)]
    return save_image(out_jpg, np.vstack(rows))


def report(stats, events, t0, fps):
    lines = [f"ball known {stats['seen']:.0%} of the time; jumps {stats['jumps']}, blips {stats['blips']}, "
             f"long holds {stats['holds']} (longest {stats['longest_hold']:.1f}s)"]
    for _, j, label in events:
        m, s = divmod(t0 + j / fps, 60)
        lines.append(f"  {int(m)}:{s:04.1f}  {label}")
    return "\n".join(lines)
