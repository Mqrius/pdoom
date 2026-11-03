"""Doom's player movement in plain Python (vanilla rules, map units, float64): the reference the compiled control stage
is checked against, itself checked against ViZDoom (exp/move_probe.py).

Per tic: turn (5 slow tics, then 640/65536 of a circle), thrust on the ground (forward 25, strafe 24, times 2048/65536),
move by the momentum with collision (P_TryMove, else P_SlideMove), friction 0.90625, then gravity."""
import numpy as np

R, H, STEP, FRIC, STOP = 16.0, 56.0, 24.0, 0.90625, 1 / 16
FWD, SIDE = 25 * 2048 / 65536, 24 * 2048 / 65536
TURN = 640 / 65536 * 2 * np.pi
FUDGE = 0x800 / 65536
# solid things (MF_SOLID) by type -> radius; ZDoom's Doom actors are infinitely tall, so they block at any height
SOLID = {2035: 10, 70: 16, 2028: 16, 85: 16, 86: 16, 30: 16, 31: 16, 32: 16, 33: 16, 36: 16, 37: 16, 35: 16, 41: 16,
         42: 16, 43: 16, 44: 16, 45: 16, 46: 16, 55: 16, 56: 16, 57: 16, 47: 16, 48: 16, 54: 32, 25: 16, 26: 16,
         27: 16, 28: 16, 29: 16, 49: 16, 50: 16, 51: 16, 52: 16, 53: 16}


class Map:
    def __init__(s, mp, ml):
        s.A, s.B, s.NL = ml.A, ml.B, ml.NL
        s.E = s.B - s.A
        s.flags = np.array([l[2] for l in ml.LD])
        # front = sidedef 0 (Doom's right side), back = sidedef 1
        S, D = mp['S'], mp['D']
        sec = lambda sd: S[D[sd]['sec']] if sd != -1 else None
        s.front = [sec(l[5]) for l in ml.LD]; s.back = [sec(l[6]) for l in ml.LD]
        s.twosided = np.array([b is not None for b in s.back])
        f = lambda x, k: x[k] if x is not None else 0
        s.ff = np.array([f(x, 'f') for x in s.front], float); s.fc = np.array([f(x, 'c') for x in s.front], float)
        s.bf = np.array([f(x, 'f') for x in s.back], float); s.bc = np.array([f(x, 'c') for x in s.back], float)
        s.lo = np.minimum(s.A, s.B); s.hi = np.maximum(s.A, s.B)
        s.bmap = None
        th = [(x, y, SOLID[t]) for x, y, a, t, f in mp['T'] if t in SOLID and f & 2 and not f & 16]
        s.things = np.array(th, float).reshape(-1, 3)

    def blockmap(s, w, mapname='E1M1'):
        """The BLOCKMAP lump: 128x128 cells, each listing the lines that pass through it."""
        import struct
        b = w.lump('BLOCKMAP', w.idx[mapname]); h = struct.unpack('<4h', b[:8])
        s.borg, (s.bcols, s.brows) = np.array(h[:2], float), h[2:]
        offs = struct.unpack('<%dH' % (s.bcols * s.brows), b[8:8 + 2 * s.bcols * s.brows])
        s.bmap = []
        for o in offs:
            lst = []; p = 2 * o + 2                                  # skip the leading 0
            while True:
                (v,) = struct.unpack('<h', b[p:p + 2]); p += 2
                if v == -1: break
                lst.append(v)
            s.bmap.append(lst)
        s.c0 = np.floor((s.lo - s.borg) / 128) * 128 + s.borg; s.c1 = np.floor((s.hi - s.borg) / 128) * 128 + s.borg + 128
        return s

    cellbox = False

    def in_cells(s, x, y):
        return (x >= s.c0[:, 0]) & (x < s.c1[:, 0]) & (y >= s.c0[:, 1]) & (y < s.c1[:, 1])

    def cell_lines(s, x0, y0, x1, y1):
        """Lines in the blockmap cells a short trace passes through."""
        n = int(max(abs(x1 - x0), abs(y1 - y0)) * 8) + 2
        out = set()
        for t in np.linspace(0, 1, n):
            cx, cy = (np.array([x0 + t * (x1 - x0), y0 + t * (y1 - y0)]) - s.borg) // 128
            if 0 <= cx < s.bcols and 0 <= cy < s.brows: out.update(s.bmap[int(cy) * s.bcols + int(cx)])
        return np.array(sorted(out), int)

    def side(s, x, y):
        """P_PointOnLineSide for every line: 0 front (right), 1 back; a point on the line counts as back."""
        return ~((s.E[:, 0] * (y - s.A[:, 1]) - s.E[:, 1] * (x - s.A[:, 0])) < 0)


def touching(m, x, y):
    """Lines the 32x32 box at (x, y) touches, as PIT_CheckLine sees them: strict bbox overlap, box straddling the line."""
    l, r, b, t = x - R, x + R, y - R, y + R
    bb = ~((r <= m.lo[:, 0]) | (l >= m.hi[:, 0]) | (t <= m.lo[:, 1]) | (b >= m.hi[:, 1]))
    sd = lambda px, py: (m.E[:, 0] * (py - m.A[:, 1]) - m.E[:, 1] * (px - m.A[:, 0])) >= 0   # 1 = back
    hor, ver = m.E[:, 1] == 0, m.E[:, 0] == 0
    pos = (m.E[:, 0] > 0) == (m.E[:, 1] > 0)
    p1 = np.where(pos, sd(l, t), sd(r, t)); p2 = np.where(pos, sd(r, b), sd(l, b))
    ph1, ph2 = (t > m.A[:, 1]) ^ (m.E[:, 0] < 0), (b > m.A[:, 1]) ^ (m.E[:, 0] < 0)
    pv1, pv2 = (r < m.A[:, 0]) ^ (m.E[:, 1] < 0), (l < m.A[:, 0]) ^ (m.E[:, 1] < 0)
    p1 = np.where(hor, ph1, np.where(ver, pv1, p1)); p2 = np.where(hor, ph2, np.where(ver, pv2, p2))
    return bb & (p1 != p2)


def opening(m):
    top = np.where(m.twosided, np.minimum(m.fc, m.bc), -1e9); bot = np.where(m.twosided, np.maximum(m.ff, m.bf), 1e9)
    return top, bot


def thing_hit(m, x, y):
    """PIT_CheckThing: a solid thing's box overlaps ours (strictly)."""
    d = m.things[:, 2] + R
    return bool(((np.abs(m.things[:, 0] - x) < d) & (np.abs(m.things[:, 1] - y) < d)).any())


def check(m, lv, x, y, z):
    """P_CheckPosition + P_TryMove's height rules: (ok, floorz, ceilingz). Things are checked first."""
    sec = lv.sector_at(x, y); fz, cz = float(sec['f']), float(sec['c'])
    m.by_thing = thing_hit(m, x, y)
    if m.by_thing: return False, fz, cz
    tl = touching(m, x, y)
    if (tl & (~m.twosided | (m.flags & 1).astype(bool))).any(): return False, fz, cz
    top, bot = opening(m)
    if tl.any(): fz = max(fz, bot[tl].max()); cz = min(cz, top[tl].min())
    ok = cz - fz >= H and cz - z >= H and fz - z <= STEP
    return ok, fz, cz


def slide_hit(m, st, mx, my):
    """P_SlideMove's three traces from the leading corners: (fraction, line) of the nearest blocking line, or None."""
    x, y, z = st['x'], st['y'], st['z']
    lx, tx = (x + R, x - R) if mx > 0 else (x - R, x + R)
    ly, ty = (y + R, y - R) if my > 0 else (y - R, y + R)
    top, bot = opening(m)
    back = m.side(x, y)
    # ZDoom also stops at two-sided lines flagged blocking (vanilla does not)
    blocks = np.where(m.twosided, (top - bot < H) | (top - z < H) | (bot - z > STEP) | (m.flags & 1).astype(bool), ~back)
    best, line = 1.0 + 1 / 65536, None
    for cx, cy in ((lx, ly), (tx, ly), (lx, ty)):
        if m.bmap is not None and max(abs(mx), abs(my)) <= 16:
            # short traces (P_PathTraverse): lines in the trace's blockmap cells whose *infinite* line it crosses
            if m.cellbox:                  # the compiled stage's version: the line's bbox widened to whole cells
                near = m.in_cells(cx, cy) | m.in_cells(cx + mx, cy + my)
            else: near = np.zeros(m.NL, bool); near[m.cell_lines(cx, cy, cx + mx, cy + my)] = True
            s1 = m.side(cx, cy); s2 = m.side(cx + mx, cy + my); s1 = s1 & near; s2 = s2 & near
        else:
            # vertices on different sides of the trace (P_PointOnDivlineSide)
            s1 = (mx * (m.A[:, 1] - cy) - my * (m.A[:, 0] - cx)) >= 0
            s2 = (mx * (m.B[:, 1] - cy) - my * (m.B[:, 0] - cx)) >= 0
        den = m.E[:, 1] * mx - m.E[:, 0] * my
        with np.errstate(divide='ignore', invalid='ignore'):
            frac = ((m.A[:, 0] - cx) * m.E[:, 1] - (m.A[:, 1] - cy) * m.E[:, 0]) / den
        cand = (s1 != s2) & (den != 0) & (frac >= 0) & (frac <= 1)
        idx = np.where(cand)[0]
        if not len(idx): continue
        idx = idx[np.argsort(frac[idx], kind='stable')]
        hit = idx[blocks[idx]]                        # the traversal stops at its first blocking line
        if len(hit) and frac[hit[0]] < best: best, line = frac[hit[0]], hit[0]
    return (best, line) if line is not None else None


def try_move(m, lv, st, x, y):
    ok, fz, cz = check(m, lv, x, y, st['z'])
    if ok: st.update(x=x, y=y, floorz=fz, ceilz=cz)
    return ok


def slide_line(m, st, j, mx, my):
    """HitSlideLine (ZDoom, no wallrun compat): keep the part of the move along the line, an exact projection."""
    if m.E[j, 1] == 0: return mx, 0.0
    if m.E[j, 0] == 0: return 0.0, my
    d = m.E[j] / np.hypot(*m.E[j])
    p = mx * d[0] + my * d[1]
    return p * d[0], p * d[1]


ITERS = 2          # ZDoom slides at most twice, then stairsteps; the compiled stage does ITERS = 1


def slide_move(m, lv, st):
    for hitcount in range(1, 4):
        if hitcount == ITERS + 1: break
        h = slide_hit(m, st, st['mx'], st['my'])
        if h is None: break
        f, j = h; f -= FUDGE
        if f > 0 and not try_move(m, lv, st, st['x'] + st['mx'] * f, st['y'] + st['my'] * f): break
        f = 1 - (f + FUDGE)
        if f > 1: f = 1.0
        if f <= 0: return
        tx, ty = slide_line(m, st, j, st['mx'] * f, st['my'] * f)
        st['mx'], st['my'] = tx, ty
        if try_move(m, lv, st, st['x'] + tx, st['y'] + ty): return
    if not try_move(m, lv, st, st['x'], st['y'] + st['my']): try_move(m, lv, st, st['x'] + st['mx'], st['y'])


def tic(m, lv, st, fwd=0, side=0, turn=0):
    """One game tic; st: x, y, z, ang, mx, my, mz, floorz, ceilz, th (tics the turn has been held)."""
    st = dict(st)
    st['th'] = st['th'] + 1 if turn else 0
    st['ang'] += turn * TURN * (0.5 if st['th'] < 6 else 1.0)
    ca, sa = np.cos(st['ang']), np.sin(st['ang'])
    if st['z'] <= st['floorz']:
        st['mx'] += fwd * FWD * ca + side * SIDE * sa; st['my'] += fwd * FWD * sa - side * SIDE * ca
    if st['mx'] or st['my']:
        if not try_move(m, lv, st, st['x'] + st['mx'], st['y'] + st['my']):
            if m.by_thing:                    # ZDoom slides against an actor: y alone, else x alone, else stop
                if try_move(m, lv, st, st['x'], st['y'] + st['my']): st['mx'] = 0.0
                elif try_move(m, lv, st, st['x'] + st['mx'], st['y']): st['my'] = 0.0
                else: st['mx'] = st['my'] = 0.0
            else: slide_move(m, lv, st)
        if st['z'] <= st['floorz']:
            if abs(st['mx']) < STOP and abs(st['my']) < STOP and not fwd and not side: st['mx'] = st['my'] = 0.0
            else: st['mx'] *= FRIC; st['my'] *= FRIC
    # P_ZMovement (vanilla: the first tic off a ledge falls 2, then 1 more each tic)
    st['z'] += st['mz']
    if st['z'] <= st['floorz']: st['z'] = st['floorz']; st['mz'] = 0.0
    else: st['mz'] = -2.0 if st['mz'] == 0 else st['mz'] - 1.0
    return st


def start(m, lv, x, y, ang=0.0):
    _, fz, cz = check(m, lv, x, y, 1e9)
    return dict(x=float(x), y=float(y), z=fz, ang=ang, mx=0.0, my=0.0, mz=0.0, floorz=fz, ceilz=cz, th=0)
