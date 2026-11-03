"""Doom level -> surfaces: BSP leaves, each with convex floor/ceiling polygons and wall quads."""
import struct, numpy as np
from wad import Wad


def load(path, mapname='E1M1'):
    w = Wad(path); m = w.map(mapname); st = w.idx[mapname]
    r = lambda n: w.lump(n, st)
    b = r('NODES'); nodes = []
    for i in range(0, len(b), 28):
        x, y, dx, dy = struct.unpack('<4h', b[i:i + 8]); c0, c1 = struct.unpack('<2H', b[i + 24:i + 28])
        nodes.append((x, y, dx, dy, c0, c1))
    b = r('SSECTORS'); ss = [struct.unpack('<2H', b[i:i + 4]) for i in range(0, len(b), 4)]
    b = r('SEGS'); segs = [struct.unpack('<6H', b[i:i + 12]) for i in range(0, len(b), 12)]
    segs = [(a, c, l, side, off if off < 32768 else off - 65536) for a, c, _, l, side, off in segs]
    return w, m, nodes, ss, segs


def clip(poly, x, y, dx, dy, keep_right):
    """Clip a convex polygon by a partition line, keeping its right (front) or left side."""
    out = []
    n = len(poly)
    sd = lambda p: (dy * (p[0] - x) - dx * (p[1] - y)) * (1 if keep_right else -1)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]; sa, sb = sd(a), sd(b)
        if sa >= 0: out.append(a)
        if (sa > 0 and sb < 0) or (sa < 0 and sb > 0):
            t = sa / (sa - sb); out.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
    return out


class Level:
    def __init__(s, path, mapname='E1M1', root=None, maxleaves=None, focus=None):
        s.w, s.m, s.nodes, s.ss, s.segs = load(path, mapname)
        V = s.m['V']; xs = [v[0] for v in V]; ys = [v[1] for v in V]
        s.bbox = (min(xs), min(ys), max(xs), max(ys))
        pad = 64
        box = [(s.bbox[0] - pad, s.bbox[1] - pad), (s.bbox[2] + pad, s.bbox[1] - pad),
               (s.bbox[2] + pad, s.bbox[3] + pad), (s.bbox[0] - pad, s.bbox[3] + pad)]
        s.leaves = []; s.tree = []  # internal nodes kept: (node, child0 leaves, child1 leaves)
        rootn = len(s.nodes) - 1 if root is None else root
        if focus is not None and maxleaves is not None:
            rootn, box = s._focus(rootn, box, focus, maxleaves)
        s.root = rootn
        s._walk(rootn, box)

    def _count(s, n):
        if n & 0x8000: return 1
        return s._count(s.nodes[n][4]) + s._count(s.nodes[n][5])

    def _focus(s, n, box, p, maxleaves):
        """Descend toward p until the subtree is small enough; a crop that keeps the BSP valid."""
        while not (n & 0x8000) and s._count(n) > maxleaves:
            x, y, dx, dy, c0, c1 = s.nodes[n]
            front = dy * (p[0] - x) - dx * (p[1] - y) > 0
            box = clip(box, x, y, dx, dy, front); n = c0 if front else c1
        return n, box

    def _walk(s, n, poly):
        if n & 0x8000:
            s.leaves.append(s._leaf(n & 0x7fff, poly)); return [len(s.leaves) - 1]
        x, y, dx, dy, c0, c1 = s.nodes[n]
        a = s._walk(c0, clip(poly, x, y, dx, dy, True))
        b = s._walk(c1, clip(poly, x, y, dx, dy, False))
        s.tree.append(dict(x=x, y=y, dx=dx, dy=dy, a=a, b=b))
        return a + b

    def _leaf(s, i, poly):
        cnt, first = s.ss[i]; D = s.m['D']; L = s.m['L']; S = s.m['S']; V = s.m['V']
        walls = []; sec = None
        for a, c, l, side, off in s.segs[first:first + cnt]:
            poly = clip(poly, V[a][0], V[a][1], V[c][0] - V[a][0], V[c][1] - V[a][1], True)
            ld = L[l]; sd = D[ld[5 + side]]; f = S[sd['sec']]; sec = f
            other = ld[6 - side] if ld[6 - side] != -1 else None
            A, Bv = V[a], V[c]; lower_unpeg = bool(ld[2] & 16); upper_unpeg = bool(ld[2] & 8)
            base = dict(A=A, B=Bv, off=off + sd['x'], yoff=sd['y'], light=f['light'])
            if other is None:
                z = f['f'] if lower_unpeg else None
                walls.append(dict(base, bot=f['f'], top=f['c'], tex=sd['mid'], vtop=(f['f'] + s._h(sd['mid'])) if lower_unpeg else f['c']))
            else:
                g = S[D[other]['sec']]
                sky = f['ct'] == 'F_SKY1' and g['ct'] == 'F_SKY1'
                if g['c'] < f['c'] and not sky:
                    walls.append(dict(base, bot=g['c'], top=f['c'], tex=sd['up'], vtop=f['c'] if upper_unpeg else g['c'] + s._h(sd['up'])))
                if g['f'] > f['f']:
                    walls.append(dict(base, bot=f['f'], top=g['f'], tex=sd['lo'], vtop=f['c'] if lower_unpeg else g['f']))
        if sec is None: sec = S[0]
        return dict(walls=walls, poly=poly, sec=sec)

    def _h(s, nm):
        if not hasattr(s, '_tx'): s._tx = s.w.textures()
        return s._tx.get(nm, (64, 128, []))[1]


def _inside(poly, x, y):
    sg = 0
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        cr = (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])
        if cr != 0:
            if sg == 0: sg = 1 if cr > 0 else -1
            elif (cr > 0) != (sg > 0): return False
    return True


def leaf_at(self, x, y):
    for l in self.leaves:
        if len(l['poly']) >= 3 and _inside(l['poly'], x, y): return l
    return None


Level.leaf_at = leaf_at


def sector_at(self, x, y):
    """The sector containing (x, y), found as Doom does: walk the BSP to the subsector, then its first seg's side."""
    n = len(self.nodes) - 1
    while not n & 0x8000:
        nx, ny, dx, dy, c0, c1 = self.nodes[n]
        n = c0 if dy * (x - nx) - dx * (y - ny) > 0 else c1
    cnt, first = self.ss[n & 0x7fff]
    a, c, l, side, off = self.segs[first]
    return self.m['S'][self.m['D'][self.m['L'][l][5 + side]]['sec']]


Level.sector_at = sector_at


def floor_under(self, x, y, radius=16):
    """Doom stands the player on the highest floor anywhere under its 2*radius square, not just at its centre."""
    g = np.linspace(-radius, radius, 9)
    return max(self.sector_at(x + dx, y + dy)['f'] for dx in g for dy in g)


Level.floor_under = floor_under
