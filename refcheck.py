"""Independent per-pixel reference: brute-force nearest surface along each ray, using divisions and
no BSP, then compare which surface each pixel shows against the compiled weights."""
import numpy as np
from scene import SC


def trace(c, cam, W, H):
    u, v = cam['u'], cam['v']; ca, sa = cam['ca'], cam['sa']
    dx = ca - u * sa; dy = sa + u * ca
    px, py, e = cam['px'], cam['py'], cam['e']
    n = len(u); best = np.full(n, np.inf); idx = np.full(n, -1)
    for i, s in enumerate(c.surfaces):
        if s['kind'] == 'wall':
            nn, A, Bv = s['n'], s['A'], s['Bv']
            Cp = nn[0] * px + nn[1] * py - s['nA']
            if Cp <= 0: continue
            D = -(nn[0] * dx + nn[1] * dy)
            with np.errstate(divide='ignore', invalid='ignore'):
                t = Cp / D
            X = px + dx * t; Y = py + dy * t
            sp = ((X - A[0]) * (Bv[0] - A[0]) + (Y - A[1]) * (Bv[1] - A[1])) / s['L'] ** 2
            Z = e + v * t
            ok = (D > 0) & (sp >= 0) & (sp <= 1) & (Z >= s['w']['bot'] / SC) & (Z <= s['w']['top'] / SC)
        else:
            h = s['h']; sgn = 1 if s['kind'] == 'floor' else -1
            if (e - h) * sgn <= 0: continue
            with np.errstate(divide='ignore', invalid='ignore'):
                t = (h - e) / v
            X = px + dx * t; Y = py + dy * t
            poly = s['poly']; ok = t > 0
            for j in range(len(poly)):
                P, Q = poly[j], poly[(j + 1) % len(poly)]
                ok = ok & (((Q[0] - P[0]) * (Y - P[1]) - (Q[1] - P[1]) * (X - P[0])) * s['sgn'] >= -1e-7)
        upd = ok & (t < best)
        best[upd] = t[upd]; idx[upd] = i
    return idx, best
