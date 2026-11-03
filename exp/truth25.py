"""Brute-force 2.5D reference: for every pixel, the first map line that stops its ray, and what part is seen."""
import numpy as np

BIG = 50.0


class MapLines:
    def __init__(s, mp):
        V = np.array(mp['V'], float); s.LD = mp['L']; s.NL = len(s.LD)
        s.A = V[[l[0] for l in s.LD]]; s.B = V[[l[1] for l in s.LD]]
        S, D = mp['S'], mp['D']
        sec = lambda sd: S[D[sd]['sec']] if sd != -1 else None
        s.R = [sec(l[5]) for l in s.LD]; s.Lf = [sec(l[6]) for l in s.LD]
        s.os = np.array([b is None or a is None for a, b in zip(s.R, s.Lf)])
        for j in range(s.NL):                               # one-sided: the existing side is "right"
            if s.R[j] is None: s.R[j], s.Lf[j] = s.Lf[j], None
        s.lo = np.array([BIG if s.os[j] else max(s.R[j]['f'], s.Lf[j]['f']) for j in range(s.NL)], float)
        s.hi = np.array([BIG if s.os[j] else min(s.R[j]['c'], s.Lf[j]['c']) for j in range(s.NL)], float)

    def front(s, P):
        """Floor and ceiling of the sector on the camera's side of each line."""
        E_ = s.B - s.A
        right = E_[:, 0] * (P[1] - s.A[:, 1]) - E_[:, 1] * (P[0] - s.A[:, 0]) < 0
        ff = np.array([(s.R[j] if right[j] or s.os[j] else s.Lf[j])['f'] for j in range(s.NL)], float)
        fc = np.array([(s.R[j] if right[j] or s.os[j] else s.Lf[j])['c'] for j in range(s.NL)], float)
        return ff, fc

    def truth(s, P, eye, ang, u, v):
        f = np.array([np.cos(ang), np.sin(ang)]); l = np.array([-np.sin(ang), np.cos(ang)])
        d = f[None] + u[:, None] * l[None]
        E_ = s.B - s.A; AP = s.A[None] - P
        den = d[:, 0:1] * E_[None, :, 1] - d[:, 1:2] * E_[None, :, 0]
        with np.errstate(divide='ignore', invalid='ignore'):
            t = (AP[..., 0] * E_[None, :, 1] - AP[..., 1] * E_[None, :, 0]) / den
            sg = (AP[..., 0] * d[:, 1:2] - AP[..., 1] * d[:, 0:1]) / den
        hit = (t > 1e-6) & (sg >= 0) & (sg <= 1)
        ff, fc = s.front(P)
        H, W = len(v), len(u)
        tid = np.full((H, W), -1); tpart = np.zeros((H, W), int)
        for c in range(W):
            idx = np.where(hit[c])[0]; idx = idx[np.argsort(t[c, idx])]
            z = eye + v[:, None] * t[c, idx][None]
            blk = s.os[idx][None] | (z < s.lo[idx][None]) | (z > s.hi[idx][None])
            has = blk.any(1); k = blk.argmax(1)
            j = idx[k]; zz = z[np.arange(H), k]
            tid[has, c] = j[has]
            tpart[:, c] = np.where(zz < ff[j], 1, np.where(zz > fc[j], 2, 0))
        return tid, tpart, hit
