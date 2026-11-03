"""How many map lines does each pixel's ray pass before something stops it? (decides attention depth)"""
import sys, numpy as np
sys.path.insert(0, '.')
from wad import Wad
from scene import camera_inputs
m = Wad('wad_in/freedoom-0.13.0/freedoom1.wad').map('E1M1')
V = np.array(m['V'], float); S = m['S']; D = m['D']
A = V[[l[0] for l in m['L']]]; B = V[[l[1] for l in m['L']]]
sec = lambda sd: S[D[sd]['sec']] if sd != -1 else None
fr = [sec(l[5]) for l in m['L']]; bk = [sec(l[6]) for l in m['L']]
two = np.array([b is not None for b in bk])
lo = np.array([max(f['f'], b['f']) if b else 1e9 for f, b in zip(fr, bk)])   # one-sided: always blocks
hi = np.array([min(f['c'], b['c']) if b else -1e9 for f, b in zip(fr, bk)])
same = np.array([b is not None and f['f'] == b['f'] and f['c'] == b['c'] for f, b in zip(fr, bk)])
print('lines', len(A), 'two-sided', two.sum(), 'two-sided with no height change', same.sum())

def frame(x, y, eye, ang, W=160, H=100):
    cam = camera_inputs(x, y, eye, ang, W, H)
    u = cam['u'].reshape(H, W)[0]; v = cam['v'].reshape(H, W)[:, 0]
    d = np.stack([np.cos(ang) - u * np.sin(ang), np.sin(ang) + u * np.cos(ang)], 1)   # (W,2)
    E_ = B - A; P = np.array([x, y], float)
    den = d[:, 0:1] * E_[None, :, 1] - d[:, 1:2] * E_[None, :, 0]                       # (W,L)
    AP = A[None] - P
    with np.errstate(divide='ignore', invalid='ignore'):
        t = (AP[..., 0] * E_[None, :, 1] - AP[..., 1] * E_[None, :, 0]) / den
        s = (AP[..., 0] * d[:, 1:2] - AP[..., 1] * d[:, 0:1]) / den
    hit = (t > 1e-6) & (s >= 0) & (s <= 1)
    passed_all = np.zeros((H, W), int); passed_step = np.zeros((H, W), int); crossings = hit.sum(1)
    for c in range(W):
        idx = np.where(hit[c])[0]; idx = idx[np.argsort(t[c, idx])]
        z = eye + v[:, None] * t[c, idx][None, :]                                          # (H, n)
        block = (z < lo[idx]) | (z > hi[idx])
        first = np.where(block.any(1), block.argmax(1), len(idx))
        for r in range(H):
            k = idx[:first[r]]
            passed_all[r, c] = len(k); passed_step[r, c] = (~same[k]).sum()
    return passed_all, passed_step, crossings

T = [(x, y) for (x, y, a, t, f) in m['T']]
rng = np.random.default_rng(1); pick = rng.choice(len(T), 12, replace=False)
from world import Level
lv = Level('wad_in/freedoom-0.13.0/freedoom1.wad')
pa, ps, cr = [], [], []
for i in pick:
    x, y = T[i]; leaf = lv.leaf_at(x, y)
    if leaf is None: continue
    for ang in np.deg2rad([0, 90, 180, 270]):
        a, b, c = frame(x, y, leaf['sec']['f'] + 41, ang); pa.append(a.ravel()); ps.append(b.ravel()); cr.append(c)
pa = np.concatenate(pa); ps = np.concatenate(ps); cr = np.concatenate(cr)
q = lambda a: 'mean %.1f  p50 %d  p95 %d  p99 %d  max %d' % (a.mean(), *np.percentile(a, [50, 95, 99]), a.max())
print('lines crossed per screen column  :', q(cr))
print('lines passed before stop (all)   :', q(pa))
print('lines passed before stop (steps) :', q(ps), '  <- only lines with a height change')
