"""Which screen columns go wrong, and what does their wall list look like?  seams.py W H K x y angle_deg"""
import sys, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import attn_full as af
from engine import Engine
from compiler import B as BALL
c = af.compile_vis(); model = af.build_attn(c, lazy='cuda'); eng = Engine(model); del model; torch.cuda.empty_cache()
P = np.array([float(sys.argv[4]), float(sys.argv[5])]); ang = np.deg2rad(float(sys.argv[6]))
eye = af.lv.leaf_at(*P)['sec']['f'] + 41
x, u, v = af.embed(c, P, eye, ang); x = x.cuda()
peels = [a for a in c.attns][:af.K]
slot_d = [a['chans'][af.NL:af.NL + 3] for a in peels]                 # digits written into each slot, per column
OC = [0] + [next(iter(c.outputs[k])) for k in ('d0', 'd1', 'd2', 'floor', 'ceil')] + [ch for sd in slot_d for ch in sd]
o = eng(x, OC).cpu().numpy(); sc = BALL / o[:, 0]
pix = o[af.NL + af.W:]; col = o[af.NL:af.NL + af.W]
dig = lambda a: (np.rint(a) @ np.array([256, 16, 1])).astype(int) - 1
pid = dig(pix[:, 1:4] * sc[af.NL + af.W:, None]).reshape(af.HT, af.W)
tid, tpart, hit = af.ml.truth(P, eye, ang, u, v)
bad = (pid != tid).mean(0)
worst = np.argsort(-bad)[:6]
print('columns with most wrong pixels:', [(int(x_), round(float(bad[x_]), 2)) for x_ in worst])
f = np.array([np.cos(ang), np.sin(ang)]); l = np.array([-np.sin(ang), np.cos(ang)])
for x_ in worst[:3]:
    raw = col[x_, 6:].reshape(af.K, 3) * sc[af.NL + x_]
    got = [dig(r) for r in raw]
    d = f + u[x_] * l; E_ = af.ml.B - af.ml.A; AP = af.ml.A - P
    den = d[0] * E_[:, 1] - d[1] * E_[:, 0]
    with np.errstate(divide='ignore', invalid='ignore'):
        t = (AP[:, 0] * E_[:, 1] - AP[:, 1] * E_[:, 0]) / den; s_ = (AP[:, 0] * d[1] - AP[:, 1] * d[0]) / den
    order = [j for j in np.argsort(t) if t[j] > 1e-6 and -1e-3 <= s_[j] <= 1 + 1e-3]
    print(f'column {x_}: network list {got[:8]}')
    print(f'           true list    {[int(j) for j in order[:8]]}  (s at the ends: {[round(float(s_[j]), 4) for j in order[:8]]})')
    print(f'           digits raw slot0..2 {raw[:3].round(2).tolist()}')
