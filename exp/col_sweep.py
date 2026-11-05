"""Wrong-wall columns over many poses: at random points of the map (the things' positions) and angles, the wall each
pixel shows (d0..d2) vs truth25's ray cast (static heights; the doors shut). Counts the columns with >= 3 pixels on
another wall (outside the status bar), and lists the worst poses (rerun one with col_check.py x y angle).
col_sweep.py W H K [poses]   -> DONE with the share of bad columns"""
import sys, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
N = int(sys.argv[4]) if len(sys.argv) > 4 else 40; sys.argv = sys.argv[:4]
import attn_full as af, control as ct
from compiler import B as BALL
c = af.compile_vis(tex=True, control=True); lay = af.layout(c); npix = af.HT * af.W; pl = lay['player']
rng = np.random.default_rng(1)
pts = [(x_, y_) for (x_, y_, a_, t_, f_) in af.mp['T'] if af.lv.sector_at(x_, y_) is not None]
P0 = np.array(pts[0], float); x, u, v = af.embed(c, P0, af.lv.floor_under(*P0) + 41, 0.0); x = x.cuda()
OC = [0] + [next(iter(c.outputs[k])) for k in ('d0', 'd1', 'd2')]
eng = af.planned(c, x, [(list(range(lay['pix'], lay['pix'] + npix)), OC)])
MOVE = ['px', 'py', 'e', 'ca', 'sa', 'pz', 'pfz', 'psf', 'psc', 'psid', 'opx', 'opy']
HV = int(round(af.HT * 168 / 200)); tot, badc, worst = 0, 0, []
for i in range(N):
    P = np.array(pts[rng.integers(len(pts))], float) + rng.uniform(-24, 24, 2)
    if af.lv.sector_at(*P) is None: continue
    ang = rng.uniform(0, 2 * np.pi); eye = af.lv.floor_under(*P) + 41
    x2, _, _ = af.embed(c, P, eye, ang); x2 = x2.cuda()
    for k in MOVE: x[pl, c.inputs[k]] = x2[pl, c.inputs[k]]
    o = eng(x, OC)[lay['pix']:lay['pix'] + npix]; o = (o[:, 1:] * (BALL / o[:, :1])).double().cpu().numpy()
    nid = (np.rint(o) @ np.array([256, 16, 1])).astype(int).reshape(af.HT, af.W) - 1
    tid, _, _ = af.ml.truth(P, eye, ang, u, v[:HV])
    inv = np.asarray(af.invisible_lines()) > 0.5                                # (the ray cast credits floors to invisible lines; the renderer skips them)
    bad = ((nid[:HV] != tid) & (tid >= 0) & ~inv[np.maximum(tid, 0)]).sum(0) >= 3
    tot += af.W; badc += int(bad.sum())
    if bad.any(): worst.append((int(bad.sum()), round(P[0], 2), round(P[1], 2), round(np.degrees(ang), 2), np.nonzero(bad)[0][:8].tolist()))
print(f'{N} poses: {badc} of {tot} columns ({100 * badc / max(tot, 1):.2f}%) show another wall for >= 3 pixels')
for w_ in sorted(worst, reverse=True)[:8]: print('  ', w_)
print('DONE')
