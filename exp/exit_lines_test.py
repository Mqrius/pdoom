"""The other exits (G_ExitLevel / G_SecretExitLevel): MAP=E1Mn exit_lines_test.py W H K special: the player is put
before the level's first line with that special (52, 124: walk-over, crossing it with momentum; 11, 51: a switch,
facing it 40 units away and pressing use). Within 8 tics the tally must start (wis > 0), with the secret flag (xsec)
set for 51 and 124 only.   -> DONE with a verdict"""
import sys, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import attn_full as af, control as ct
from compiler import B as BALL
SP = int(sys.argv[4])
c = af.compile_vis(tex=True, control=True); lay = af.layout(c); pl = lay['player']; npix = af.HT * af.W
ch = lambda k: c.inputs[k]
k = next(j for j, L in enumerate(af.ml.LD) if int(L[3]) == SP)
A, B = af.ml.A[k].astype(float), af.ml.B[k].astype(float); M = (A + B) / 2; e = (B - A) / np.hypot(*(B - A))
nf = np.array([e[1], -e[0]])                                   # towards the front (the right of A -> B)
walk = SP in (52, 124)
P = M + nf * (20.0 if walk else 40.0); ang = np.arctan2(-nf[1], -nf[0])
sid = next(i for i, s_ in enumerate(af.lv.m['S']) if s_ is af.lv.sector_at(*P))
x, _, _ = af.embed(c, P, af.lv.floor_under(*P) + ct.VIEW, ang); x = x.cuda()
fl = af.lv.floor_under(*P); S_ = af.mp['S'][sid]
for k_, v in dict(pz=fl, pfz=fl, psid=float(sid), psf=float(S_['f']), psc=float(S_['c']), opx=P[0] / af.SC, opy=P[1] / af.SC).items():
    x[pl, ch(k_)] = v
fb = af.Feedback(c, x, 4)
OC = [0] + [next(iter(c.outputs[k_])) for k_ in ('r', 'g', 'b')] + fb.OC
eng = af.planned(c, x, [(list(range(lay['pix'], lay['pix'] + npix)), OC[:4])] + fb.plan_outs())
print(f'{af.MAP} line {k} (special {SP}) at {M.round(1)}, player at {P.round(1)}')
got = None
for t in range(8):
    if walk: x[pl, ch('mvx')], x[pl, ch('mvy')] = -nf[0] * 12.0, -nf[1] * 12.0
    else: x[pl, ch('buse')] = 1.0 if t % 2 == 0 else 0.0
    o = eng(x, OC); o = o * (BALL / o[:, :1]); fb.apply(x, o)
    w_, xs = float(x[pl, ch('wis')]), float(x[pl, ch('xsec')])
    print(f'tic {t}: at {(np.array([float(x[pl, ch("px")]), float(x[pl, ch("py")])]) * af.SC).round(1)}, tally state {w_:.0f}, secret {xs:.0f}')
    if w_ > 0.5: got = xs > 0.5; break
want = SP in (51, 124)
ok = got is not None and got == want
print('exit vs Doom:', 'all match' if ok else ('no tally' if got is None else 'wrong secret flag'))
print('DONE')
