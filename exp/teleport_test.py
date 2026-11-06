"""Teleporters (EV_Teleport): MAP=E1Mn teleport_test.py W H K: for each teleport line (39, 97) with a destination, the
player crosses it from its front; within 4 tics (here: a tic after Doom's) it must stand at the destination thing (14) in the tagged sector:
its place, angle, that sector's floor and id, momentum 0. And from behind it must not teleport.   -> DONE"""
import sys, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import attn_full as af, control as ct
from compiler import B as BALL
c = af.compile_vis(tex=True, control=True); lay = af.layout(c); pl = lay['player']; npix = af.HT * af.W
ch = lambda k: c.inputs[k]
Wl = af.world_data()['line']; S_ = af.mp['S']
D_ = af.mp['D']
def walkable(j):                                               # (from the front: a step up of at most 24, room for 56)
    L = af.ml.LD[j]
    if L[6] == -1: return False
    f, b = S_[D_[L[5]]['sec']], S_[D_[L[6]]['sec']]
    return b['f'] - f['f'] <= 24 and min(f['c'], b['c']) - max(f['f'], b['f']) >= 56
lines = [j for j in range(af.NL) if Wl['ltel'][j] > 0.5 and walkable(j)]
print(f'{af.MAP}: {len(lines)} teleport lines with a destination, walkable from the front')
st1 = next(t for t in af.mp['T'] if int(t[3]) == 1)
x, _, _ = af.embed(c, np.array([float(st1[0]), float(st1[1])]), 41.0, 0.0); x = x.cuda()
fb = af.Feedback(c, x, 4)
OC = [0] + [next(iter(c.outputs[k])) for k in ('r', 'g', 'b')] + fb.OC
eng = af.planned(c, x, [(list(range(lay['pix'], lay['pix'] + npix)), OC[:4])] + fb.plan_outs())
X0 = x.clone(); bad = n_ok = 0
for j in lines[:6]:
    A, B = af.ml.A[j].astype(float), af.ml.B[j].astype(float); M = (A + B) / 2; e = (B - A) / np.hypot(*(B - A)); nf = np.array([e[1], -e[0]])
    for side in (1.0, -1.0):
        P = M + nf * side * 20.0
        if af.lv.leaf_at(*P) is None: continue
        sid = next(i for i, ss in enumerate(af.lv.m['S']) if ss is af.lv.sector_at(*P)); fl = af.lv.floor_under(*P)
        x.copy_(X0); fb.x0 = None
        ang = np.arctan2(-nf[1] * side, -nf[0] * side)
        for k, v in dict(px=P[0] / af.SC, py=P[1] / af.SC, e=(fl + ct.VIEW) / af.SC, ca=np.cos(ang), sa=np.sin(ang), pz=fl, pfz=fl,
                         psid=float(sid), psf=float(S_[sid]['f']), psc=float(S_[sid]['c']), opx=P[0] / af.SC, opy=P[1] / af.SC).items():
            x[pl, ch(k)] = v
        tic = None
        for t in range(5):
            x[pl, ch('mvx')], x[pl, ch('mvy')] = (-nf[0] * side * 14.0, -nf[1] * side * 14.0) if t == 0 else (float(x[pl, ch('mvx')]), float(x[pl, ch('mvy')]))
            o = eng(x, OC); o = o * (BALL / o[:, :1]); fb.apply(x, o)
            q = np.array([float(x[pl, ch('px')]), float(x[pl, ch('py')])]) * af.SC
            if np.hypot(*(q - [Wl['ltx'][j], Wl['lty'][j]])) < 1.0: tic = t; break
        if side > 0:
            g = dict(z=float(x[pl, ch('pz')]), sid=float(x[pl, ch('psid')]), ca=float(x[pl, ch('ca')]), sa=float(x[pl, ch('sa')]),
                     mv=abs(float(x[pl, ch('mvx')])) + abs(float(x[pl, ch('mvy')])))
            ok = tic is not None and abs(g['z'] - Wl['ltz'][j]) < 0.01 and round(g['sid']) == Wl['ltsid'][j] and \
                 abs(g['ca'] - Wl['ltca'][j]) < 1e-3 and abs(g['sa'] - Wl['ltsa'][j]) < 1e-3 and g['mv'] < 1e-3
            print(f'  line {j} from the front: {"teleported at tic %d" % tic if tic is not None else "NOT teleported"} {g} at {q.round(1)}, want ({Wl["ltx"][j]:.1f}, {Wl["lty"][j]:.1f}) z {Wl["ltz"][j]} sector {Wl["ltsid"][j]:.0f}')
        else:
            ok = tic is None
            print(f'  line {j} from behind: {"teleported (wrong)" if tic is not None else "stayed"}')
        bad += not ok; n_ok += ok
print(f'{n_ok} right, {bad} wrong')
print('teleports vs Doom:', 'all match' if bad == 0 and n_ok >= 2 else (f'{bad} wrong' if bad else 'too few cases'))
print('DONE')
