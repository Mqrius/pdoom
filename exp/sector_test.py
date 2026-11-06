"""The player's sector through crossings: at every vertex where three or more sectors meet (E1M1 has a few, e.g. the
corner by the lift), the player is put a few units before it, in the right sector, with momentum carrying it past the
vertex (0.1-2 units beside it: a path exactly through it is degenerate, every line's end on it) (a few directions each). After one tic the network's sector (npsid) must be the sector Doom's BSP puts the
new position in (Level.sector_at). Only steps the movement completed count (a wall may stop it); at least a third
must. The case that failed in play: a step crossing three lines at once kept an arbitrary one's sector.
sector_test.py W H K [directions per vertex]   -> DONE with a verdict"""
import sys, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import attn_full as af, control as ct
from compiler import B as BALL

ND = int(sys.argv[4]) if len(sys.argv) > 4 else 6
rng = np.random.default_rng(3)
c = af.compile_vis(tex=True, control=True); lay = af.layout(c); pl = lay['player']; npix = af.HT * af.W
ch = lambda k: c.inputs[k]
ml, mp = af.ml, af.mp; S, D = mp['S'], mp['D']
sid = lambda p_: next(i for i, s_ in enumerate(af.lv.m['S']) if s_ is af.lv.sector_at(*p_))
# vertices shared by lines of three or more sectors
vs = {}
for k, L in enumerate(ml.LD):
    secs = {D[L[j]]['sec'] for j in (5, 6) if L[j] != -1}
    for P_ in (ml.A[k], ml.B[k]):
        vs.setdefault((float(P_[0]), float(P_[1])), set()).update(secs)
V = [np.array(v) for v, ss in vs.items() if len(ss) >= 3]
print(f'{len(V)} vertices where 3+ sectors meet')
P0 = np.array([-416., 256.]); x, _, _ = af.embed(c, P0, af.lv.floor_under(*P0) + ct.VIEW, 0.0); x = x.cuda()
fb = af.Feedback(c, x, 4)
OUT = ['npx', 'npy', 'npsid']
OC = [0] + [next(iter(c.outputs[k])) for k in ('r', 'g', 'b')] + fb.OC + [next(iter(c.outputs[k])) for k in OUT]
eng = af.planned(c, x, [(list(range(lay['pix'], lay['pix'] + npix)), OC[:4])] + fb.plan_outs() + [([lay['final']], [0] + OC[-3:])])
eng.capture(x); DIRTY = fb.dirty.cuda()
n_ok = n_bad = n_stop = 0
for v in V:
    for _ in range(ND):
        a = rng.uniform(0, 2 * np.pi); d = np.array([np.cos(a), np.sin(a)])
        off = np.array([-d[1], d[0]]) * rng.choice([-1.0, 1.0]) * rng.uniform(0.1, 2.0)   # (beside the vertex: exactly
        P = v + off - d * rng.uniform(2.0, 7.0); Q = v + off + d * rng.uniform(2.0, 7.0)   # through it is degenerate)
        if af.lv.leaf_at(*P) is None or af.lv.leaf_at(*Q) is None: continue
        s0 = sid(P); sq = sid(Q)
        fl = af.lv.floor_under(*P)
        for k, val in dict(px=P[0] / af.SC, py=P[1] / af.SC, opx=P[0] / af.SC, opy=P[1] / af.SC, pz=fl, pfz=fl,
                           psid=float(s0), psf=float(S[s0]['f']), psc=float(S[s0]['c']), mvx=Q[0] - P[0], mvy=Q[1] - P[1],
                           pvz=0.0, e=(fl + ct.VIEW) / af.SC).items():
            x[pl, ch(k)] = val
        o = eng(x, OC, dirty=DIRTY); o = (o * (BALL / o[:, :1]))[lay['final'], -3:].cpu().numpy()
        got = np.array([o[0], o[1]]) * af.SC; gs = int(round(float(o[2])))
        if np.hypot(*(got - Q)) > 0.5: n_stop += 1; continue      # (blocked or slid: not this test's case)
        want = sid(got)
        if gs == want: n_ok += 1
        else:
            n_bad += 1
            print(f'vertex {v.round(1)} from {P.round(1)} (sector {s0}) to {got.round(1)}: network sector {gs}, Doom {want}', flush=True)
n = n_ok + n_bad
print(f'{n} steps through a vertex: {n_ok} right, {n_bad} wrong ({n_stop} stopped or slid, not counted)')
ok = n_bad == 0 and n >= (n + n_stop) / 3 and n >= 20
print('sector tracking vs Doom:', 'all match' if ok else ('too few cases' if n_bad == 0 else f'{n_bad} wrong'))
print('DONE')
