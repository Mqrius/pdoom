"""Monsters ride lifts (P_ChangeSector): monster_lift_test.py W H K [line]. The first imp is moved to the middle of
the lift's sector (E1M1: line 593, tag 1, sector 98) before compiling; the player walks over the lift line as in
lift_test.py. Every tic the imp's centre is inside that sector (away from its lines), its height (mz) must be the
lift's floor (known: a tic late, the floor of the tic before: the sector decisions come after the movers', since
they need the player's last token; Doom moves things with the floor in the same tic, P_ChangeSector). Before the
fix it kept the floor it last saw at a line. -> DONE with a verdict"""
import sys, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
LINE = int(sys.argv[4]) if len(sys.argv) > 4 else 593; sys.argv = sys.argv[:4]
import attn_full as af, control as ct
from compiler import B as BALL
tag = af.ml.LD[LINE][4]; S_ = af.lv.m['S']
lsec = next(i for i, s_ in enumerate(af.mp['S']) if s_['tag'] == tag)
cen, n = np.zeros(2), 0                                        # the sector's middle: its lines' midpoints, averaged
for k, L in enumerate(af.ml.LD):
    if any(L[j] != -1 and af.mp['D'][L[j]]['sec'] == lsec for j in (5, 6)): cen += (af.ml.A[k] + af.ml.B[k]) / 2; n += 1
cen /= n
spr = af.tex_data()[3]; i_ = next(j for j, o in enumerate(spr) if 'mon' in o)
spr[i_]['x'], spr[i_]['y'] = float(cen[0]), float(cen[1])
spr[i_]['sec'] = next(j for j, s_ in enumerate(S_) if s_ is af.lv.sector_at(*cen))
assert spr[i_]['sec'] == lsec, (spr[i_]['sec'], lsec)
c = af.compile_vis(tex=True, control=True); lay = af.layout(c); npix = af.HT * af.W; pl = lay['player']
A, Bv = af.ml.A[LINE], af.ml.B[LINE]; E_ = Bv - A; n_ = np.array([E_[1], -E_[0]]) / np.hypot(*E_)
P = (A + Bv) / 2 + 24.0 * n_; ang = float(np.arctan2(-n_[1], -n_[0]))
x, _, _ = af.embed(c, P, af.lv.floor_under(*P) + ct.VIEW, ang); x = x.cuda()
ch = lambda k: c.inputs[k]; srow = lay['sec'] + lsec
mrow = int(torch.nonzero(x[:, ch('ismon')] > 0.5).flatten()[0])
print(f'imp at ({cen[0]:.0f}, {cen[1]:.0f}) in sector {lsec} (floor {af.mp["S"][lsec]["f"]}); msid {float(x[mrow, ch("msid")]):.0f}', flush=True)
fb = af.Feedback(c, x, 4)
OC = [0] + [next(iter(c.outputs[k])) for k in ('r', 'g', 'b')] + fb.OC
eng = af.planned(c, x, [(list(range(lay['pix'], lay['pix'] + npix)), OC[:4])] + fb.plan_outs())
inside = moved = bad = late = 0; fprev = None
for t in range(300):
    b = ct.button_inputs(1 if t < 6 else 0, 0, 0)
    for k, v in b.items(): x[pl, ch(k)] = v
    o = eng(x, OC); o = o * (BALL / o[:, :1]); fb.apply(x, o)
    f0, f = fprev, float(x[srow, ch('sf')]); fprev = f; z = float(x[mrow, ch('mz')]); q = np.array([float(x[mrow, ch('ax')]), float(x[mrow, ch('ay')])]) * af.SC
    if af.lv.sector_at(*q) is not S_[lsec] or float(x[mrow, ch('mhp')]) <= 0: continue
    if min(np.hypot(*(q - (af.ml.A[k] + af.ml.B[k]) / 2)) for k in range(len(af.ml.LD))) < 40: continue   # (near a line: Doom's box rule)
    inside += 1; moved += abs(f - af.mp['S'][lsec]['f']) > 1
    ok = abs(z - f) < 1e-3; lt = not ok and f0 is not None and abs(z - f0) < 1e-3; late += lt; bad += not ok and not lt
    if not ok or t % 20 == 0:
        print(f'tic {t:3d}: lift floor {f:6.1f}, imp z {z:6.1f} at {q.round(0)} sector id {float(x[mrow, ch("msid")]):.0f}' + ('' if ok else '  (a tic late)' if lt else '  <- left behind'), flush=True)
print(f'{inside} tics with the imp on the lift ({moved} of them with the lift away from home), {late} a tic late, {bad} wrong')
print('monsters ride lifts:', 'too few cases' if moved < 20 else ((f'all ride (a tic late on {late})' if late else 'all match') if bad == 0 else f'{bad} tics wrong'))
print('DONE')
