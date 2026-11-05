"""World state: a door. The player stands in front of a manual door (line 537 by default), presses use for one tic,
then waits; every tic the host copies back only the network's outputs (af.Feedback). The door sector's ceiling, mode
and timer are checked against a Python reference of Doom's door (T_VerticalDoor: up 2 a tic to the lowest surrounding
ceiling - 4, 150 tics open, down 2 a tic); then, with the door open again (a second use), the player walks through.
door_test.py W H K [line]   -> per tic the door's state; DONE with a verdict; exp/door_test.png (every 8th tic)"""
import sys, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
LINE = int(sys.argv[4]) if len(sys.argv) > 4 else 537; sys.argv = sys.argv[:4]
import attn_full as af, control as ct
from compiler import B as BALL
from PIL import Image
c = af.compile_vis(tex=True, control=True); lay = af.layout(c); npix = af.HT * af.W; pl = lay['player']
A, Bv = af.ml.A[LINE], af.ml.B[LINE]; E_ = Bv - A; n_ = np.array([E_[1], -E_[0]]) / np.hypot(*E_)   # Doom's front: right
P = (A + Bv) / 2 + 40.0 * n_; ang = float(np.arctan2(-n_[1], -n_[0]))
x, _, _ = af.embed(c, P, af.lv.floor_under(*P) + ct.VIEW, ang); x = x.cuda()
ch = lambda k: c.inputs[k]
dsec = af.mp['D'][af.ml.LD[LINE][6]]['sec']; srow = lay['sec'] + dsec
fb = af.Feedback(c, x, 4)
OC = [0] + [next(iter(c.outputs[k])) for k in ('r', 'g', 'b')] + fb.OC
eng = af.planned(c, x, [(list(range(lay['pix'], lay['pix'] + npix)), OC[:4])] + fb.plan_outs())
eng.capture(x); DIRTY = fb.dirty.cuda()                        # as play_live runs it: graphs, only the written rows copied
W_ = af.world_data(); top = float(W_['sec']['sdtop'][dsec]); fl0 = float(af.mp['S'][dsec]['f'])
print(f'door line {LINE}: sector {dsec}, floor {fl0:.0f}, ceiling {float(x[srow, ch("sc")]):.0f}, opens to {top:.0f}; '
      f'player at ({P[0]:.0f}, {P[1]:.0f})', flush=True)
ref = dict(c=float(x[srow, ch('sc')]), m=0, t=0)
def ref_tic(use):
    r = ref
    if use and r['m'] in (0, 3): r['m'] = 1; return
    if use and r['m'] == 2: r['m'] = 3; return
    if r['m'] == 1:
        r['c'] = min(r['c'] + 2, top)
        if r['c'] >= top: r['m'], r['t'] = 2, 150
    elif r['m'] == 2:
        r['t'] -= 1
        if r['t'] <= 0: r['m'] = 3
    elif r['m'] == 3:
        r['c'] = max(r['c'] - 2, fl0)
        if r['c'] <= fl0: r['m'] = 0
bad, imgs, T = 0, [], 260
plan = {0: 'use'} | {t: 'use' for t in (230,)} | {t: 'fwd' for t in range(250, 290)}
for t in range(T + 40):
    act = plan.get(t)
    b = ct.button_inputs(1 if act == 'fwd' else 0, 0, 0)
    for k, v in b.items(): x[pl, ch(k)] = v
    x[pl, ch('buse')] = 1.0 if act == 'use' else 0.0
    o = eng(x, OC, dirty=DIRTY); o = o * (BALL / o[:, :1])
    if t % 8 == 0: imgs.append(np.nan_to_num(o[lay['pix']:lay['pix'] + npix, 1:4].cpu().numpy()).reshape(af.HT, af.W, 3).clip(0, 1))
    fb.apply(x, o)
    if t < T:
        ref_tic(act == 'use')
        got = (float(x[srow, ch('sc')]), int(round(float(x[srow, ch('smode')]))), int(round(float(x[srow, ch('stimer')]))))
        ok = abs(got[0] - ref['c']) < 1e-3 and got[1] == ref['m'] and (ref['m'] != 2 or got[2] == ref['t'])
        bad += not ok
        if not ok or t % 20 == 0 or t < 3:
            print(f'tic {t:3d}: ceiling {got[0]:6.1f} mode {got[1]} timer {got[2]:3d}   (ref {ref["c"]:6.1f} {ref["m"]} {ref["t"]:3d})'
                  + ('' if ok else '  <- differs'), flush=True)
side0 = float(np.dot(P - A, n_)); side1 = float(np.dot(np.array([float(x[pl, ch('px')]), float(x[pl, ch('py')])]) * af.SC - A, n_))
through = side0 > 0 > side1
print(f'player now at ({float(x[pl, ch("px")]) * af.SC:.0f}, {float(x[pl, ch("py")]) * af.SC:.0f}), sector {float(x[pl, ch("psid")]):.0f}: '
      + ('walked through the door' if through else 'did NOT get through'))
print('door vs reference:', 'all tics match' if not bad else f'{bad} tics differ', '; walk-through:', 'yes' if through else 'NO')
sheet = np.concatenate(imgs[:12], 1)
Image.fromarray((sheet * 255).astype('uint8')).resize((sheet.shape[1] * 2, int(sheet.shape[0] * 2 * 1.2)), 0).save('exp/door_test.png')
print('DONE')
