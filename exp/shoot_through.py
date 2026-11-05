"""Bullets pass what is not shootable (Doom's MF_SHOOTABLE): a solid decoration (a lamp: not shootable), then two imps
in a row in front of the start, both standing still, the player holding fire. The crosshair shows the lamp, yet shots
must hit the near imp (and only it) until it dies; then they hit the far one. The host copies back only the network's outputs (af.Feedback).
shoot_through.py W H K [tics]   -> per shot: the crosshair's target and both imps' health; DONE with a verdict"""
import sys, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import attn_full as af, thinker as th
from compiler import B as BALL

n = int(sys.argv[4]) if len(sys.argv) > 4 else 260
spr = af.tex_data()[3]; S = af.lv.m['S']
imps = [j for j, o in enumerate(spr) if o.get('mon') == 3001][:2]
import move_ref as mr
lamp = next(j for j, o in enumerate(spr) if 'mon' not in o and mr.SOLID.get(o['t'], 0) and o['t'] != 2035)
for j, (x0, y0) in zip(imps + [lamp], [(-300.0, 256.0), (-200.0, 256.0), (-350.0, 256.0)]):
    sec = af.lv.sector_at(x0, y0); spr[j]['x'], spr[j]['y'] = x0, y0
    spr[j]['sec'] = next(k for k, S_ in enumerate(S) if S_ is sec)
c = af.compile_vis(tex=True, control=True)
lay = af.layout(c); npix = af.HT * af.W
P = np.array([-416., 256.]); x, _, _ = af.embed(c, P, af.lv.floor_under(*P) + 41, 0.0); x = x.cuda()
ch = lambda k: c.inputs[k]
pl = lay['player']
mrows = torch.nonzero(x[:, ch('ismon')] > 0.5).flatten(); near, far = int(mrows[0]), int(mrows[1])
for r in (near, far): x[r, ch('mtics')] = -1.0                            # both stand still (no thinking)
x[pl, ch('bfire')] = 1.0
fb = af.Feedback(c, x, 4)
LOG = ['dbg_fire', 'dbg_shid', 'dbg_vsid']
OC = [0] + [next(iter(c.outputs[k])) for k in ('r', 'g', 'b')] + fb.OC + [next(iter(c.outputs[k])) for k in LOG]
col = dict(fb.col, **{k: 4 + len(fb.OC) + j for j, k in enumerate(LOG)})
eng = af.planned(c, x, [(list(range(lay['pix'], lay['pix'] + npix)), OC[:4])] + fb.plan_outs() +
                 [([lay['shot']], [0] + OC[-3:-1]), ([int(torch.nonzero(x[:, ch('iscross')] > 0.5)[0])], [0, OC[-1]])])
cross = int(torch.nonzero(x[:, ch('iscross')] > 0.5)[0]); lamp_id = af.NL + lamp + 1
ids = {r: None for r in (near, far)}
hp = lambda r: float(x[r, ch('mhp')])
shots, bad, phase2 = 0, 0, 0
for t in range(n):
    o = eng(x, OC); o = o * (BALL / o[:, :1])
    fire, shid = float(o[lay['shot'], col['dbg_fire']]), float(o[lay['shot'], col['dbg_shid']])
    vsid = float(o[cross, col['dbg_vsid']]); seen_lamp = abs(vsid - lamp_id) < 0.5
    if t == 0: print(f'the crosshair shows sprite {vsid:.0f} (the lamp is {lamp_id}); the gun aims at {shid:.0f}')
    h0 = (hp(near), hp(far)); fb.apply(x, o); h1 = (hp(near), hp(far))
    if fire > 0.5:
        shots += 1
        hit_near, hit_far = h1[0] < h0[0], h1[1] < h0[1]
        # while the near imp lives, the far one must take nothing; once it is dead, the far one is in the sights
        if h0[0] > 0 and hit_far: bad += 1; print('  WRONG: the far imp took a hit through a live one')
        if h0[0] <= 0:
            phase2 += 1
        if h0[0] > 0 and not seen_lamp: bad += 1; print('  WRONG: the lamp is not in the sights (the test would be vacuous)')
        if h0[0] > 0 and not hit_near: print('  (a miss: the near imp took nothing)')
        print(f'tic {t:3d}: shot at id {shid:5.1f}  near hp {h0[0]:5.0f} -> {h1[0]:5.0f}   far hp {h0[1]:5.0f} -> {h1[1]:5.0f}')
far_hit = hp(far) < 60
print(f'{shots} shots; {phase2} after the near imp died; far imp hp {hp(far):.0f} (60 at the start)')
ok = bad == 0 and hp(near) <= 0 and far_hit and phase2 > 0
print('shooting past what is not shootable:', 'works' if ok else 'FAILS (see WRONG lines; or the near imp never died, or the far one was never hit)')
print('DONE')
