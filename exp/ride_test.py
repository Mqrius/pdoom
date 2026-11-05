"""World state: riding a lift. The player stands in the lift's sector (98 by default); the lift is started by setting
its mode (as a trigger would); the player's height must follow the floor down and back up (the player's sector is
tracked by id and its floor read live). ride_test.py W H K [sector x y]   -> per tic floor and player z; DONE"""
import sys, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
SEC, X0, Y0 = (int(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6])) if len(sys.argv) > 6 else (98, 128.0, 256.0)
sys.argv = sys.argv[:4]
import attn_full as af, control as ct
from compiler import B as BALL
c = af.compile_vis(tex=True, control=True); lay = af.layout(c); npix = af.HT * af.W; pl = lay['player']
P = np.array([X0, Y0]); x, _, _ = af.embed(c, P, af.lv.floor_under(*P) + ct.VIEW, 0.0); x = x.cuda()
ch = lambda k: c.inputs[k]; srow = lay['sec'] + SEC
print('player sector', float(x[pl, ch('psid')]), 'lift sector', SEC, 'floor', float(x[srow, ch('sf')]), flush=True)
fb = af.Feedback(c, x, 4)
OC = [0] + [next(iter(c.outputs[k])) for k in ('r', 'g', 'b')] + fb.OC
eng = af.planned(c, x, [(list(range(lay['pix'], lay['pix'] + npix)), OC[:4])] + fb.plan_outs())
x[srow, ch('smode')] = 6.0                                   # the lift starts
worst = 0.0
for t in range(200):
    o = eng(x, OC); o = o * (BALL / o[:, :1]); fb.apply(x, o)
    f, z = float(x[srow, ch('sf')]), float(x[pl, ch('pz')])
    # falling: Doom's gravity lags a lowering floor by a few units; on the way up the floor carries the player
    worst = max(worst, abs(z - f))
    if t % 10 == 0: print(f'tic {t:3d}: floor {f:6.1f}  player z {z:6.1f}  mode {float(x[srow, ch("smode")]):.0f}', flush=True)
print(f'largest gap between the player and the floor: {worst:.1f} (falling behind a lowering lift by a few units is Doom)')
print('riding:', 'follows the floor' if worst < 16 else 'does NOT follow the floor')
print('DONE')
