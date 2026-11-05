"""Imps fighting back (gameplay primitives step 3): an awake imp in the start room, the player standing still. Each
tic the host only copies the network's outputs back (af.Feedback). Prints, per tic: the imp's state, its movecount,
its fireball (state, position, height), the player's damage and health, and the face.
attack_test.py W H K [tics] [x y]   -> exp/attack_test.png (every 4th tic)"""
import sys, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import attn_full as af, thinker as th
from compiler import B as BALL
from PIL import Image

n = int(sys.argv[4]) if len(sys.argv) > 4 else 120
x0, y0 = (float(sys.argv[5]), float(sys.argv[6])) if len(sys.argv) > 6 else (-230.0, 256.0)
spr = af.tex_data()[3]; S = af.lv.m['S']
i = next(j for j, o in enumerate(spr) if o.get('mon') == 3001)
b = next(j for j, o in enumerate(spr) if o.get('mon') == th.BALL)          # its fireball slot
sec = af.lv.sector_at(x0, y0)
for j in (i, b): spr[j]['x'], spr[j]['y'] = x0, y0; spr[j]['sec'] = next(k for k, S_ in enumerate(S) if S_ is sec)
c = af.compile_vis(tex=True, control=True); print(c.stats(), flush=True)
lay = af.layout(c); npix = af.HT * af.W
P = np.array([-416., 256.]); x, _, _ = af.embed(c, P, af.lv.floor_under(*P) + 41, 0.0); x = x.cuda()
ch = lambda k: c.inputs[k]
mrows = torch.nonzero(x[:, ch('ismon')] > 0.5).flatten(); NM = len(mrows)
row = int(mrows[sum('mon' in o for o in spr[:i])])   # (the imp's mover row)
brow = int(mrows[af.nmovers('imp') + [o.get('mon') for o in spr if 'mon' in o and o['mon'] != th.BALL][:sum('mon' in o for o in spr[:i]) + 1].count(3001) - 1])   # its fireball slot
x[row, ch('mst')], x[row, ch('mtics')] = th.SID['TROO_RUN1'], 0.0          # this imp is awake
fb = af.Feedback(c, x, 4)
LOG = ['dbg_pdmg']
OC = [0] + [next(iter(c.outputs[k])) for k in ('r', 'g', 'b')] + fb.OC + [next(iter(c.outputs[k])) for k in LOG]
col = dict(fb.col, **{k: 4 + len(fb.OC) + j for j, k in enumerate(LOG)})
eng = af.planned(c, x, list(range(lay['pix'], lay['pix'] + npix)) + fb.rows + mrows.tolist(), OC)
pl, pe = lay['player'], lay['pend']
imgs = []
for t in range(n):
    o = eng(x, OC); o = o * (BALL / o[:, :1])
    if t % 4 == 0: imgs.append(np.nan_to_num(o[lay['pix']:lay['pix'] + npix, 1:4].cpu().numpy()).reshape(af.HT, af.W, 3).clip(0, 1))
    st = lambda r_: th.STATES[int(round(float(x[r_, ch('mst')])))][0]
    print(f"tic {t:3d}: imp {st(row):10s} {float(x[row, ch('mtics')]):3.0f} cnt {float(x[row, ch('mcnt')]):2.0f} dir {float(x[row, ch('mdir')]):.0f} "
          f"at ({float(x[row, ch('ax')]) * af.SC:7.1f},{float(x[row, ch('ay')]) * af.SC:6.1f}) | ball {st(brow):8s} "
          f"({float(x[brow, ch('ax')]) * af.SC:7.1f},{float(x[brow, ch('ay')]) * af.SC:6.1f}, z {float(x[brow, ch('mz')]):5.1f}) | "
          f"dmg {float(o[pe, col['dbg_pdmg']]):5.2f} hp {float(x[pl, ch('hp')]):4.0f} face {float(x[pl, ch('flook')]):.0f} "
          f"{float(x[pl, ch('fcnt')]):2.0f}", flush=True)
    fb.apply(x, o)
sheet = np.concatenate([np.concatenate(imgs[r:r + 10], 1) for r in range(0, len(imgs) - len(imgs) % 10, 10)], 0)
Image.fromarray((sheet * 255).astype('uint8')).resize((sheet.shape[1] * 2, int(sheet.shape[0] * 2 * 1.2)), 0).save('exp/attack_test.png')
print('-> exp/attack_test.png')
import os; sys.stdout.flush(); os._exit(0)                     # (the GPU teardown can hang on exit)
