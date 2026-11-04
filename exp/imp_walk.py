"""Monsters walking (4b): an imp in the start room walks towards the player, tic by tic; the host only copies the
network's outputs back (position and facing from the imp's decision token, the walk counter from the imp's token).
imp_walk.py W H K [tics] [x y]   -> exp/imp_walk.png (every 6th tic) and the imp's path"""
import sys, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import attn_full as af
from engine import Engine
from compiler import B as BALL
from PIL import Image

n = int(sys.argv[4]) if len(sys.argv) > 4 else 30
x0, y0 = (float(sys.argv[5]), float(sys.argv[6])) if len(sys.argv) > 6 else (-260.0, 330.0)
spr = af.tex_data()[3]; S = af.lv.m['S']
i = next(j for j, o in enumerate(spr) if 'mon' in o)
sec = af.lv.sector_at(x0, y0); spr[i]['x'], spr[i]['y'] = x0, y0
spr[i]['sec'] = next(j for j, S_ in enumerate(S) if S_ is sec)
c = af.compile_vis(tex=True, control=True); print(c.stats(), flush=True)
eng = af.engine(c); lay = af.layout(c); npix = af.HT * af.W
NM = sum('mon' in o for o in spr)
OUT = ['r', 'g', 'b', 'nmst', 'nmtics', 'nmx', 'nmy', 'nmca', 'nmsa', 'dbg_mb0', 'dbg_mb1', 'dbg_mb2']
OC = [0] + [next(iter(c.outputs[k])) for k in OUT]
P = np.array([-416., 256.]); x, _, _ = af.embed(c, P, af.lv.floor_under(*P) + 41, 0.0); x = x.cuda()
mrows = torch.nonzero(x[:, c.inputs['ismon']] > 0.5).flatten(); drows = torch.arange(lay['mdec'], lay['mdec'] + NM, device='cuda')
row = int(mrows[0]); dec = int(drows[0])
import thinker as th
x[row, c.inputs['mst']], x[row, c.inputs['mtics']] = th.SID['TROO_RUN1'], 0.0   # this imp is awake (the rest sleep until the player is near)
eng.plan(x, list(range(lay['pix'], lay['pix'] + npix)) + mrows.tolist() + drows.tolist(), OC)
ch = lambda k: c.inputs[k]
imgs, path = [], []
for t in range(n):
    o = eng(x, OC); o = o[:, 1:] * (BALL / o[:, :1])
    if t % 6 == 0:
        imgs.append(np.nan_to_num(o[lay['pix']:lay['pix'] + npix, :3].cpu().numpy()).reshape(af.HT, af.W, 3).clip(0, 1))
    d = o[drows]                                               # decision tokens: next position and facing
    path.append((round(float(x[row, ch('ax')]) * af.SC, 2), round(float(x[row, ch('ay')]) * af.SC, 2),
                 [int(round(float(v))) for v in o[dec, 9:12]], int(round(float(o[dec, 3]))), int(round(float(o[dec, 4])))))
    nx_, ny_, nca, nsa = d[:, 5], d[:, 6], d[:, 7], d[:, 8]
    for k, v in (('ax', nx_), ('bx', nx_), ('ay', ny_), ('by', ny_), ('cwx', -nx_), ('cwy', -ny_), ('mca', nca), ('msa', nsa)):
        x[mrows, ch(k)] = v.to(x.dtype)
    x[mrows, ch('mst')] = torch.round(o[drows, 3]).to(x.dtype); x[mrows, ch('mtics')] = torch.round(o[drows, 4]).to(x.dtype)
print('imp path (x, y, blocked per proposal, next state, next tics):'); [print(' ', t, p) for t, p in enumerate(path)]
sheet = np.concatenate(imgs, 1)
Image.fromarray((sheet * 255).astype('uint8')).resize((sheet.shape[1] * 2, int(sheet.shape[0] * 2 * 1.2)), 0).save('exp/imp_walk.png')
print('-> exp/imp_walk.png')
