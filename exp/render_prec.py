"""The precision checker on the merged renderer + movement network, one view.
render_prec.py W H K [x,y,angle_deg]   (walls, columns, pixels and movement tokens are checked; texture tokens are data)"""
import sys, time; sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import numpy as np, torch
import attn_full as af
from precision import check

P, ang = (np.array([-416.0, 256.0]), 0.0)
if len(sys.argv) > 4: x_, y_, a_ = map(float, sys.argv[4].split(',')); P, ang = np.array([x_, y_]), np.deg2rad(a_)
t0 = time.time(); c = af.compile_vis(tex=True, control=True); model = af.build_attn(c).cuda()
lay = af.layout(c); print('built', round(time.time() - t0, 1), 's', c.stats(), 'tokens', lay['n'], flush=True)
x, _, _ = af.embed(c, P, af.lv.floor_under(*P) + 41, ang); x = x.cuda()
rows = list(range(0, lay['per'])) + list(range(lay['pix'], lay['n']))
t0 = time.time(); g, l, s = check(c, model, x, rows, dev64="cpu")
print('checked in', round(time.time() - t0, 1), 's; peak memory', round(torch.cuda.max_memory_allocated() / 2 ** 30, 1), 'GB')
