"""The precision checker on the merged renderer + movement network, one view.
render_prec.py W H K [x,y,angle_deg]   (walls, columns, pixels and movement tokens are checked; texture tokens are data)"""
import sys, time; sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import numpy as np, torch
import attn_full as af
from precision import check_engine

P, ang = (np.array([-416.0, 256.0]), 0.0)
if len(sys.argv) > 4: x_, y_, a_ = map(float, sys.argv[4].split(',')); P, ang = np.array([x_, y_]), np.deg2rad(a_)
t0 = time.time(); c = af.compile_vis(tex=True, control=True); model = af.build_attn(c, lazy='cuda')   # only read for its weights (layer by layer); the stock attention over 18k tokens crashes the ROCm driver
lay = af.layout(c); print('built', round(time.time() - t0, 1), 's', c.stats(), 'tokens', lay['n'], flush=True)
x, _, _ = af.embed(c, P, af.lv.floor_under(*P) + 41, ang); x = x.cuda()
rows = list(range(lay['sec'], lay['pix'])) + list(range(lay['pix'], lay['n']))
t0 = time.time(); OUT = ['r', 'g', 'b', 'npx', 'npy', 'ne', 'nca', 'nsa', 'nmvx', 'nmvy', 'npz', 'npvz', 'npfz', 'npsc', 'npsf', 'npth']
OC = [0] + [next(iter(c.outputs[k])) for k in OUT]
g, l, s, h32, h64 = check_engine(c, model, x, rows, keep=True, prefix=af.prefix_inputs(c), plan=(list(range(lay['pix'], lay['pix'] + af.HT * af.W)) + [lay['final']], OC))
print('checked in', round(time.time() - t0, 1), 's')

# pixels: how many change colour between fp32 and fp64, and a picture of where
n0 = rows.index(lay['pix']) if isinstance(rows, list) else lay['pix']
rgb = [next(iter(c.outputs[k])) for k in 'rgb']
a, b = (h[n0:n0 + af.HT * af.W][:, rgb].cpu().numpy() for h in (h32, h64))
e = np.abs(a - b).max(1)
print(f'pixels: {(e > 8 / 255).sum()} of {len(e)} differ by more than 8/255, {(e > 1e-3).sum()} by more than 1e-3; worst {e.max():.3f}')
from PIL import Image
S = 8; im = np.concatenate([a.reshape(af.HT, af.W, 3), b.reshape(af.HT, af.W, 3), np.repeat((e > 8 / 255).reshape(af.HT, af.W, 1), 3, 2)], 1)
Image.fromarray((im.clip(0, 1) * 255).astype('uint8')).resize((im.shape[1] * S, im.shape[0] * S), 0).save('exp/render_prec.png')

# one floor pixel (bottom row, middle): its channels in layer order where fp32 and fp64 part
if len(sys.argv) > 5:
    w_ = sys.argv[5].split(',')                                   # 'y,x' (a pixel) or 'col,x' (a column token)
    r = rows.index(lay['cols'] + int(w_[1])) if w_[0] == 'col' else n0 + int(w_[0]) * af.W + int(w_[1])
    v32, v64 = h32[r].cpu().numpy(), h64[r].cpu().numpy()
    d = np.abs(v32 - v64) / np.maximum(np.abs(v64), 1.0)
    for ch in sorted(np.nonzero(d > 1e-3)[0], key=lambda ch: c.level.get(ch, 0))[:40]:
        print(f'  L{c.level.get(ch, 0):<3} ch{ch:<5} fp32 {v32[ch]:12.6g} fp64 {v64[ch]:12.6g}  {c.op[ch][0]:<7} {c.op[ch][1][:90]}')
