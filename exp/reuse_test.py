"""Channel reuse against none: the same frames (start view and a turned, moved one) compiled with REUSE=1 and REUSE=0
must agree. reuse_test.py W H K out.npz  (run once per REUSE setting; compare with --cmp a.npz b.npz)"""
import sys, os, numpy as np
if sys.argv[1] == '--cmp':
    a, b = np.load(sys.argv[2]), np.load(sys.argv[3])
    for k in a.files:
        d = np.abs(a[k] - b[k]); print(f'{k}: max |diff| {d.max():.3g}, pixels differing > 1/255: {100 * (d.reshape(-1, d.shape[-1]).max(1) > 1 / 255).mean():.3f}%' if a[k].ndim == 3 else f'{k}: max |diff| {d.max():.3g}')
    sys.exit()
out = sys.argv.pop(4)
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import torch, attn_full as af
from compiler import B as BALL
c = af.compile_vis(tex=True, control=True); lay = af.layout(c); npix = af.HT * af.W
print('channels', c.n, 'hidden', c.H, 'reuse (before, after, clears)', getattr(c, 'reuse_info', None), flush=True)
SOUT = ['npx', 'npy', 'nca', 'nsa', 'npz']
OC = [0] + [next(iter(c.outputs[k])) for k in ('r', 'g', 'b')] + [next(iter(c.outputs[k])) for k in SOUT]
res = {}
for name, P, ang in (('start', (-416., 256.), 0.0), ('turned', (-376., 280.), 2.2)):
    P = np.array(P); x, _, _ = af.embed(c, P, af.lv.floor_under(*P) + 41, ang); x = x.cuda()
    eng = af.planned(c, x, list(range(lay['pix'], lay['pix'] + npix)) + [lay['final']], OC)
    o = eng(x, OC); o = (o[:, 1:] * (BALL / o[:, :1])).cpu().numpy()
    res[name] = o[lay['pix']:lay['pix'] + npix, :3].reshape(af.HT, af.W, 3); res[name + '_state'] = o[lay['final'], 3:]
    del eng; torch.cuda.empty_cache()
np.savez(out, **res); print('->', out)
