"""Debug outputs along one pixel row, engine fp32 and fp64.  row_probe.py W H K row [x0,x1]"""
import sys; sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import numpy as np, torch
import attn_full as af
from engine import Engine
c = af.compile_vis(tex=True, control=True); model = af.build_attn(c).cuda(); lay = af.layout(c)
P = np.array([-416.0, 256.0]); x, _, _ = af.embed(c, P, af.lv.floor_under(*P) + 41, 0.0); x = x.cuda()
K = ['r', 'g', 'b', 'dbg_ut', 'dbg_vt', 'dbg_u', 'dbg_tid', 'v', 'invv', 'pu']
ch = [next(iter(c.outputs[k])) if k in c.outputs else c.inputs[k] for k in K]
row = int(sys.argv[4]); x0, x1 = map(int, sys.argv[5].split(',')) if len(sys.argv) > 5 else (60, 66)
rows = [lay['pix'] + row * af.W + i for i in range(x0, x1)]
pix = list(range(lay['pix'], lay['pix'] + af.HT * af.W)) + [lay['final']]
for dt in (torch.float32, torch.float64):
    e = Engine(model, dt); e.plan(x, pix, [0] + ch); h = e(x, raw=True)[rows][:, ch].cpu().numpy()
    print(dt); [print('  ' + ' '.join(f'{k}={v:.6g}' for k, v in zip(K, r))) for r in h]
