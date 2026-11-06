"""The shot's ray tokens on the start frame: each ray token's slope output, and the shot token's per-ray hit id and depth
and its weapon picture, planned with those outputs, beside an unplanned (probe) frame of the same.   ray_dbg.py W H K"""
import sys, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import attn_full as af
c = af.compile_vis(tex=True, control=True); lay = af.layout(c); npix = af.HT * af.W
P = np.array([-416., 256.]); x, _, _ = af.embed(c, P, af.lv.floor_under(*P) + 41, 0.0); x = x.cuda()
fb = af.Feedback(c, x, 4)
out = lambda k: next(iter(c.outputs[k]))
SH = [out('shid%d' % r) for r in range(9)] + [out('shd%d' % r) for r in range(9)] + [out('nwtid')]
OC = [0] + [out(k) for k in ('r', 'g', 'b')] + fb.OC + SH + [out('aimsl')]
R = lay['rays']
eng = af.planned(c, x, [(list(range(lay['pix'], lay['pix'] + npix)), OC[:4])] + fb.plan_outs() +
                 [([lay['shot']], [0] + SH), (list(range(R, R + 12)), [0, OC[-1]])])
eng.capture(x)
o = eng(x, OC); o = o * (af.BALL / o[:, :1]) if hasattr(af, 'BALL') else o
from compiler import B as BALL
o = eng(x, OC); o = (o * (BALL / o[:, :1])).cpu().numpy()
n = len(SH)
print('shot ids', o[lay['shot'], -1 - n:-1 - n + 9].round(2))
print('shot depths', o[lay['shot'], -1 - n + 9:-2].round(3))
print('weapon picture', o[lay['shot'], -2].round(3))
print('ray slopes', o[R:R + 12, -1].round(4))
print('DONE')
